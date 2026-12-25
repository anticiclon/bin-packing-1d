#!/usr/bin/env python3
"""Measurements and decision rules of the pilot of the improvement on the complete datasets (Section 4 of the design
of the pilot), from the records pilot_<DS>.json of scripts/improve_full.py.

For a dataset with starting cost c(0), bound z^LB and pilot time limit T_p: R(t) = c(0) - c(t) and E(t) = c(t) - z^LB;
rho(t) is the total slack of the bins not examined in the current round over E(t). If the first round is not
completed within T_p, its time is estimated as T_p + U(T_p) / r, with U the number of bins not examined and
r = U(T_p - 1 h) - U(T_p) the bins per hour of the last hour.

Rules (applied to the datasets given together):
  1. the search suffices on a dataset if it completed its first round within T_p or rho(T_p) <= 0.1;
  2. T is the smallest of 1, 2 and 4 h with R(T) >= 0.9 R(T_p) on every dataset;
  3. nu_0 and tau are kept if at least 90% of the parts of the first round are solved to optimality within tau on
     every dataset; otherwise, for each dataset where this fails, nu_D is the largest number of nonzero coefficients
     such that at least 90% of the parts of the first round with at most nu_D of them were solved to optimality, and
     nu_0 becomes the smallest nu_D;
  4. the implementation is to be accelerated if the time outside the solver exceeds 20% of the run on some dataset
     (for the parallel variant with k workers, 20% of k times the run: the time of the workers not spent solving).

With --compare (the records of the sequential search) the runs given are those of the parallel variant (Section 8 of
the design): it is adopted if, on each dataset where the first rule fails for the sequential search, its cost at T_p
is lower; the first rule is then applied to its runs, and if it fails on some dataset the separate jobs and the
combinatorial local search are compared in a further document.

Writes to --out: pilot_summary.csv (one row per dataset), pilot_cost.csv (t, cost, R(t)/E(0) at every replacement),
pilot_rho.csv (t, round, bins not examined, rho(t) after every part), pilot_decisions.txt, and, with --plot and
matplotlib available, pilot_curves.png.

Usage: python scripts/analyse_pilot.py --pilots results/DS-*/pilot/pilot_DS-*.json --out results/pilot_analysis
       python scripts/analyse_pilot.py --pilots 'results/DS-*/pilot_parallel/pilot_DS-*.json' \
           --compare 'results/DS-*/pilot/pilot_DS-*.json' --out results/pilot_parallel_analysis
"""
import argparse
import bisect
import collections
import csv
import glob
import json
import math
import os
import statistics
import sys

CANDIDATES = (3600.0, 7200.0, 14400.0)


def med(v):
    return statistics.median(v) if v else None


def cost_at(history, t):
    """Cost of the current solution at time t from the record of the replacements [(seconds, cost)]."""
    times = [h[0] for h in history]
    return history[bisect.bisect_right(times, t) - 1][1]


def nu_d(parts, share=0.9):
    """Largest number of nonzeros v such that at least `share` of the parts with at most v nonzeros were solved to
    optimality (None if there is none)."""
    ps = sorted(parts, key=lambda p: p["nonzeros"])
    best, opt = None, 0
    for i, p in enumerate(ps, 1):
        opt += p["outcome"] == "optimal"
        if (i == len(ps) or ps[i]["nonzeros"] != p["nonzeros"]) and opt >= share * i:
            best = p["nonzeros"]
    return best


def measures(rec):
    zlb, c0 = rec["bound"]["value"], rec["start"]["cost"]
    tp = float(rec["settings"]["time_limit"])
    parts = rec["parts"]
    ck = {float(c["at"]): c for c in rec["checkpoints"]}
    c_tp = ck[tp]["cost"] if tp in ck else rec["result"]["cost"]
    e0 = c0 - zlb
    r_tp = c0 - c_tp
    ends1 = [t for t, k in rec["round_ends"] if k == 1]
    done1 = bool(ends1) and ends1[0] <= tp
    rho = projected = None
    if not done1:
        u_t, e_t = rec["result"]["final_open"], c_tp - zlb
        rho = rec["result"]["final_open_slack"] / e_t if e_t > 0 else 0.0
        before = [p for p in parts if p["seconds"] <= tp - 3600.0 and p["round"] == 1]
        u_prev = before[-1]["open"] if before else rec["start"]["bins"]
        rate = u_prev - u_t
        projected = tp + 3600.0 * u_t / rate if rate > 0 else math.inf     # rate: bins per hour
    rounds = sorted({p["round"] for p in parts})
    share = {k: sum(p["outcome"] == "optimal" for p in parts if p["round"] == k) /
             sum(1 for p in parts if p["round"] == k) for k in rounds}
    first = [p for p in parts if p["round"] == 1]
    solver = sum(p["solve_seconds"] for p in parts)
    secs = rec["result"]["seconds"]
    k = int(rec["settings"].get("workers") or 1)
    row = dict(dataset=rec["dataset"], workers=k, start_heuristic=rec["start"]["heuristic"], start_cost=c0,
               start_bins=rec["start"]["bins"], z_LB=zlb, E0=e0, cost_Tp=c_tp, R_Tp_over_E0=r_tp / e0 if e0 else 0.0)
    for c in CANDIDATES:
        row[f"cost_{int(c)}"] = ck[c]["cost"] if c in ck else None
        row[f"bins_{int(c)}"] = ck[c]["bins"] if c in ck else None
        if c not in ck:
            row[f"R_{int(c)}_over_R_Tp"] = None
        else:
            row[f"R_{int(c)}_over_R_Tp"] = (c0 - ck[c]["cost"]) / r_tp if r_tp > 0 else 1.0
    row.update(stopped=rec["result"]["stopped"], rounds=rec["result"]["rounds"], round_ends=";".join(
        f"{k}:{t:.0f}" for t, k in rec["round_ends"]), first_round_done=done1, rho_Tp=rho,
        first_round_projected_s=projected, parts=len(parts), parts_first_round=len(first),
        share_optimal_by_round=";".join(f"{k}:{share[k]:.4f}" for k in rounds),
        share_optimal_first=share.get(1), nu_D_first=nu_d(first) if first else None,
        outcomes=";".join(f"{o}:{c}" for o, c in sorted(collections.Counter(p["outcome"] for p in parts).items())),
        median_part_bins=med([p["bins"] for p in parts]), median_part_nonzeros=med([p["nonzeros"] for p in parts]),
        median_solve_s=med([p["solve_seconds"] for p in parts]),
        median_build_s=med([p["build_seconds"] for p in parts]),
        solver_share=solver / (k * secs) if secs > 0 else None, seconds=secs, peak_memory_gb=rec["peak_memory_gb"],
        peak_memory_workers_gb=rec.get("peak_memory_workers_gb"))
    return row


def rule1(rows):
    return {r["dataset"]: r["first_round_done"] or (r["rho_Tp"] is not None and r["rho_Tp"] <= 0.1) for r in rows}


def adoption(rows, base_rows):
    """The parallel variant (rows) against the sequential search (base_rows): adopted if its cost at T_p is lower on
    every dataset where the first rule fails for the sequential search. Returns (adopted, line)."""
    par = {r["dataset"]: r for r in rows}
    base = {r["dataset"]: r for r in base_rows}
    sets = [d for d, v in rule1(base_rows).items() if not v]
    missing = [d for d in sets if d not in par]
    cmp = {d: (par[d]["cost_Tp"], base[d]["cost_Tp"]) for d in sets if d in par}
    adopted = bool(sets) and not missing and all(a < b for a, b in cmp.values())
    line = ("Adoption of the parallel variant (cost at T_p against the sequential search): " +
            ", ".join(f"{d} {a} vs {b} {'lower' if a < b else 'not lower'}" for d, (a, b) in cmp.items()) +
            (f"; no run of the variant on {', '.join(missing)}" if missing else "") +
            (" -> adopted" if adopted else " -> not adopted: the sequential search is kept"))
    return adopted, line


def decisions(rows, parallel=False):
    out = []
    ok1 = rule1(rows)
    out.append("Rule 1 (the search suffices): " + ", ".join(f"{d} {'yes' if v else 'no'}" for d, v in ok1.items()))
    if all(ok1.values()):
        out.append("  -> keep the method")
    elif parallel:
        out.append("  -> compare the separate jobs and the combinatorial local search in a further document "
                   "(the variant does not suffice on: " + ", ".join(d for d, v in ok1.items() if not v) + ")")
    else:
        out.append("  -> specify and run the parallel variant on: " + ", ".join(d for d, v in ok1.items() if not v))
    T = None
    for c in CANDIDATES:
        vals = [r[f"R_{int(c)}_over_R_Tp"] for r in rows]
        if all(v is not None and v >= 0.9 for v in vals):
            T = c
            break
    out.append(f"Rule 2 (total time limit): T = {T:.0f} s" if T is not None else
               "Rule 2 (total time limit): no candidate (missing checkpoints)")
    fail3 = [r for r in rows if r["share_optimal_first"] is not None and r["share_optimal_first"] < 0.9]
    if not fail3:
        out.append("Rule 3 (nu_0 and tau): kept")
    else:
        nds = {r["dataset"]: r["nu_D_first"] for r in fail3}
        vals = [v for v in nds.values() if v is not None]
        out.append("Rule 3 (nu_0 and tau): fails on " + ", ".join(f"{d} (nu_D = {v})" for d, v in nds.items()) +
                   (f"; nu_0 becomes {min(vals)}" if vals else "; no nu_D: to be examined"))
    fail4 = [r["dataset"] for r in rows if r["solver_share"] is not None and 1 - r["solver_share"] > 0.2]
    out.append("Rule 4 (implementation): " + ("no change" if not fail4 else "accelerate; outside the solver more than "
                                              "20% on " + ", ".join(fail4)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilots", nargs="+", required=True, help="pilot_<DS>.json files (or patterns)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", nargs="*", default=None,
                    help="records of the sequential search (or patterns): the runs of --pilots are of the variant")
    ap.add_argument("--plot", action="store_true", help="draw pilot_curves.png if matplotlib is available")
    a = ap.parse_args(argv)

    def read(patterns):
        files = []
        for pat in patterns:
            found = sorted(glob.glob(pat))
            if not found:
                sys.exit(f"no file matches {pat}")
            files += found
        return [json.load(open(f)) for f in files]
    recs = read(a.pilots)
    os.makedirs(a.out, exist_ok=True)
    rows = [measures(r) for r in recs]
    with open(os.path.join(a.out, "pilot_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "pilot_cost.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "seconds", "cost", "R_over_E0"])
        for r in recs:
            e0 = r["start"]["cost"] - r["bound"]["value"]
            for t, c in r["history"]:
                w.writerow([r["dataset"], t, c, (r["start"]["cost"] - c) / e0 if e0 else 0.0])
    with open(os.path.join(a.out, "pilot_rho.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "seconds", "round", "open", "rho"])
        for r in recs:
            for p in r["parts"]:
                e = cost_at(r["history"], p["seconds"]) - r["bound"]["value"]
                w.writerow([r["dataset"], p["seconds"], p["round"], p["open"], p["open_slack"] / e if e > 0 else 0.0])
    if a.compare is None:
        lines = decisions(rows)
    else:
        adopted, line = adoption(rows, [measures(r) for r in read(a.compare)])
        lines = [line] + decisions(rows, parallel=True)
        if not adopted:
            lines.append("  (the variant is not adopted: rules 2 to 4 above concern its runs only)")
    with open(os.path.join(a.out, "pilot_decisions.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if a.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib is not available: no figure", flush=True)
            return
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for r in recs:
            e0 = r["start"]["cost"] - r["bound"]["value"]
            hs = r["history"] + [[r["result"]["seconds"], r["result"]["cost"]]]
            ax[0].step([h[0] / 3600 for h in hs], [(r["start"]["cost"] - h[1]) / e0 for h in hs], where="post",
                       label=r["dataset"])
            ps = r["parts"]
            ax[1].plot([p["seconds"] / 3600 for p in ps],
                       [p["open_slack"] / max(cost_at(r["history"], p["seconds"]) - r["bound"]["value"], 1e-300)
                        for p in ps], label=r["dataset"])
        ax[0].set_xlabel("Time (h)")
        ax[0].set_ylabel("R(t) / E(0)")
        ax[1].set_xlabel("Time (h)")
        ax[1].set_ylabel("rho(t)")
        ax[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "pilot_curves.png"), dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
