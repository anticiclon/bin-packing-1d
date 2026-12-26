#!/usr/bin/env python3
"""Decision rule of the third pilot (design of the third pilot, Section 4).

Reads the merged records results/<DS>/third/<X>/merged/candidate_<DS>.json of the candidates V, A, B and C on the
four datasets. On a dataset where the starting solution has at most --bins-per-job bins, A has one job and is the
same method as V, and C the same as B; their records are then taken from V and B if they are missing. The rule: if
one candidate has the lowest cost at the last checkpoint T on each dataset (ties allowed), it is retained; otherwise
(or if several have), the candidate with the largest mean over the datasets of R(T)/E(0) = (c(0) - c(T)) /
(c(0) - z_LB). Remaining ties go to the first in the order V, A, B, C.

Output in --out: candidates_summary.csv (one row per candidate and dataset: jobs, costs and gaps at each checkpoint,
R(T)/E(0), node-hours, moves of the local search, rounds of the jobs, parts, share of the parts of the first round
solved to optimality within tau, the largest rho and the largest share of time outside the solver over the jobs)
and candidates_decision.txt.

Usage: python scripts/decide_candidates.py --root results --out results/third_analysis
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_heuristics import append_row                                          # noqa: E402

CANDIDATES = ("V", "A", "B", "C")
SAME_AS = {"A": "V", "C": "B"}
DATASETS = ("DS-1", "DS-2", "DS-3", "DS-4")


def load(root, ds, x, per_job):
    path = os.path.join(root, ds, "third", x, "merged", f"candidate_{ds}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f), None
    if x in SAME_AS:
        rec, _ = load(root, ds, SAME_AS[x], per_job)
        if rec is not None and rec["start"]["bins"] <= per_job and rec["candidate"]["jobs"] == 1:
            return rec, SAME_AS[x]
    return None, None


def summary(rec):
    z, c0 = rec["bound"]["value"], rec["start"]["cost"]
    cps = rec["checkpoints"]
    cT = cps[-1]["cost"]
    jobs = rec["jobs"]
    moves = {}
    for j in jobs:
        for k, v in (j["ls_moves"] or {}).items():
            moves[k] = moves.get(k, 0) + v
    shares = [j["share_optimal_first"] for j in jobs if j["share_optimal_first"] is not None]
    rhos = [j["rho_last"] for j in jobs if j["rho_last"] is not None]
    outs = [j["outside_solver"] for j in jobs if j["outside_solver"] is not None]
    row = dict(jobs=len(jobs), start_cost=c0, z_LB=z, cost_T=cT, gap_T=(cT - z) / z, R_T_over_E0=(c0 - cT) / (c0 - z),
               node_hours=rec["node_hours"], ls_empty=moves.get("empty"), ls_merge=moves.get("merge"),
               rounds_min=min(j["rounds"] for j in jobs), rounds_max=max(j["rounds"] for j in jobs),
               parts=sum(j["parts"] for j in jobs), parts_improved=sum(j["parts_improved"] for j in jobs),
               share_optimal_first_min=min(shares) if shares else None, rho_max=max(rhos) if rhos else None,
               outside_solver_max=max(outs) if outs else None)
    for cp in cps:
        row[f"cost_{int(round(cp['at']))}"] = cp["cost"]
        row[f"gap_{int(round(cp['at']))}"] = (cp["cost"] - z) / z
    return row


def decide(table):
    """table: {candidate: {dataset: row}} with every dataset. Returns (retained, reason)."""
    xs = [x for x in CANDIDATES if x in table]
    dss = sorted({d for x in xs for d in table[x]})
    dom = [x for x in xs if all(table[x][d]["cost_T"] <= min(table[y][d]["cost_T"] for y in xs) for d in dss)]
    mean = {x: sum(table[x][d]["R_T_over_E0"] for d in dss) / len(dss) for x in xs}
    if len(dom) == 1:
        return dom[0], f"{dom[0]} has the lowest cost at T on every dataset"
    pool = dom if dom else xs
    best = max(pool, key=lambda x: (mean[x], -CANDIDATES.index(x)))
    why = ("several candidates have the lowest cost on every dataset" if dom else
           "no candidate has the lowest cost on every dataset")
    return best, (f"{why}; the largest mean of R(T)/E(0) is that of {best}: " +
                  ", ".join(f"{x} {100 * mean[x]:.2f}%" for x in xs))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--bins-per-job", type=int, default=20000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    table, missing, notes = {}, [], []
    for x in CANDIDATES:
        for ds in a.datasets:
            rec, alias = load(a.root, ds, x, a.bins_per_job)
            if rec is None:
                missing.append(f"{x} on {ds}")
                continue
            if alias:
                notes.append(f"{x} on {ds} is the run of {alias} (one job)")
            table.setdefault(x, {})[ds] = summary(rec)
    if missing:
        sys.exit("missing records: " + ", ".join(missing))
    out_csv = os.path.join(a.out, "candidates_summary.csv")
    if os.path.exists(out_csv):
        os.remove(out_csv)
    fields = None
    for x in CANDIDATES:
        for ds in a.datasets:
            row = dict(candidate=x, dataset=ds, **table[x][ds])
            fields = fields or list(row)
            append_row(out_csv, fields, row)
    retained, reason = decide(table)
    lines = notes + [f"{x} {ds}: gap at T {100 * table[x][ds]['gap_T']:.2f}%, R(T)/E(0) "
                     f"{100 * table[x][ds]['R_T_over_E0']:.2f}%, {table[x][ds]['node_hours']} node-hours"
                     for x in CANDIDATES for ds in a.datasets]
    lines += [f"Retained: {retained} ({reason})"]
    with open(os.path.join(a.out, "candidates_decision.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
