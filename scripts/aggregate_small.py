#!/usr/bin/env python3
"""Tables and figures of the experiments on small instances (design of the experiments, Section 5).

Reads <instances>/<DS>/manifest_<DS>.json and the results <instances>/<DS>/runs/<name>.json of scripts/run_small.py,
and writes to --out:
  instances_<DS>.csv   one row per instance, with the derived gaps
  heuristics_<DS>.csv  one row per instance and heuristic: cost, a_h, and g_h (optimal instances) or its interval
  table_A.csv/.tex     size of the instances and of the model, per dataset and number of SKUs: median (min-max)
  table_B.csv/.tex     outcomes of the model, median time, remaining gap and improvement over the starting solution
  table_C.csv/.tex     per heuristic and dataset: mean and largest g_h over the optimal instances, instances with g_h = 0
  table_D.csv/.tex     tightness of the lower bound: b, gap of the linear relaxation, share of a_h due to the bound
  figure_A.pdf, figure_B.pdf (with --figures, which needs matplotlib)
  missing.txt          the instances without results
Gaps (relative to the smaller value): g_h = (z^h - z*)/z*, b = (z* - z^LB)/z^LB, a_h = (z^h - z^LB)/z^LB, so that
1 + a_h = (1 + g_h)(1 + b); on an instance stopped by the time limit, z* lies in [z^low, z^MILP] with
z^low = max(z^LB, z^B) (z^LB if the solver proved no bound), and g_h and b lie in the corresponding intervals.
Instances without results are counted in Table B and listed in missing.txt. z^B is recomputed from the raw bound of
the solver (bound_raw) with bindim.milp1d.round_bound, so that every result uses the same rounding whatever version
of run_milp produced it; it is never below the bound recorded in the result.

Usage: python scripts/aggregate_small.py --instances results/small --out results/small/analysis [--figures]
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bindim.data import catalog                                                          # noqa: E402
from bindim.milp1d import round_bound                                                    # noqa: E402


def fmt_int(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def fmt_num(x, nd):
    return "--" if x is None else f"{x:,.{nd}f}".replace(",", "{,}")


def fmt_med(v):
    """Median as an integer, or with one decimal when it is not one."""
    return fmt_int(v) if float(v).is_integer() else fmt_num(v, 1)


def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return dict(n=0, median=None, min=None, max=None, mean=None)
    return dict(n=len(vals), median=statistics.median(vals), min=min(vals), max=max(vals), mean=statistics.fmean(vals))


def solver_bound(rec, gcd):
    """z^B of one result: round_bound of its raw bound (see the module docstring), checked against the result."""
    m = rec["milp"]
    if m["cost"] is None or m["bound_raw"] is None:
        if m["bound"] is not None:
            raise ValueError(f"{rec['name']}: bound recorded without a raw bound or a cost")
        return None
    zB = round_bound(m["bound_raw"], gcd, m["cost"])
    if (m["bound"] is not None and zB < m["bound"]) or (m["outcome"] == "optimal" and zB != m["cost"]):
        raise ValueError(f"{rec['name']}: recomputed bound {zB} inconsistent with the result")
    return zB


def derive(rec, gcd):
    """Derived quantities of one instance (see the module docstring); gcd of the bin volumes of the dataset."""
    zLB = rec["bound"]["value"]
    zH = rec["z_H"]
    m = rec["milp"]
    out, zM, zB = m["outcome"], m["cost"], solver_bound(rec, gcd)
    zLP = rec["lp"]["value"] if rec["lp"]["status"] == "optimal" else None
    d = dict(zLB=zLB, zH=zH, outcome=out, zM=zM, zB=zB, zLP=zLP, zstar=zM if out == "optimal" else None)
    d["improvement"] = None if zM is None else (zH - zM) / zM
    d["remaining"] = None if zM is None or not zB else (zM - zB) / zB
    zs = d["zstar"]
    d["b"] = None if zs is None else (zs - zLB) / zLB
    d["lp_gap"] = None if zs is None or zLP is None else (zs - zLP) / zLP
    zlow = None if zM is None or out != "time_limit" else (zLB if zB is None else max(zLB, zB))
    d["zlow"] = zlow
    d["b_lo"] = None if zlow is None else (zlow - zLB) / zLB
    d["b_hi"] = None if zlow is None else (zM - zLB) / zLB
    d["a_best"] = (zH - zLB) / zLB
    d["g_best"] = None if zs is None else (zH - zs) / zs
    d["g_best_lo"] = None if zlow is None else (zH - zM) / zM
    d["g_best_hi"] = None if zlow is None else (zH - zlow) / zlow
    d["share"] = None if zs is None or d["a_best"] <= 0 else math.log1p(d["b"]) / math.log1p(d["a_best"])
    return d


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fields)
        wr.writeheader()
        wr.writerows(rows)


def write_tex(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def load(a):
    data = {}
    for ds in a.datasets:
        folder = os.path.join(a.instances, ds)
        mp = os.path.join(folder, f"manifest_{ds}.json")
        if not os.path.exists(mp):
            print(f"{ds}: no manifest, skipped", flush=True)
            continue
        with open(mp) as f:
            man = json.load(f)
        gcd = math.gcd(*(t.V for t in catalog(ds)))
        recs, missing = [], []
        for e in man["instances"]:
            p = os.path.join(folder, "runs", f"{e['name']}.json")
            if os.path.exists(p):
                with open(p) as f:
                    rec = json.load(f)
                if rec["name"] != e["name"] or rec["skus"] != e["skus"]:
                    raise ValueError(f"{p} does not match the manifest")
                if rec["milp"].get("gcd", gcd) != gcd:
                    raise ValueError(f"{p}: gcd of the bin volumes differs from that of {ds}")
                rec["_d"] = derive(rec, gcd)
                recs.append(rec)
            else:
                missing.append(e["name"])
        data[ds] = dict(manifest=man, recs=recs, missing=missing)
        print(f"{ds}: {len(recs)} instances with results, {len(missing)} missing", flush=True)
    with open(os.path.join(a.out, "missing.txt"), "w") as f:
        f.writelines(f"{x}\n" for D in data.values() for x in D["missing"])
    return data


def per_instance(a, data):
    for ds, D in data.items():
        rows, hrows = [], []
        for rec in D["recs"]:
            d, m, lp = rec["_d"], rec["milp"], rec["lp"]
            c3 = rec.get("check3d", {})
            rows.append(dict(dataset=ds, name=rec["name"], n=rec["n"], r=rec["r"], items=rec["items"],
                             item_types=rec["item_types"], groups=rec["groups"], F=rec["F"],
                             best_heuristic=rec["best_heuristic"], z_H=rec["z_H"], z_LB=d["zLB"],
                             bound_seconds=rec["bound"]["seconds"], outcome=m["outcome"], start_cost=m["start_cost"],
                             z_MILP=m["cost"], z_B=d["zB"], milp_seconds=m["seconds"],
                             milp_build_seconds=m["build_seconds"], nodes=m["nodes"], time_best=m["time_best"],
                             improvements=m["improvements"], candidate_bins=m["candidate_bins"],
                             binaries=m["binaries"], constraints=m["constraints"], nonzeros=m["nonzeros"],
                             bins_milp=m["bins"], eta_milp=m["eta"], z_LP=d["zLP"], lp_status=lp["status"],
                             lp_seconds=lp["seconds"], b=d["b"], b_lo=d["b_lo"], b_hi=d["b_hi"], a_best=d["a_best"],
                             g_best=d["g_best"], g_best_lo=d["g_best_lo"], g_best_hi=d["g_best_hi"],
                             improvement=d["improvement"], remaining=d["remaining"], lp_gap=d["lp_gap"],
                             share=d["share"],
                             check3d_milp=json.dumps(c3.get("milp")), check3d_best=json.dumps(c3.get("best_heuristic")),
                             message=m["message"]))
            for h in rec["heuristics"]:
                z = h["cost"]
                hrows.append(dict(dataset=ds, name=rec["name"], n=rec["n"], r=rec["r"], order=h["order"],
                                  rule=h["rule"], opening=h["opening"], cost=z, bins=h["bins"], eta=h["eta"],
                                  seconds=h["seconds"], a=(z - d["zLB"]) / d["zLB"],
                                  g=None if d["zstar"] is None else (z - d["zstar"]) / d["zstar"],
                                  g_lo=None if d["zlow"] is None else (z - d["zM"]) / d["zM"],
                                  g_hi=None if d["zlow"] is None else (z - d["zlow"]) / d["zlow"]))
        if rows:
            write_csv(os.path.join(a.out, f"instances_{ds}.csv"), list(rows[0]), rows)
            write_csv(os.path.join(a.out, f"heuristics_{ds}.csv"), list(hrows[0]), hrows)


def cells(data):
    """(dataset, n, records) for every dataset and number of SKUs of the manifests."""
    for ds, D in data.items():
        for n in D["manifest"]["sizes"]:
            yield ds, n, [r for r in D["recs"] if r["n"] == n], [x for x in D["missing"] if f"_n{n:03d}_" in x]


def table_A(a, data):
    keys = ["items", "item_types", "groups", "F", "binaries", "nonzeros"]
    rows, tex = [], []
    for ds, n, recs, _ in cells(data):
        row = dict(dataset=ds, n=n, instances=len(recs))
        cell = []
        for k in keys:
            st = stats([r[k] if k in r else r["milp"][k] for r in recs])
            row.update({f"{k}_median": st["median"], f"{k}_min": st["min"], f"{k}_max": st["max"]})
            cell.append("--" if st["n"] == 0 else f"{fmt_med(st['median'])} ({fmt_int(st['min'])}--{fmt_int(st['max'])})")
        rows.append(row)
        tex.append(f"{ds} & {n} & " + " & ".join(cell) + r"\\")
    write_csv(os.path.join(a.out, "table_A.csv"), list(rows[0]), rows)
    write_tex(os.path.join(a.out, "table_A.tex"),
              [r"% dataset & SKUs & items & item types & groups & |F| & binary variables & nonzeros: median (min--max)"] + tex)


def table_B(a, data):
    rows, tex = [], []
    for ds, n, recs, missing in cells(data):
        cnt = {o: sum(r["milp"]["outcome"] == o for r in recs) for o in ("optimal", "time_limit", "too_large", "failure")}
        run = [r for r in recs if r["milp"]["outcome"] in ("optimal", "time_limit")]
        t = stats([r["milp"]["seconds"] for r in run])
        rem = stats([r["_d"]["remaining"] for r in run])
        imp = stats([r["_d"]["improvement"] for r in run])
        rows.append(dict(dataset=ds, n=n, **cnt, missing=len(missing), time_median=t["median"],
                         remaining_median=rem["median"], improvement_median=imp["median"], runs=len(run)))
        tex.append(f"{ds} & {n} & {cnt['optimal']} & {cnt['time_limit']} & {cnt['too_large']} & {cnt['failure']} & "
                   f"{len(missing)} & {fmt_num(t['median'], 1)} & "
                   f"{fmt_num(None if rem['median'] is None else 100 * rem['median'], 2)} & "
                   f"{fmt_num(None if imp['median'] is None else 100 * imp['median'], 2)}" + r"\\")
    write_csv(os.path.join(a.out, "table_B.csv"), list(rows[0]), rows)
    write_tex(os.path.join(a.out, "table_B.tex"),
              [r"% dataset & SKUs & optimal & time limit & too large & failure & missing & median time (s) & "
               r"median remaining gap (%) & median improvement over the start (%)"] + tex)


def table_C(a, data):
    heur = []
    for D in data.values():
        for r in D["recs"]:
            for h in r["heuristics"]:
                k = (h["order"], h["rule"], h["opening"])
                if k not in heur:
                    heur.append(k)
    rows, tex = [], []
    nopt = {ds: sum(r["milp"]["outcome"] == "optimal" for r in D["recs"]) for ds, D in data.items()}
    for k in heur:
        row, cell = dict(order=k[0], rule=k[1], opening=k[2]), []
        for ds, D in data.items():
            g = []
            for r in D["recs"]:
                zs = r["_d"]["zstar"]
                if zs is not None:
                    z = next(h["cost"] for h in r["heuristics"] if (h["order"], h["rule"], h["opening"]) == k)
                    g.append((z - zs) / zs)
            st = stats(g)
            zero = sum(x == 0 for x in g)
            row.update({f"{ds}_mean": st["mean"], f"{ds}_max": st["max"], f"{ds}_optimal": zero, f"{ds}_instances": st["n"]})
            cell += [fmt_num(None if st["mean"] is None else 100 * st["mean"], 2),
                     fmt_num(None if st["max"] is None else 100 * st["max"], 2), str(zero) if st["n"] else "--"]
        rows.append(row)
        tex.append(" ".join(x.replace("_", " ") for x in k) + " & " + " & ".join(cell) + r"\\")
    if rows:
        write_csv(os.path.join(a.out, "table_C.csv"), list(rows[0]), rows)
    write_tex(os.path.join(a.out, "table_C.tex"),
              [r"% heuristic & for each dataset: mean g_h (%), largest g_h (%), instances with g_h = 0, over the "
               "optimal instances: " + ", ".join(f"{ds} {v}" for ds, v in nopt.items())] + tex)


def table_D(a, data):
    rows, tex = [], []
    for ds, n, recs, _ in cells(data):
        opt = [r for r in recs if r["_d"]["zstar"] is not None]
        b = stats([r["_d"]["b"] for r in opt])
        lpg = stats([r["_d"]["lp_gap"] for r in opt])
        sh = stats([r["_d"]["share"] for r in opt])
        rows.append(dict(dataset=ds, n=n, optimal=len(opt), b_median=b["median"], b_max=b["max"],
                         lp_gap_median=lpg["median"], lp_gap_instances=lpg["n"], share_median=sh["median"],
                         share_instances=sh["n"]))
        pc = lambda v: fmt_num(None if v is None else 100 * v, 2)
        tex.append(f"{ds} & {n} & {len(opt)} & {pc(b['median'])} & {pc(b['max'])} & {pc(lpg['median'])} & "
                   f"{pc(sh['median'])}" + r"\\")
    write_csv(os.path.join(a.out, "table_D.csv"), list(rows[0]), rows)
    write_tex(os.path.join(a.out, "table_D.tex"),
              [r"% dataset & SKUs & optimal instances & median b (%) & largest b (%) & median gap of the linear "
               r"relaxation (%) & median share of a_h of the best heuristic due to the bound (%)"] + tex)


def figures(a, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
    style = {"DS-1": ("#0072B2", "o", "-"), "DS-2": ("#D55E00", "s", "--"), "DS-3": ("#009E73", "^", "-."),
             "DS-4": ("#6B3FA0", "D", ":")}
    sizes = sorted({n for D in data.values() for n in D["manifest"]["sizes"]})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.7))
    for ds, D in data.items():
        c, mk, ls = style.get(ds, ("k", "o", "-"))
        share = []
        for n in D["manifest"]["sizes"]:
            recs = [r for r in D["recs"] if r["n"] == n]
            share.append(None if not recs else sum(r["milp"]["outcome"] == "optimal" for r in recs) / len(recs))
        xs = [n for n, s in zip(D["manifest"]["sizes"], share) if s is not None]
        ax1.plot(xs, [s for s in share if s is not None], color=c, ls=ls, marker=mk, ms=4, label=ds)
        for out, fill in (("optimal", c), ("time_limit", "none")):
            pts = [(r["items"], r["milp"]["seconds"]) for r in D["recs"] if r["milp"]["outcome"] == out]
            if pts:
                ax2.scatter(*zip(*pts), s=14, marker=mk, facecolors=fill, edgecolors=c, linewidths=0.8)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(sizes)
    ax1.set_xticklabels([str(n) for n in sizes])
    ax1.set_ylim(-0.04, 1.04)
    ax1.set_xlim(min(sizes) / 1.3, max(sizes) * 1.3)
    ax1.set_xlabel("SKUs per instance")
    ax1.set_ylabel("Share solved to optimality")
    ax1.legend(loc="best")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Items per instance")
    ax2.set_ylabel("Time of the model (s)")
    ax2.set_title("Filled: optimal; open: time limit", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "figure_A.pdf"), bbox_inches="tight")
    plt.close(fig)

    dss = list(data)
    fig, axs = plt.subplots(1, len(dss), figsize=(6.3, 2.4), sharey=True, squeeze=False)
    ymax = max([100 * v for D in data.values() for r in D["recs"]
                for v in (r["_d"]["g_best"], r["_d"]["g_best_hi"]) if v is not None], default=0.0)
    for ax, ds in zip(axs[0], dss):
        c, mk, _ = style.get(ds, ("k", "o", "-"))
        D = data[ds]
        R = D["manifest"]["replicates"]
        for rec in D["recs"]:
            d = rec["_d"]
            x = rec["n"] * 2 ** (0.25 * ((rec["r"] - 1) / max(R - 1, 1) - 0.5))   # spread the replicates
            if d["g_best"] is not None:
                ax.scatter([x], [100 * d["g_best"]], s=12, marker=mk, color=c)
            elif d["g_best_lo"] is not None:
                ax.plot([x, x], [100 * d["g_best_lo"], 100 * d["g_best_hi"]], color=c, lw=0.8)
                ax.scatter([x], [100 * d["g_best_lo"]], s=12, marker=mk, facecolors="none", edgecolors=c,
                           linewidths=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(D["manifest"]["sizes"])
        ax.set_xticklabels([str(n) for n in D["manifest"]["sizes"]])
        ax.set_xlim(min(sizes) / 1.3, max(sizes) * 1.3)
        ax.set_title(ds, loc="left")
        ax.set_xlabel("SKUs")
    axs[0][0].set_ylim(-0.04 * ymax, 1.06 * ymax) if ymax > 0 else axs[0][0].set_ylim(-0.5, 1.0)
    axs[0][0].set_ylabel("Gap of the best heuristic (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "figure_B.pdf"), bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["DS-1", "DS-2", "DS-3", "DS-4"])
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    data = load(a)
    if not data:
        sys.exit("no dataset with a manifest")
    per_instance(a, data)
    table_A(a, data)
    table_B(a, data)
    table_C(a, data)
    table_D(a, data)
    if a.figures:
        figures(a, data)


if __name__ == "__main__":
    main()
