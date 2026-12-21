#!/usr/bin/env python3
"""Compares the heuristics computed again by scripts/heuristics_small.py with the results of scripts/run_small.py on
the small instances (the optimal cost z* or the interval that contains it, and the heuristics of run_small.py).

For every instance, z* lies in [z^low, z^up], with z^low = z^up = z* if the model was solved to optimality and
otherwise z^low = max(z^LB, z^B) (z^LB if the solver proved no bound or the model was not solved) and z^up the
smallest cost known: that of the model, if any, and that of the best heuristic computed again. Gaps are relative to
the smaller value: g_h = (z^h - z*)/z*, within [(z^h - z^up)/z^up, (z^h - z^low)/z^low] when z* is not known.

Writes to --out:
  heuristics_new_<DS>.csv  one row per instance and heuristic: cost, gap to z^LB, g_h or its interval
  table_C_new.csv          per heuristic and dataset: mean and largest g_h over the instances solved to optimality,
                           instances with g_h = 0 (as Table C of aggregate_small.py)
  table_H.csv              per dataset and number of SKUs: instances, optimal instances, median g of the best
                           heuristic before and after (optimal instances), median improvement of the best heuristic
                           (before - after)/after, instances where the best heuristic is cheaper than the solution of
                           the model or equal to it, and median upper end of the gap of the best heuristic
  missing_new.txt          instances without a result of heuristics_small.py
Usage: python scripts/compare_small.py --instances results/small --out results/small/analysis_new
"""
import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bindim.data import catalog                                                          # noqa: E402
from bindim.heuristics import HEURISTICS                                                 # noqa: E402
from aggregate_small import solver_bound, write_csv                                      # noqa: E402


def med(v):
    return statistics.median(v) if v else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["DS-1", "DS-2", "DS-3", "DS-4"])
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    keys = [":".join(h) for h in HEURISTICS]
    tabC = {k: {} for k in keys}
    rowsH, missing = [], []
    for ds in a.datasets:
        folder = os.path.join(a.instances, ds)
        mp = os.path.join(folder, f"manifest_{ds}.json")
        if not os.path.exists(mp):
            print(f"{ds}: no manifest, skipped", flush=True)
            continue
        with open(mp) as f:
            man = json.load(f)
        gcd = math.gcd(*(t.V for t in catalog(ds)))
        rows, cells = [], {}
        for e in man["instances"]:
            po = os.path.join(folder, "runs", f"{e['name']}.json")
            pn = os.path.join(folder, "heuristics", f"{e['name']}.json")
            if not (os.path.exists(po) and os.path.exists(pn)):
                missing.append(e["name"])
                continue
            with open(po) as f:
                old = json.load(f)
            with open(pn) as f:
                new = json.load(f)
            if (old["name"], new["name"]) != (e["name"], e["name"]) or not old["skus"] == new["skus"] == e["skus"]:
                raise ValueError(f"{e['name']}: results do not match the manifest")
            if [":".join((h["order"], h["rule"], h["opening"])) for h in new["heuristics"]] != keys:
                raise ValueError(f"{pn}: heuristics differ from bindim.heuristics.HEURISTICS")
            m = old["milp"]
            zLB, zM, zB = old["bound"]["value"], m["cost"], solver_bound(old, gcd)
            zN = new["z_H"]
            opt = m["outcome"] == "optimal"
            zup = zM if opt else min(z for z in (zM, zN) if z is not None)
            zlow = zM if opt else (zLB if zB is None else max(zLB, zB))
            if zN < zlow or (opt and zN < zM):
                raise ValueError(f"{e['name']}: best heuristic below the lower end of z*")
            for h, k in zip(new["heuristics"], keys):
                z = h["cost"]
                row = dict(dataset=ds, name=e["name"], n=e["n"], r=e["r"], outcome=m["outcome"], heuristic=k,
                           cost=z, bins=h["bins"], groups=h["groups"], seconds=h["seconds"], a=(z - zLB) / zLB,
                           g=(z - zM) / zM if opt else None, g_lo=(z - zup) / zup, g_hi=(z - zlow) / zlow)
                rows.append(row)
                if opt:
                    tabC[k].setdefault(ds, []).append(row["g"])
            c = cells.setdefault(e["n"], dict(inst=0, opt=0, g_old=[], g_new=[], impr=[], below=0, equal=0, hi=[]))
            c["inst"] += 1
            c["impr"].append((old["z_H"] - zN) / zN)
            c["hi"].append((zN - zlow) / zlow)
            if opt:
                c["opt"] += 1
                c["g_old"].append((old["z_H"] - zM) / zM)
                c["g_new"].append((zN - zM) / zM)
            if zM is not None:
                c["below"] += zN < zM
                c["equal"] += zN == zM
        if rows:
            write_csv(os.path.join(a.out, f"heuristics_new_{ds}.csv"), list(rows[0]), rows)
        for n in sorted(cells):
            c = cells[n]
            rowsH.append(dict(dataset=ds, n=n, instances=c["inst"], optimal=c["opt"],
                              g_best_before_median=med(c["g_old"]), g_best_after_median=med(c["g_new"]),
                              improvement_median=med(c["impr"]), cheaper_than_model=c["below"],
                              equal_to_model=c["equal"], g_best_after_hi_median=med(c["hi"])))
        print(f"{ds}: {sum(c['inst'] for c in cells.values())} instances compared", flush=True)
    rowsC = []
    for k in keys:
        row = dict(zip(("order", "rule", "opening"), k.split(":")))
        for ds in a.datasets:
            g = tabC[k].get(ds, [])
            row.update({f"{ds}_mean": statistics.fmean(g) if g else None, f"{ds}_max": max(g) if g else None,
                        f"{ds}_optimal": sum(x == 0 for x in g), f"{ds}_instances": len(g)})
        rowsC.append(row)
    write_csv(os.path.join(a.out, "table_C_new.csv"), list(rowsC[0]), rowsC)
    if rowsH:
        write_csv(os.path.join(a.out, "table_H.csv"), list(rowsH[0]), rowsH)
    with open(os.path.join(a.out, "missing_new.txt"), "w") as f:
        f.writelines(f"{x}\n" for x in missing)
    print(f"{len(missing)} instances without results", flush=True)


if __name__ == "__main__":
    main()
