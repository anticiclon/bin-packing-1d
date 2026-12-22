#!/usr/bin/env python3
"""Compares the improvement with the exact model (scripts/improve_small.py) with the results of scripts/run_small.py
and scripts/heuristics_small.py on the small instances.

z* lies in [z^low, z^up] as in scripts/compare_small.py, with z^up the smallest cost known, now including that of
the improved solution z^I. Gaps are relative to the smaller value: g = (z^I - z*)/z* on the instances solved to
optimality, and the upper end (z^I - z^low)/z^low otherwise.

Writes to --out:
  improve_<DS>.csv   one row per instance: start cost (best heuristic), final cost, gaps, parts solved, improved
                     and solved to optimality, rounds and final size limit, time of the last replacement, how it
                     stopped
  table_I.csv        per dataset and number of SKUs: instances, optimal instances, median g of the start and of
                     the final solution (optimal instances), median improvement (start - final)/final, instances
                     where the final solution is cheaper than the solution of the model of the whole instance or
                     equal to it, median upper end of the final gap, median number of parts, share of the parts
                     solved to optimality within the time limit per part, parts whose model failed (none expected),
                     median number of rounds, median time of the last replacement, instances stopped by the total
                     time limit and by the cap on the size limit
  missing_improve.txt  instances without a result of improve_small.py
Usage: python scripts/compare_improve.py --instances results/small --out results/small/analysis_improve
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
    rowsI, missing = [], []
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
            paths = [os.path.join(folder, d, f"{e['name']}.json") for d in ("runs", "heuristics", "improve")]
            if not all(os.path.exists(p) for p in paths):
                missing.append(e["name"])
                continue
            old, heur, imp = (json.load(open(p)) for p in paths)
            if not all(x["name"] == e["name"] and x["skus"] == e["skus"] for x in (old, heur, imp)):
                raise ValueError(f"{e['name']}: results do not match the manifest")
            if imp["start_cost"] != heur["z_H"]:
                raise ValueError(f"{e['name']}: the improvement did not start from the best heuristic solution")
            m = old["milp"]
            zLB, zM, zB = old["bound"]["value"], m["cost"], solver_bound(old, gcd)
            z0, zI = imp["start_cost"], imp["cost"]
            opt = m["outcome"] == "optimal"
            zlow = zM if opt else (zLB if zB is None else max(zLB, zB))
            if zI > z0 or zI < zlow or (opt and zI < zM):
                raise ValueError(f"{e['name']}: final cost outside [z^low, start]")
            last = imp["history"][-1][0] if len(imp["history"]) > 1 else 0.0
            row = dict(dataset=ds, name=e["name"], n=e["n"], r=e["r"], outcome=m["outcome"], z_start=z0, z_final=zI,
                       z_MILP=zM, z_low=zlow, g_start=(z0 - zM) / zM if opt else None,
                       g_final=(zI - zM) / zM if opt else None, g_final_hi=(zI - zlow) / zlow,
                       improvement=(z0 - zI) / zI, parts=imp["parts_solved"], parts_improved=imp["parts_improved"],
                       parts_optimal=imp["parts_optimal"], parts_failure=imp["parts_failure"],
                       seeds_skipped=imp["seeds_skipped"], rounds=imp["rounds"],
                       nu_final=imp["nu_final"],
                       last_replacement=last, stopped=imp["stopped"], seconds=imp["seconds"])
            rows.append(row)
            c = cells.setdefault(e["n"], dict(inst=0, opt=0, g0=[], gI=[], impr=[], below=0, equal=0, hi=[],
                                              parts=[], popt=0, ptot=0, fail=0, rounds=[], last=[], by_time=0,
                                              by_cap=0))
            c["inst"] += 1
            c["impr"].append(row["improvement"])
            c["hi"].append(row["g_final_hi"])
            c["parts"].append(imp["parts_solved"])
            c["popt"] += imp["parts_optimal"]
            c["ptot"] += imp["parts_solved"]
            c["fail"] += imp["parts_failure"]
            c["rounds"].append(imp["rounds"])
            c["by_time"] += imp["stopped"] == "time"
            c["by_cap"] += imp["stopped"] == "cap"
            c["last"].append(last)
            if opt:
                c["opt"] += 1
                c["g0"].append(row["g_start"])
                c["gI"].append(row["g_final"])
            if zM is not None:
                c["below"] += zI < zM
                c["equal"] += zI == zM
        if rows:
            write_csv(os.path.join(a.out, f"improve_{ds}.csv"), list(rows[0]), rows)
        for n in sorted(cells):
            c = cells[n]
            rowsI.append(dict(dataset=ds, n=n, instances=c["inst"], optimal=c["opt"],
                              g_start_median=med(c["g0"]), g_final_median=med(c["gI"]),
                              improvement_median=med(c["impr"]), cheaper_than_model=c["below"],
                              equal_to_model=c["equal"], g_final_hi_median=med(c["hi"]),
                              parts_median=med(c["parts"]),
                              parts_optimal_share=c["popt"] / c["ptot"] if c["ptot"] else None,
                              parts_failure=c["fail"], rounds_median=med(c["rounds"]),
                              last_replacement_median=med(c["last"]), stopped_by_time=c["by_time"],
                              stopped_by_cap=c["by_cap"]))
        print(f"{ds}: {sum(c['inst'] for c in cells.values())} instances compared", flush=True)
    if rowsI:
        write_csv(os.path.join(a.out, "table_I.csv"), list(rowsI[0]), rowsI)
    with open(os.path.join(a.out, "missing_improve.txt"), "w") as f:
        f.writelines(f"{x}\n" for x in missing)
    print(f"{len(missing)} instances without results", flush=True)


if __name__ == "__main__":
    main()
