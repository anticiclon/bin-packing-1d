#!/usr/bin/env python3
"""Merges the chunks written by run_algorithm1.py (exact values in lambda_<DS>_*.csv and, from the modes tolerant
and bounds, intervals in intervals_<DS>_*.csv), checks that every item type, cross-section and q is present exactly
once, and writes lambda_<DS>.csv (and intervals_<DS>.csv if there are intervals) with a short summary.

Usage: python scripts/combine.py --data data --dataset DS-4 --res results/DS-4
"""
import argparse
import csv
import glob
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bindim.data import load_instance                               # noqa: E402
from run_algorithm1 import FIELDS, INTERVAL_FIELDS, item_types      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--res", required=True)
    a = ap.parse_args()
    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset)
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    rows, irows = {}, {}
    for kind, store in (("lambda", rows), ("intervals", irows)):
        for f in sorted(glob.glob(os.path.join(a.res, f"{kind}_{a.dataset}_*of*.csv"))):
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    key = (int(r["l"]), int(r["w"]), int(r["h"]), r["rot"] == "True", int(r["W"]), int(r["H"]),
                           int(r["q"]))
                    if key in rows or key in irows:
                        sys.exit(f"duplicate row {key} in {f}")
                    store[key] = r
    missing = [(it, s, q) for it, qb in item_types(inst) for s in secs for q in range(1, qb + 1)
               if (*it, *s, q) not in rows and (*it, *s, q) not in irows]
    if missing:
        print(f"{len(missing)} rows missing, e.g. {missing[:3]}")
        sys.exit(1)
    out = os.path.join(a.res, f"lambda_{a.dataset}.csv")
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, FIELDS)
        wr.writeheader()
        wr.writerows(rows[k] for k in sorted(rows))
    if irows:
        iout = os.path.join(a.res, f"intervals_{a.dataset}.csv")
        with open(iout, "w", newline="") as fh:
            wr = csv.DictWriter(fh, INTERVAL_FIELDS)
            wr.writeheader()
            wr.writerows(irows[k] for k in sorted(irows))
        print(f"{iout}: {len(irows)} intervals in {len({k[:4] for k in irows})} item types")
    meth = Counter(r["method"] for r in rows.values())
    secs_total = sum(float(r["seconds"]) for r in list(rows.values()) + list(irows.values()))
    print(f"{out}: {len(rows)} rows, complete")
    print("methods:", dict(meth))
    if rows:
        worst = max(rows.values(), key=lambda r: float(r["seconds"]))
        print(f"total time {secs_total:.0f} s; slowest exact value: {worst['l']},{worst['w']},{worst['h']},"
              f"{worst['rot']} W={worst['W']} H={worst['H']} q={worst['q']} {worst['seconds']} s, {worst['nvars']} "
              f"variables")


if __name__ == "__main__":
    main()
