#!/usr/bin/env python3
"""Merges the chunks written by run_algorithm1.py, checks that every item type, cross-section and q is
present exactly once, and writes lambda_<DS>.csv with a short summary.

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
from run_algorithm1 import FIELDS, item_types                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--res", required=True)
    a = ap.parse_args()
    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset)
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    rows = {}
    for f in sorted(glob.glob(os.path.join(a.res, f"lambda_{a.dataset}_*of*.csv"))):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                key = (int(r["l"]), int(r["w"]), int(r["h"]), r["rot"] == "True", int(r["W"]), int(r["H"]), int(r["q"]))
                if key in rows:
                    sys.exit(f"duplicate row {key} in {f}")
                rows[key] = r
    missing = [(it, s, q) for it, qb in item_types(inst) for s in secs for q in range(1, qb + 1)
               if (*it, *s, q) not in rows]
    if missing:
        print(f"{len(missing)} rows missing, e.g. {missing[:3]}")
        sys.exit(1)
    out = os.path.join(a.res, f"lambda_{a.dataset}.csv")
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, FIELDS)
        wr.writeheader()
        wr.writerows(rows[k] for k in sorted(rows))
    meth = Counter(r["method"] for r in rows.values())
    secs_total = sum(float(r["seconds"]) for r in rows.values())
    worst = max(rows.values(), key=lambda r: float(r["seconds"]))
    print(f"{out}: {len(rows)} rows, complete")
    print("methods:", dict(meth))
    print(f"total time {secs_total:.0f} s; slowest: {worst['l']},{worst['w']},{worst['h']},{worst['rot']} "
          f"W={worst['W']} H={worst['H']} q={worst['q']} {worst['seconds']} s, {worst['nvars']} variables")


if __name__ == "__main__":
    main()
