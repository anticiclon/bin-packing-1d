#!/usr/bin/env python3
"""Removes the intervals of the item types computed without any model (mode bounds of run_algorithm1.py), so that a
run in mode tolerant computes these item types again, with models.

An item type counts as computed with models if any of its rows (exact values or intervals) has a method starting
with "failed", "seeded" or "budget", which only the mode tolerant writes, or if it has no interval at all. The
intervals of the other item types are removed from the files intervals_<DS>_*of*.csv, after copying the files that
change to a backup folder. Their exact values stay in lambda_<DS>_*of*.csv: run_algorithm1.py finds these item types
incomplete, removes their remaining rows and computes them again.

The numbers of the chunks concerned are written, one per line, to --chunklist (for CHUNKLIST in
euler/run_algorithm1.pbs).

Usage: python scripts/drop_bound_intervals.py --res results/DS-4 --dataset DS-4 --chunklist rerun_DS-4.txt [--dry-run]
"""
import argparse
import csv
import glob
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_algorithm1 import _type_of                                   # noqa: E402

MODELED = ("failed", "seeded", "budget")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True, help="folder with the chunk files of the dataset")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--chunklist", required=True, help="file for the numbers of the chunks concerned")
    ap.add_argument("--dry-run", action="store_true", help="report without changing any file")
    a = ap.parse_args(argv)

    pat = re.compile(rf"intervals_{re.escape(a.dataset)}_(\d+)of(\d+)\.csv$")
    lam_files = sorted(glob.glob(os.path.join(a.res, f"lambda_{a.dataset}_*of*.csv")))
    int_files = sorted(f for f in glob.glob(os.path.join(a.res, f"intervals_{a.dataset}_*of*.csv"))
                       if pat.search(os.path.basename(f)))
    if not int_files:
        sys.exit(f"no files intervals_{a.dataset}_*of*.csv in {a.res}")
    if len({pat.search(os.path.basename(f)).group(2) for f in int_files}) != 1:
        sys.exit("the interval files do not share the number of chunks")

    modeled, with_intervals, data = set(), set(), {}
    for f in lam_files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["method"].startswith(MODELED):
                    modeled.add(_type_of(r))
    for f in int_files:
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            rows = list(rd)
        data[f] = (rd.fieldnames, rows)
        for r in rows:
            with_intervals.add(_type_of(r))
            if r["method"].startswith(MODELED):
                modeled.add(_type_of(r))
    drop = with_intervals - modeled

    changed, removed = [], 0
    for f, (fields, rows) in data.items():
        keep = [r for r in rows if _type_of(r) not in drop]
        if len(keep) < len(rows):
            changed.append((f, fields, keep))
            removed += len(rows) - len(keep)
    chunks = sorted(int(pat.search(os.path.basename(f)).group(1)) for f, _, _ in changed)
    print(f"{len(with_intervals)} item types with intervals, {len(modeled & with_intervals)} of them computed with "
          f"models; {len(drop)} item types to compute again ({removed} intervals) in {len(chunks)} chunks")
    if a.dry_run:
        return
    backup = os.path.join(a.res, "backup_intervals_" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(backup)
    for f, fields, keep in changed:
        shutil.copy2(f, backup)
        tmp = f + ".tmp"
        with open(tmp, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fields)
            wr.writeheader()
            wr.writerows(keep)
        os.replace(tmp, f)
    with open(a.chunklist, "w") as fh:
        fh.writelines(f"{c}\n" for c in chunks)
    print(f"original files copied to {backup}; chunk numbers written to {a.chunklist}")


if __name__ == "__main__":
    main()
