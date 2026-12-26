#!/usr/bin/env python3
"""Writes the groups of the separate jobs of the third pilot once, for every job of a candidate to read
(scripts/improve_jobs.py --groups-file). Computed in each job, the groups could differ between nodes, since the
prices that order the bins by slack can differ in their last bits with the arithmetic of each processor.

Two ways:
  from the rule (bindim/jobs.py): reads the starting solution and computes the bound and its prices, as the jobs do;
  --from-jobs DIR: takes the groups recorded by the complete set of jobs of a candidate in DIR (job_<DS>_*.json),
    after checking that they form a partition of the starting solution with the sizes of the rule, so that another
    candidate uses exactly the same groups.

Usage: python scripts/write_groups.py --data data --dataset DS-4 --lengths results/DS-4/lambda_DS-4.csv \
           --intervals results/DS-4/intervals_DS-4.csv --heuristics-dir results/DS-4/heuristics \
           --bins-per-job 20000 --out results/DS-4/third/groups_DS-4.json
       python scripts/write_groups.py --dataset DS-4 --from-jobs results/DS-4/third/A \
           --out results/DS-4/third/groups_DS-4.json
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bindim.jobs import form_groups, write_groups                              # noqa: E402


def from_jobs(directory, dataset):
    paths = sorted(glob.glob(os.path.join(directory, f"job_{dataset}_*.json")))
    if not paths:
        sys.exit(f"no job_{dataset}_*.json in {directory}")
    recs = sorted((json.load(open(p)) for p in paths), key=lambda r: r["candidate"]["index"])
    P = recs[0]["candidate"]["jobs"]
    if [r["candidate"]["index"] for r in recs] != list(range(P)):
        sys.exit(f"{directory} does not hold the {P} jobs of one candidate")
    for r in recs:
        if (r["start"] != recs[0]["start"] or r["candidate"]["bins_per_job"] != recs[0]["candidate"]["bins_per_job"]
                or r["dataset"] != dataset):
            sys.exit("the jobs differ in their dataset, starting solution or bins per job")
    return recs[0]["start"], recs[0]["candidate"]["bins_per_job"], [r["group"]["indices"] for r in recs]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from-jobs", help="take the groups of the jobs of a candidate in this folder")
    ap.add_argument("--data")
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--lengths", nargs="+", default=[])
    ap.add_argument("--intervals", nargs="*", default=[])
    ap.add_argument("--heuristics-dir")
    ap.add_argument("--bins-per-job", type=int, default=20000)
    ap.add_argument("--bound-rtol", type=float, default=1e-6)
    ap.add_argument("--bound-sweeps", type=int, default=50)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if os.path.exists(a.out) and not a.force:
        sys.exit(f"{a.out} exists; use --force to write it again")
    if a.from_jobs:
        start, per_job, groups = from_jobs(a.from_jobs, a.dataset)
        source = f"jobs of {a.from_jobs}"
    else:
        if not (a.data and a.lengths and a.heuristics_dir):
            sys.exit("--data, --lengths and --heuristics-dir are required without --from-jobs")
        from bindim.data import load_instance
        from bindim.improve import bound_prices
        from bindim.lengths import LOWER, BlockLengths, read_rows
        from bindim.lower_bound import lower_bound
        from improve_full import expand, read_start, recorded_bound
        from improve_jobs import slacks
        inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset, m=a.m)
        lengths = BlockLengths(inst, read_rows(expand(a.lengths + a.intervals)))
        hname, sol, _ = read_start(a.heuristics_dir, a.dataset, inst, lengths)
        b = lower_bound(inst, lengths, LOWER, rtol=a.bound_rtol, max_sweeps=a.bound_sweeps)
        zrec = recorded_bound(a.heuristics_dir, a.dataset)
        if abs(b.value - zrec) > 1e-9 * abs(zrec):
            sys.exit(f"bound {b.value!r} differs from the recorded value {zrec!r}")
        prices = bound_prices(inst, lengths, b)
        start, per_job = dict(heuristic=hname, cost=sol.cost, bins=len(sol.bins)), a.bins_per_job
        groups = form_groups(sol.bins, slacks(inst, sol.bins, prices), per_job)
        source = "rule"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_groups(a.out, a.dataset, start, per_job, groups, source)
    print(f"{a.out}: {len(groups)} groups of {sorted({len(g) for g in groups})} bins ({source})", flush=True)


if __name__ == "__main__":
    main()
