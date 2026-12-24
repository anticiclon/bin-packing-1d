#!/usr/bin/env python3
"""Three-dimensional check of saved solutions of a complete dataset: for each solution file, the independent check of
Definition 4.4 with X^+ and T^+, and the three-dimensional arrangement of --k random bins built from blocks recomputed
by Algorithm 1 and checked by the validator (the routine check3d of run_heuristics.py; a bin with a block that
Algorithm 1 cannot compute within the limits is counted as skipped). The bins checked are drawn with a seed made of
--seed and the name of the file, so a rerun checks the same bins.

Writes one row per file to --out (CSV): file, cost, bins, checked, skipped, seconds. A failed check raises an
exception, and the files already checked keep their rows.

Usage: python scripts/check3d_solutions.py --data data --dataset DS-1 --lengths results/DS-1/lambda_DS-1.csv \
           --intervals results/DS-1/intervals_DS-1.csv --solutions 'results/DS-1/heuristics/solution_*.json' \
           --out results/DS-1/heuristics/check3d_DS-1.csv [--k 20] [--solver gurobi] [--time-limit 600]
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bindim.data import fits_some_bin, load_instance                           # noqa: E402
from bindim.heuristics import validate                                         # noqa: E402
from bindim.lengths import BlockLengths, read_rows                             # noqa: E402
from bindim.milp1d import Solution1D                                           # noqa: E402
from improve_full import expand                                                # noqa: E402
from run_heuristics import append_row, check3d                                 # noqa: E402

FIELDS = ["file", "cost", "bins", "checked", "skipped", "seconds"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--lengths", nargs="+", required=True)
    ap.add_argument("--intervals", nargs="*", default=[])
    ap.add_argument("--solutions", nargs="+", required=True, help="solution files (or patterns)")
    ap.add_argument("--out", required=True, help="CSV file; rows are appended")
    ap.add_argument("--k", type=int, default=20, help="random bins checked in each solution")
    ap.add_argument("--solver", default="gurobi", choices=["gurobi", "highs"])
    ap.add_argument("--time-limit", type=float, default=600, help="seconds per block model")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset, m=a.m)
    if fits_some_bin(inst):
        sys.exit("some SKUs fit in no bin type")
    lengths = BlockLengths(inst, read_rows(expand(a.lengths + a.intervals)))
    V = {t.id: t.V for t in inst.bin_types}
    cache = {}
    for path in expand(a.solutions):
        t0 = time.time()
        with open(path) as f:
            bins = [(tid, [(sid, int(q)) for sid, q in gs]) for tid, gs in json.load(f)]
        sol = Solution1D(sum(V[tid] for tid, _ in bins), bins)
        validate(inst, lengths, sol)
        rng = random.Random(f"{a.seed}:{os.path.basename(path)}")
        checked, skipped = check3d(inst, lengths, sol, a.k, rng, a.solver, a.time_limit, cache)
        append_row(a.out, FIELDS, dict(file=os.path.basename(path), cost=sol.cost, bins=len(bins), checked=checked,
                                       skipped=skipped, seconds=round(time.time() - t0, 1)))
        print(f"{os.path.basename(path)}: {checked} bins checked, {skipped} skipped, {time.time() - t0:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()
