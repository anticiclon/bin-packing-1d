#!/usr/bin/env python3
"""Runs the thirty-six constructive heuristics and the lower bound on a dataset (Sections 3, 4 and 6 of the working
document on the heuristics). The bound is computed first, with the lower and with the upper block lengths; the
priced opening rule uses the weights of the second computation.

Block lengths are read from CSV files: files with exact values (column lam, as written by run_algorithm1.py or
combine.py) and, for the block lengths that are not known exactly, files with bounds (columns lo and hi); -1 stands
for a value above the largest bin length. Every item type, cross-section and q <= qmax must appear.

Output in --out:
  bound_<DS>.csv       the bound with the lower block lengths (valid) and with the upper ones (for comparison and
                       for the weights of the priced rule)
  heuristics_<DS>.csv  one row per heuristic: cost, numbers of bins and groups, volumetric utilization, gap to the
                       valid bound, seconds, and the result of the three-dimensional check of a sample of bins
                       (--check3d; bindim/check3d.py): bins checked (check3d_bins) and bins whose packings could not
                       be found again within the limits of the models (check3d_skipped)
  solution_<DS>_<order>_<rule>_<opening>.json (with --save-solutions): [[bin type id, [[sku id, q], ...]], ...]
Every solution is checked by the independent routine (Definition 4.4 with X^+ and T^+) before it is written.

Usage: python scripts/run_heuristics.py --data data --dataset DS-1 --lengths results/DS-1/lambda_DS-1.csv \
           --out results/DS-1 [--intervals FILE ...] [--heuristics interleaved:best_fit:cheapest ...] [--check3d 20]
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bindim.check3d import Reproducer, check_bin                                # noqa: E402
from bindim.data import fits_some_bin, load_instance                             # noqa: E402
from bindim.heuristics import HEURISTICS, Prepared, construct, validate          # noqa: E402
from bindim.lengths import LOWER, UPPER, BlockLengths, read_rows                 # noqa: E402
from bindim.lower_bound import lower_bound                                       # noqa: E402

BOUND_FIELDS = ["dataset", "lengths", "value", "unscaled", "gamma", "sweeps", "seconds", "alpha"]
HEUR_FIELDS = ["dataset", "order", "rule", "opening", "cost", "bins", "groups", "eta", "gap", "seconds",
               "check3d_bins", "check3d_skipped"]


def check3d(inst, lengths, sol, k, rng, solver, time_limit, cache):
    """Three-dimensional check of k random bins of `sol` (bindim/check3d.py): for every group a packing of length at
    most X^+ is found again, the groups are placed side by side and the bin is checked by the validator. `cache`
    keeps the packings found for the next solutions. Returns (bins checked, bins not reproduced within the limits of
    the models); a bin found inconsistent or invalid raises an exception."""
    if "reproducer" not in cache:
        cache["reproducer"] = Reproducer(inst, lengths, solver=solver, threads=1, time_limit=time_limit)
    picked = rng.sample(range(len(sol.bins)), min(k, len(sol.bins)))
    status = [check_bin(cache["reproducer"], sol, j)["status"] for j in picked]
    return status.count("checked"), status.count("not reproduced")


def append_row(path, fields, row):
    new = not os.path.exists(path)
    if not new:
        with open(path, newline="") as f:
            if next(csv.reader(f), None) != fields:
                sys.exit(f"{path} has other columns (written by another version): move it away")
    with open(path, "a", newline="") as f:
        wr = csv.DictWriter(f, fields)
        if new:
            wr.writeheader()
        wr.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--lengths", nargs="+", required=True, help="CSV files (or patterns) with exact block lengths")
    ap.add_argument("--intervals", nargs="*", default=[], help="CSV files (or patterns) with columns lo and hi")
    ap.add_argument("--out", required=True)
    ap.add_argument("--heuristics", nargs="*", default=None,
                    help="order:rule:opening (default: all thirty-six)")
    ap.add_argument("--no-bound", action="store_true")
    ap.add_argument("--save-solutions", action="store_true")
    ap.add_argument("--check3d", type=int, default=0, help="number of random bins of each solution checked in 3D")
    ap.add_argument("--solver", default="gurobi", choices=["gurobi", "highs"])
    ap.add_argument("--time-limit", type=float, default=3600, help="seconds per decision model in --check3d")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bound-rtol", type=float, default=1e-6, help="relative improvement that ends the ascent")
    ap.add_argument("--bound-sweeps", type=int, default=50, help="maximum number of sweeps of the ascent")
    a = ap.parse_args()

    files = []
    for pat in a.lengths + a.intervals:
        found = sorted(glob.glob(pat))
        if not found:
            sys.exit(f"no file matches {pat}")
        files += found
    os.makedirs(a.out, exist_ok=True)
    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset, m=a.m)
    if fits_some_bin(inst):
        sys.exit("some SKUs fit in no bin type")
    t0 = time.time()
    lengths = BlockLengths(inst, read_rows(files))
    print(f"block lengths read in {time.time() - t0:.0f} s from {len(files)} files", flush=True)
    V = sum(s.d * s.volume for s in inst.skus)

    heur = HEURISTICS if a.heuristics is None else [tuple(h.split(":")) for h in a.heuristics]
    unknown = [h for h in heur if h not in HEURISTICS]
    if unknown:
        sys.exit(f"unknown heuristics {unknown}")
    if a.no_bound and any(h[2] == "priced" for h in heur):
        sys.exit("the priced rule needs the weights of the bound: omit --no-bound or the priced heuristics")
    zlb, alpha = None, None
    if not a.no_bound:
        for which in (LOWER, UPPER):
            t0 = time.time()
            b = lower_bound(inst, lengths, which, rtol=a.bound_rtol, max_sweeps=a.bound_sweeps)
            sec = time.time() - t0
            if which == LOWER:
                zlb = b.value
            else:
                alpha = b.alpha
            append_row(os.path.join(a.out, f"bound_{a.dataset}.csv"), BOUND_FIELDS,
                       dict(dataset=a.dataset, lengths=which, value=f"{b.value:.6f}", unscaled=f"{b.unscaled:.6f}",
                            gamma=f"{b.gamma:.12f}", sweeps=b.sweeps, seconds=round(sec, 1),
                            alpha=";".join(f"{x:.6f}" for x in b.alpha)))
            print(f"bound ({which} block lengths): {b.value:.6e}, gamma = {b.gamma:.6f}, {b.sweeps} sweeps, {sec:.0f} s",
                  flush=True)

    t0 = time.time()
    prep = Prepared(inst, lengths, alpha)
    for rule in sorted({h[2] for h in heur}):
        prep.opening_table(rule)
    print(f"opening rules prepared in {time.time() - t0:.0f} s", flush=True)
    rng, cache = random.Random(a.seed), {}
    for h in heur:
        t0 = time.time()
        sol = construct(prep, *h)
        sec = time.time() - t0
        if validate(inst, lengths, sol) != sol.cost:
            raise RuntimeError("cost mismatch")
        c3 = check3d(inst, lengths, sol, a.check3d, rng, a.solver, a.time_limit, cache) if a.check3d else ("", "")
        gap = "" if zlb is None else f"{(sol.cost - zlb) / zlb:.6f}"
        append_row(os.path.join(a.out, f"heuristics_{a.dataset}.csv"), HEUR_FIELDS,
                   dict(dataset=a.dataset, order=h[0], rule=h[1], opening=h[2], cost=sol.cost, bins=len(sol.bins),
                        groups=sum(len(gs) for _, gs in sol.bins),
                        eta=f"{float(Fraction(V, sol.cost)):.6f}", gap=gap, seconds=round(sec, 1),
                        check3d_bins=c3[0], check3d_skipped=c3[1]))
        if a.save_solutions:
            with open(os.path.join(a.out, f"solution_{a.dataset}_{'_'.join(h)}.json"), "w") as f:
                json.dump([[tid, [[sid, q] for sid, q in gs]] for tid, gs in sol.bins], f)
        print(f"{':'.join(h)}: cost {sol.cost}, {len(sol.bins)} bins, gap {gap}, {sec:.0f} s", flush=True)


if __name__ == "__main__":
    main()
