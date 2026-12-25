#!/usr/bin/env python3
"""Three-dimensional check of saved solutions of a complete dataset.

For each solution file: the independent check of Definition 4.4 with X^+ and T^+, and the three-dimensional check of
--k bins drawn at random (all the bins if there are fewer): for every group of a bin, a packing of length at most
X^+ is found again by the routes of bindim/check3d.py, the groups are placed side by side and the bin is checked by
the validator. No bin is skipped: a bin whose packings cannot be found within the limits of the models is reported as
not reproduced. The bins are drawn with a seed made of --seed and the name of the file, as in the earlier check, so a
rerun checks the same bins.

With --index I only the I-th file of the sorted list of --solutions is checked (one task of an array job). Each file
gets a CSV file check3d_<name of the solution file>.csv in --out-dir, with one row per bin, written as soon as the bin
is checked: file, bin, type, groups (sku:q;...), status, routes (one per group), seconds, note. The status is
  checked          every group reproduced and the bin valid;
  not reproduced   some group not reproduced within the limits (its route is '-');
  inconsistent     a decision model proves that no packing of length X^+ exists, or the groups exceed the length of
                   the bin: a recorded block length is wrong (the message is in note);
  invalid          the validator rejects the bin (the message is in note).
A rerun keeps the rows already written and checks only the remaining bins. The script ends with a nonzero status if
some bin is inconsistent or invalid.

With --summarize the per-file CSV files are read and one row per solution file is written to --out: file, bins,
sampled, rows, checked, not_reproduced, inconsistent, invalid, missing, seconds and the number of groups found by
each route.

Usage: python scripts/check3d_solutions.py --data data --dataset DS-1 --lengths results/DS-1/lambda_DS-1.csv \
           --intervals results/DS-1/intervals_DS-1.csv --solutions 'results/DS-1/heuristics/solution_DS-1_*.json' \
           --out-dir results/DS-1/heuristics/check3d [--index 0] [--k 20] [--solver gurobi] [--threads 8] \
           [--time-limit 3600] [--max-nnz 5e7]
       python scripts/check3d_solutions.py --summarize --solutions 'results/DS-1/heuristics/solution_DS-1_*.json' \
           --out-dir results/DS-1/heuristics/check3d --out results/DS-1/heuristics/check3d_DS-1.csv
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bindim.block import Inconsistency                                         # noqa: E402
from bindim.check3d import ROUTES, Reproducer, check_bin, sample_bins           # noqa: E402
from bindim.data import fits_some_bin, load_instance                           # noqa: E402
from bindim.heuristics import validate                                         # noqa: E402
from bindim.lengths import BlockLengths, read_rows                             # noqa: E402
from bindim.milp1d import Solution1D                                           # noqa: E402
from bindim.validate import InvalidSolution                                    # noqa: E402
from improve_full import expand                                                # noqa: E402
from run_heuristics import append_row                                          # noqa: E402

FIELDS = ["file", "bin", "type", "groups", "status", "routes", "seconds", "note"]
STATUSES = ["checked", "not reproduced", "inconsistent", "invalid"]
SUMMARY = ["file", "bins", "sampled", "rows", "checked", "not_reproduced", "inconsistent", "invalid", "missing",
           "seconds"] + [f"route_{r}" for r in ROUTES]


def read_bins(path):
    with open(path) as f:
        return [(tid, [(sid, int(q)) for sid, q in gs]) for tid, gs in json.load(f)]


def rows_path(out_dir, path):
    return os.path.join(out_dir, f"check3d_{os.path.splitext(os.path.basename(path))[0]}.csv")


def read_done(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {int(r["bin"]): r for r in csv.DictReader(f)}


def check_file(path, inst, lengths, rep, a):
    """Checks the sampled bins of one solution file not yet in its CSV file; returns the number of bins found
    inconsistent or invalid (in this run or an earlier one)."""
    t0 = time.time()
    bins = read_bins(path)
    V = {t.id: t.V for t in inst.bin_types}
    sol = Solution1D(sum(V[tid] for tid, _ in bins), bins)
    validate(inst, lengths, sol)
    name, out = os.path.basename(path), rows_path(a.out_dir, path)
    done = read_done(out)
    picked = sample_bins(sol, a.k, a.seed, name)
    if set(done) - set(picked):
        sys.exit(f"{out} has bins that are not in the sample of {name}: was it written with other --k or --seed?")
    for n, j in enumerate(picked, 1):
        if j in done:
            continue
        t1 = time.time()
        try:
            row = check_bin(rep, sol, j)
            row["note"] = ""
        except (Inconsistency, InvalidSolution) as e:
            tid, groups = sol.bins[j]
            row = dict(bin=j, type=tid, groups=";".join(f"{sid}:{q}" for sid, q in groups),
                       status="inconsistent" if isinstance(e, Inconsistency) else "invalid", routes="",
                       seconds=round(time.time() - t1, 3), note=str(e))
        row["file"] = name
        append_row(out, FIELDS, row)
        done[j] = row
        print(f"{name}: bin {j} ({n}/{len(picked)}): {row['status']}, routes {row['routes'] or '-'}, "
              f"{row['seconds']:.0f} s", flush=True)
    bad = sum(r["status"] in ("inconsistent", "invalid") for r in done.values())
    count = {s: sum(r["status"] == s for r in done.values()) for s in STATUSES}
    print(f"{name}: " + ", ".join(f"{c} {s}" for s, c in count.items()) + f" of {len(picked)} bins, "
          f"{time.time() - t0:.0f} s", flush=True)
    return bad


def summarize(a):
    files = expand(a.solutions)
    total = {k: 0 for k in SUMMARY[1:]}
    for path in files:
        bins = read_bins(path)
        sampled = min(a.k, len(bins))
        done = read_done(rows_path(a.out_dir, path))
        routes = [r for x in done.values() for r in x["routes"].split(";") if x["routes"]]
        row = dict(file=os.path.basename(path), bins=len(bins), sampled=sampled, rows=len(done),
                   **{s.replace(" ", "_"): sum(x["status"] == s for x in done.values()) for s in STATUSES},
                   missing=sampled - len(done), seconds=round(sum(float(x["seconds"]) for x in done.values()), 1),
                   **{f"route_{r}": routes.count(r) for r in ROUTES})
        append_row(a.out, SUMMARY, row)
        for k in total:
            total[k] += row[k]
    print(f"{len(files)} solutions: " + ", ".join(f"{k} {round(v, 1)}" for k, v in total.items()), flush=True)
    complete = total["checked"] == total["sampled"]
    print("every sampled bin checked" if complete else "NOT every sampled bin checked", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--dataset")
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--lengths", nargs="+", default=[])
    ap.add_argument("--intervals", nargs="*", default=[])
    ap.add_argument("--solutions", nargs="+", required=True, help="solution files (or patterns)")
    ap.add_argument("--out-dir", required=True, help="folder of the CSV files of the bins")
    ap.add_argument("--index", type=int, default=None, help="check only the I-th file of the sorted list")
    ap.add_argument("--k", type=int, default=20, help="random bins checked in each solution")
    ap.add_argument("--solver", default="gurobi", choices=["gurobi", "highs"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=3600, help="seconds per decision model")
    ap.add_argument("--max-nnz", type=float, default=5e7, help="largest number of nonzeros of a decision model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarize", action="store_true", help="summarize the CSV files of --out-dir into --out")
    ap.add_argument("--out", help="summary CSV file (with --summarize); rows are appended")
    a = ap.parse_args(argv)
    if a.summarize:
        if not a.out:
            sys.exit("--summarize needs --out")
        return summarize(a)
    if not (a.data and a.dataset and a.lengths):
        sys.exit("--data, --dataset and --lengths are required")
    files = expand(a.solutions)
    if a.index is not None:
        if not 0 <= a.index < len(files):
            sys.exit(f"--index {a.index}: there are {len(files)} solution files")
        files = [files[a.index]]
    os.makedirs(a.out_dir, exist_ok=True)
    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset, m=a.m)
    if fits_some_bin(inst):
        sys.exit("some SKUs fit in no bin type")
    lengths = BlockLengths(inst, read_rows(expand(a.lengths + a.intervals)))
    rep = Reproducer(inst, lengths, solver=a.solver, threads=a.threads, time_limit=a.time_limit,
                     max_nnz=a.max_nnz)
    bad = sum(check_file(path, inst, lengths, rep, a) for path in files)
    if bad:
        sys.exit(f"{bad} bins inconsistent or invalid")


if __name__ == "__main__":
    main()
