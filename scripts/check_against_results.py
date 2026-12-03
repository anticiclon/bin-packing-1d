#!/usr/bin/env python3
"""Real-scale check of the current Algorithm 1 against block lengths already computed (by any earlier version) in
the result files of a dataset. Every value is exact in both, so they must coincide. The sample is drawn among the
item types with the most values that needed the block model, which are the ones the changes affect.

Usage: python3 scripts/check_against_results.py --data data --dataset DS-4 --results results/DS-4 --sample 300
"""
import argparse
import collections
import csv
import glob
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bindim.block import INF, SolverIncomplete, algorithm1      # noqa: E402
from bindim.data import load_instance                           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--files", type=int, default=20, help="result files read (types are drawn from them)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--solver", default="gurobi")
    ap.add_argument("--time-limit", type=float, default=3600)
    ap.add_argument("--max-nnz", type=float, default=5e7)
    a = ap.parse_args()
    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset)
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    Lbar = max(t.L for t in inst.bin_types)
    files = sorted(glob.glob(os.path.join(a.results, "lambda_*.csv")))
    files = random.Random(a.seed).sample(files, min(a.files, len(files)))
    old = collections.defaultdict(dict)
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                it = (int(r["l"]), int(r["w"]), int(r["h"]), r["rot"] == "True")
                old[it][(int(r["W"]), int(r["H"]), int(r["q"]))] = (int(r["lam"]), r["method"])
    nmodel = {it: sum(m.startswith("model") for _, m in d.values()) for it, d in old.items()}
    sample = sorted((it for it in old if nmodel[it] > 0), key=lambda it: (-nmodel[it], it))[:a.sample]
    diff = skipped = values = 0
    methods = collections.Counter()
    t0 = time.time()
    for it in sample:
        qbar = max(q for (_, _, q) in old[it])
        try:
            res = algorithm1(it, qbar, secs, Lbar, solver=a.solver, threads=a.threads, time_limit=a.time_limit,
                             max_nnz=a.max_nnz)
        except SolverIncomplete as e:
            skipped += 1
            print(f"{it}: unfinished ({e})", flush=True)
            continue
        for (W, H, q), (lam, m) in old[it].items():
            new = res[(W, H)][q]
            values += 1
            if (-1 if new.lam == INF else int(new.lam)) != lam:
                diff += 1
                print(f"DIFFERENCE {it} {W}x{H} q={q}: stored {lam} ({m}), now {new.lam} ({new.method})", flush=True)
            if m.startswith("model"):
                methods[new.method.split(":")[0] + ":" + new.method.split(":")[1] if ":" in new.method else new.method] += 1
    print(f"{len(sample) - skipped} item types checked ({skipped} unfinished), {values} values, {diff} differences, "
          f"{time.time() - t0:.0f} s")
    print("method now used for the values that needed the model before:", dict(methods.most_common()))
    sys.exit(1 if diff else 0)


if __name__ == "__main__":
    main()
