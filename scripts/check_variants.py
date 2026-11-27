#!/usr/bin/env python3
"""Real-scale cross-check of Algorithm 1 on a random sample of item types of a dataset: the default method
must give the same block lengths as the method without the meet-in-the-middle reduction and as the default
method solved with HiGHS. Intended for the cluster (full Gurobi license).

Usage: python scripts/check_variants.py --data data --dataset DS-3 --sample 50 --seed 1 [--qmax 20]
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bindim.block import algorithm1                 # noqa: E402
from bindim.data import load_instance               # noqa: E402
from run_algorithm1 import item_types               # noqa: E402


def lams(res):
    return {s: [r.lam for r in v[1:]] for s, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--qmax", type=int, default=None, help="cap on q (to keep the check affordable)")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset)
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    Lbar = max(t.L for t in inst.bin_types)
    types = item_types(inst)
    sample = random.Random(a.seed).sample(types, min(a.sample, len(types)))
    bad = 0
    for it, qb in sample:
        qb = min(qb, a.qmax) if a.qmax else qb
        t0 = time.time()
        ref = lams(algorithm1(it, qb, secs, Lbar, solver="gurobi", threads=a.threads))
        v1 = lams(algorithm1(it, qb, secs, Lbar, solver="gurobi", threads=a.threads, use_mim=False))
        v2 = lams(algorithm1(it, qb, secs, Lbar, solver="highs"))
        ok = ref == v1 == v2
        bad += not ok
        print(f"{it} qbar={qb}: {'ok' if ok else 'DIFFERENT'} ({time.time() - t0:.1f} s)", flush=True)
    print(f"{len(sample)} item types checked, {bad} with differences")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
