#!/usr/bin/env python3
"""Periodicity of the block lengths lambda(q) of a cross-section, and its value as a predictor.

A sequence a(1..n) is taken as periodic with period p (items) and increment theta (length) when
a(k + p) - a(k) = theta over its last T = max(3p, min_tail) terms (at least two repetitions of the period, and at
least min_tail terms). The smallest such p gives the prediction a(n + 1) = a(n + 1 - p) + theta. The prediction is a
hypothesis, never a bound.

Part A measures the predictor on the complete sequences of the result files: for every q >= --qmin it predicts
lambda(q) from lambda(1..q-1) and compares with the exact value, separately for the blocks solved by the bounds and
for those that needed the block model (the hard ones). Part B applies it to the unfinished blocks frozen by
lp_window.py (exact lambda(1..q-1) of their cross-section) and compares the prediction with [LB, UB] and, where the
retry of mip_retry.py closed the block, with the exact value.

Usage: python3 experiments/periodicity/periodicity.py --results results/DS-4 \
           --cases results/lp_window/cases_DS-4.json --retry results/mip_retry
"""
import argparse
import collections
import csv
import glob
import json
import os


def predict(a, min_tail=3):
    """(p, theta, prediction of a[n]) for the 0-based sequence a[0..n-1], or None."""
    n = len(a)
    for p in range(1, n // 3 + 1):
        T = max(3 * p, min_tail)
        if T > n:
            break
        theta = a[n - 1] - a[n - 1 - p]
        if all(a[k + p] - a[k] == theta for k in range(n - T, n - p)):
            return p, theta, a[n - p] + theta
    return None


def sequences(results_dir, max_files=None):
    """Yields (type, W, H, lams, methods) for every cross-section with all lambda(q) finite, q = 1..qbar."""
    files = sorted(glob.glob(os.path.join(results_dir, "lambda_*.csv")))
    for f in files[:max_files]:
        groups = collections.defaultdict(dict)
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                key = (int(r["l"]), int(r["w"]), int(r["h"]), r["rot"] == "True", int(r["W"]), int(r["H"]))
                groups[key][int(r["q"])] = (int(r["lam"]), r["method"])
        for key, d in groups.items():
            qs = sorted(d)
            if qs != list(range(1, len(qs) + 1)):
                continue
            lams = [d[q][0] for q in qs]
            if min(lams) < 0:                          # lambda = +infinity from some q on
                continue
            yield key[:4], key[4], key[5], lams, [d[q][1] for q in qs]


def part_a(results_dir, qmin, max_files, min_tail):
    stats = {"bounds": collections.Counter(), "model": collections.Counter()}
    periods = collections.Counter()
    nseq = 0
    for _, _, _, lams, methods in sequences(results_dir, max_files):
        nseq += 1
        for q in range(qmin, len(lams) + 1):
            kind = "model" if methods[q - 1].startswith("model") else "bounds"
            pr = predict(lams[:q - 1], min_tail)
            if pr is None:
                stats[kind]["no prediction"] += 1
                continue
            ok = pr[2] == lams[q - 1]
            stats[kind]["correct" if ok else "wrong"] += 1
            if kind == "model":
                periods[pr[0]] += 1
    print(f"Part A: {nseq} complete sequences of {results_dir}, q >= {qmin}, min_tail = {min_tail}")
    for kind, c in stats.items():
        tot = sum(c.values())
        pred = c["correct"] + c["wrong"]
        if tot:
            print(f"  {kind:6s}: {tot} values; prediction for {pred} ({100 * pred / tot:.1f}%), "
                  f"correct {c['correct']} ({100 * c['correct'] / max(pred, 1):.1f}% of the predictions)")
    print("  periods p of the predictions on model values (p: count):", dict(sorted(periods.items())[:20]))


def part_b(cases_file, retry_dir, min_tail):
    with open(cases_file) as f:
        cases = json.load(f)
    tag = os.path.basename(cases_file)[len("cases_"):-len(".json")]
    cls = collections.Counter()
    check = collections.Counter()
    print(f"Part B: {len(cases)} unfinished blocks of {cases_file}")
    for i, c in enumerate(cases):
        LB, UB, q = c["LB"], c["UB"], c["q"]
        pr = predict(c["lam_prev"], min_tail)
        truth = None
        rf = os.path.join(retry_dir, f"{tag}_{i:03d}_max_m2_c0.json") if retry_dir else None
        if rf and os.path.exists(rf):
            with open(rf) as f:
                o = json.load(f)
            if o["result"].startswith("does not fit"):
                truth = UB
            elif o["result"].startswith("fits") and o["incumbent_length"] == LB:
                truth = LB
        if pr is None:
            k = "no prediction"
        else:
            v = pr[2]
            k = ("below LB" if v < LB else "= LB" if v == LB else
                 "above UB" if UB >= 0 and v > UB else "= UB" if v == UB else "strictly between")
        cls[k] += 1
        if truth is not None:
            check[("no prediction" if pr is None else "correct" if pr[2] == truth else "wrong")] += 1
        print(f"  {i:3d} {c['type']} {c['W']}x{c['H']} q={q} LB={LB} UB={UB} prediction="
              f"{'-' if pr is None else f'{pr[2]} (p={pr[0]}, theta={pr[1]})'} truth={'-' if truth is None else truth}")
    print("  prediction relative to [LB, UB]:", dict(cls))
    print("  on the blocks closed by the retry:", dict(check))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", help="results directory of run_algorithm1.py (Part A)")
    ap.add_argument("--qmin", type=int, default=7)
    ap.add_argument("--max-files", type=int, default=None, help="only the first result files (Part A)")
    ap.add_argument("--min-tail", type=int, nargs="+", default=[3, 6, 9],
                    help="minimum numbers of terms of the periodic tail (one analysis per value)")
    ap.add_argument("--cases", help="JSON file written by lp_window.py --freeze (Part B)")
    ap.add_argument("--retry", help="results directory of mip_retry.py (Part B)")
    a = ap.parse_args()
    for mt in a.min_tail:
        if a.results:
            part_a(a.results, a.qmin, a.max_files, mt)
        if a.cases:
            part_b(a.cases, a.retry, mt)


if __name__ == "__main__":
    main()
