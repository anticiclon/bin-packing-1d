#!/usr/bin/env python3
"""Runs Algorithm 1 on the item types of a dataset (one chunk of them) and writes the block lengths.

--mode exact (default): every value is exact. A value is written only if the solver proves optimality or
infeasibility, and every optimal block is checked by the independent validator. Rows of an item type are written only
when the item type is complete, so an interrupted run can simply be relaunched. Item types that cannot be solved within
the limits (time per model, size of the model, memory) are written to no result file; instead, the block that could
not be computed is recorded in unfinished_<tag>.csv, the block lengths computed before it in partial_<tag>.csv, and
the optimal blocks of its cross-section for smaller q in partial_blocks_<tag>.jsonl. A relaunch retries these item
types and replaces their rows in the three files, or removes them when the item type is completed.

--mode tolerant: a block whose model cannot be solved gets an interval and the item type goes on (after
--max-failures such blocks in a cross-section, its remaining blocks are computed without models; after
--type-time-limit seconds of an item type, its blocks not yet begun skip the models). --mode bounds: no
model is solved. In both modes the exact values go to lambda_<tag>.csv and the intervals to intervals_<tag>.csv
(columns lo, hi; -1 stands for INF), and the values recorded by earlier runs in unfinished_<tag>.csv, partial_<tag>.csv
and partial_blocks_<tag>.jsonl are used instead of computing those blocks again.

Usage: python scripts/run_algorithm1.py --data data --dataset DS-4 --chunk 0 --nchunks 200 --out results [--mode M]
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bindim.block import INF, TYPE_ID, BlockResult, SolverIncomplete, algorithm1     # noqa: E402
from bindim.data import PlacedItem, load_instance                                    # noqa: E402

try:
    from gurobipy import GurobiError
except ImportError:                                  # HiGHS only
    class GurobiError(Exception):
        pass

FIELDS = ["dataset", "l", "w", "h", "rot", "W", "H", "q", "lam", "method", "seconds", "nvars"]
UNFINISHED_FIELDS = ["dataset", "l", "w", "h", "rot", "qbar", "W", "H", "q", "LB", "UB", "error"]
INTERVAL_FIELDS = ["dataset", "l", "w", "h", "rot", "W", "H", "q", "lo", "hi", "method", "seconds", "nvars"]


def _type_of(r):
    return int(r["l"]), int(r["w"]), int(r["h"]), r["rot"] in (True, "True")


def _replace_csv(path, fields, it, rows):
    """Rewrites the CSV file at `path` without the rows of item type `it`, followed by `rows`."""
    old = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            old = [r for r in csv.DictReader(f) if _type_of(r) != it]
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fields)
        wr.writeheader()
        wr.writerows(old + rows)


def _bound(x):
    return "" if x is None else (-1 if x == INF else int(x))


def remove_unfinished(out_dir, tag, it):
    """Removes the rows of item type `it` from the three files of unfinished item types (when it is completed)."""
    for name, fields in ((f"unfinished_{tag}.csv", UNFINISHED_FIELDS), (f"partial_{tag}.csv", FIELDS)):
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            _replace_csv(path, fields, it, [])
    path = os.path.join(out_dir, f"partial_blocks_{tag}.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            keep = [line for line in f if tuple(json.loads(line)["type"]) != it]
        with open(path, "w") as f:
            f.writelines(keep)


def record_unfinished(out_dir, tag, dataset, it, qb, e):
    """Writes the block that could not be computed and what was computed before it (see the module docstring)."""
    case = getattr(e, "case", None) or {}
    partial = getattr(e, "partial", {})
    err = f"{type(e).__name__}: {e}"
    _replace_csv(os.path.join(out_dir, f"unfinished_{tag}.csv"), UNFINISHED_FIELDS, it,
                 [dict(dataset=dataset, l=it[0], w=it[1], h=it[2], rot=it[3], qbar=qb, W=_bound(case.get("W")),
                       H=_bound(case.get("H")), q=_bound(case.get("q")), LB=_bound(case.get("LB")),
                       UB=_bound(case.get("UB")), error=err)])
    rows = [dict(dataset=dataset, l=it[0], w=it[1], h=it[2], rot=it[3], W=W, H=H, q=q,
                 lam=-1 if r.lam == INF else int(r.lam), method=r.method, seconds=round(r.seconds, 3), nvars=r.nvars)
            for (W, H), lst in sorted(partial.items()) for q, r in enumerate(lst, start=1) if r.lo is None]
    _replace_csv(os.path.join(out_dir, f"partial_{tag}.csv"), FIELDS, it, rows)
    path = os.path.join(out_dir, f"partial_blocks_{tag}.jsonl")
    old = []
    if os.path.exists(path):
        with open(path) as f:
            old = [line for line in f if tuple(json.loads(line)["type"]) != it]
    sec = (case.get("W"), case.get("H"))
    with open(path, "w") as f:
        f.writelines(old)
        for q, r in enumerate(partial.get(sec, []), start=1):
            if r.lam != INF and r.lo is None and r.items is not None:
                f.write(json.dumps(dict(type=it, W=sec[0], H=sec[1], q=q, lam=int(r.lam),
                                        items=[[u.x, u.y, u.z, u.dx, u.dy, u.dz] for u in r.items])) + "\n")


def load_seeds(out_dir, tag):
    """Values recorded by earlier runs: {item type: {(W, H): {q: BlockResult}}}. The exact values of
    partial_<tag>.csv (with their blocks from partial_blocks_<tag>.jsonl when available) and, for the block that could
    not be computed, the interval [LB, UB] of unfinished_<tag>.csv (UB is the length of a packing found then)."""
    seeds = {}
    path = os.path.join(out_dir, f"partial_{tag}.csv")
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                lam = int(r["lam"])
                seeds.setdefault(_type_of(r), {}).setdefault((int(r["W"]), int(r["H"])), {})[int(r["q"])] = \
                    BlockResult(INF if lam == -1 else lam, None, r["method"])
    path = os.path.join(out_dir, f"partial_blocks_{tag}.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                b = json.loads(line)
                it = tuple(b["type"])
                r = seeds.get(it, {}).get((b["W"], b["H"]), {}).get(b["q"])
                if r is not None and r.lam == b["lam"]:
                    r.items = [PlacedItem(TYPE_ID, *u) for u in b["items"]]
    path = os.path.join(out_dir, f"unfinished_{tag}.csv")
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if "" in (r["W"], r["H"], r["q"], r["LB"], r["UB"]):
                    continue                                       # failure outside a block
                UB = int(r["UB"])
                seeds.setdefault(_type_of(r), {}).setdefault((int(r["W"]), int(r["H"])), {})[int(r["q"])] = \
                    BlockResult(INF if UB == -1 else UB, None, "unfinished", lo=int(r["LB"]))
    return seeds


def item_types(inst):
    qbar = {}
    for s in inst.skus:
        qbar[s.item_type] = max(qbar.get(s.item_type, 0), s.nbar)
    return sorted(qbar.items())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--solver", default="gurobi", choices=["gurobi", "highs"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--save-blocks", action="store_true")
    ap.add_argument("--time-limit", type=float, default=14400,
                    help="seconds per block model; item types with an unfinished model are recorded as unfinished (0: no limit)")
    ap.add_argument("--max-nnz", type=float, default=5e7,
                    help="item types needing a block model with more nonzeros are recorded as unfinished (0: no limit)")
    ap.add_argument("--limit", type=int, default=None, help="process only the first LIMIT item types of the chunk")
    ap.add_argument("--mode", default="exact", choices=["exact", "tolerant", "bounds"])
    ap.add_argument("--type-time-limit", type=float, default=0,
                    help="tolerant mode: seconds after the start of an item type from which its blocks not yet begun are "
                         "computed without models; the block in progress is finished (0: no limit)")
    ap.add_argument("--max-failures", type=int, default=1,
                    help="tolerant mode: failed blocks per cross-section before its remaining blocks skip the models")
    a = ap.parse_args(argv)

    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset)
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    Lbar = max(t.L for t in inst.bin_types)
    todo = [x for i, x in enumerate(item_types(inst)) if i % a.nchunks == a.chunk][:a.limit]
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.dataset}_{a.chunk:04d}of{a.nchunks:04d}"
    path = os.path.join(a.out, f"lambda_{tag}.csv")

    ipath = os.path.join(a.out, f"intervals_{tag}.csv")

    # resume: keep only complete item types (all cross-sections and all q, between exact values and intervals)
    expected = {it: len(secs) * qb for it, qb in todo}
    rows, irows = [], []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    if os.path.exists(ipath):
        with open(ipath, newline="") as f:
            irows = list(csv.DictReader(f))
    count = {}
    for r in rows + irows:
        count[_type_of(r)] = count.get(_type_of(r), 0) + 1
    done = {it for it, c in count.items() if expected.get(it) == c}
    for p, fields, lst in ((path, FIELDS, rows), (ipath, INTERVAL_FIELDS, irows)):
        if p == ipath and not os.path.exists(ipath) and a.mode == "exact":
            continue
        with open(p, "w", newline="") as f:
            wr = csv.DictWriter(f, fields)
            wr.writeheader()
            wr.writerows(r for r in lst if _type_of(r) in done)
    seeds = load_seeds(a.out, tag) if a.mode != "exact" else {}

    blocks_f = open(os.path.join(a.out, f"blocks_{tag}.jsonl"), "a") if a.save_blocks else None
    print(f"{tag}: {len(todo)} item types, {len(done)} already done", flush=True)
    for it, qb in todo:
        if it in done:
            continue
        t0 = time.time()
        try:
            res = algorithm1(it, qb, secs, Lbar, solver=a.solver, threads=a.threads,
                             time_limit=a.time_limit if a.time_limit > 0 else None,
                             max_nnz=int(a.max_nnz) if a.max_nnz > 0 else None,
                             mode=a.mode, max_failures=a.max_failures, seeds=seeds.get(it),
                             type_time_limit=a.type_time_limit if a.type_time_limit > 0 else None)
        except (SolverIncomplete, MemoryError, GurobiError) as e:     # an Inconsistency is not caught: it stops the run
            # No row is written to the result file for this item type, so combine.py reports it as missing; it is
            # retried on relaunch.
            record_unfinished(a.out, tag, a.dataset, it, qb, e)
            print(f"{tag}: {it} qbar={qb} UNFINISHED at {getattr(e, 'case', None)} ({type(e).__name__}: {e})",
                  flush=True)
            continue
        out, iout = [], []
        for (W, H), lst in res.items():
            for q in range(1, qb + 1):
                r = lst[q]
                base = dict(dataset=a.dataset, l=it[0], w=it[1], h=it[2], rot=it[3], W=W, H=H, q=q)
                if r.lo is None:
                    out.append(dict(base, lam=-1 if r.lam == INF else int(r.lam), method=r.method,
                                    seconds=round(r.seconds, 3), nvars=r.nvars))
                else:
                    iout.append(dict(base, lo=int(r.lo), hi=-1 if r.lam == INF else int(r.lam), method=r.method,
                                     seconds=round(r.seconds, 3), nvars=r.nvars))
                if blocks_f is not None and r.lam != INF and r.lo is None and r.items is not None:
                    blocks_f.write(json.dumps(dict(type=it, W=W, H=H, q=q, lam=int(r.lam),
                                                   items=[[u.x, u.y, u.z, u.dx, u.dy, u.dz] for u in r.items])) + "\n")
        if a.mode != "exact" and iout and not os.path.exists(ipath):
            with open(ipath, "w", newline="") as f:
                csv.DictWriter(f, INTERVAL_FIELDS).writeheader()
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, FIELDS).writerows(out)
        if iout:
            with open(ipath, "a", newline="") as f:
                csv.DictWriter(f, INTERVAL_FIELDS).writerows(iout)
        if blocks_f is not None:
            blocks_f.flush()
        remove_unfinished(a.out, tag, it)
        print(f"{tag}: {it} qbar={qb} done in {time.time() - t0:.1f} s"
              + (f", {len(iout)} intervals" if iout else ""), flush=True)
    print(f"{tag}: finished", flush=True)


if __name__ == "__main__":
    main()
