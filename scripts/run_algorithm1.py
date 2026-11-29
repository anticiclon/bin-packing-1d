#!/usr/bin/env python3
"""Runs Algorithm 1 on the item types of a dataset (one chunk of them) and writes the block lengths.

Every value is exact: a value is written only if the solver proves optimality or infeasibility, and every
optimal block is checked by the independent validator. Item types that cannot be solved within the limits
(time per model, size of the model, memory) are recorded as pending and written to no result file. Rows of an item
type are written only when the item type is complete, so an interrupted run can simply be relaunched.

Usage: python scripts/run_algorithm1.py --data data --dataset DS-4 --chunk 0 --nchunks 200 --out results
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bindim.block import INF, SolverIncomplete, algorithm1          # noqa: E402
from bindim.data import load_instance              # noqa: E402

try:
    from gurobipy import GurobiError
except ImportError:                                  # HiGHS only
    class GurobiError(Exception):
        pass

FIELDS = ["dataset", "l", "w", "h", "rot", "W", "H", "q", "lam", "method", "seconds", "nvars"]


def item_types(inst):
    qbar = {}
    for s in inst.skus:
        qbar[s.item_type] = max(qbar.get(s.item_type, 0), s.nbar)
    return sorted(qbar.items())


def main():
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
                    help="seconds per block model; item types with an unfinished model are recorded as pending (0: no limit)")
    ap.add_argument("--max-nnz", type=float, default=5e7,
                    help="item types needing a block model with more nonzeros are recorded as pending (0: no limit)")
    ap.add_argument("--limit", type=int, default=None, help="process only the first LIMIT item types of the chunk")
    a = ap.parse_args()

    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset)
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    Lbar = max(t.L for t in inst.bin_types)
    todo = [x for i, x in enumerate(item_types(inst)) if i % a.nchunks == a.chunk][:a.limit]
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.dataset}_{a.chunk:04d}of{a.nchunks:04d}"
    path = os.path.join(a.out, f"lambda_{tag}.csv")

    # resume: keep only complete item types (all cross-sections and all q)
    expected = {it: len(secs) * qb for it, qb in todo}
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    count = {}
    for r in rows:
        it = (int(r["l"]), int(r["w"]), int(r["h"]), r["rot"] == "True")
        count[it] = count.get(it, 0) + 1
    done = {it for it, c in count.items() if expected.get(it) == c}
    rows = [r for r in rows if (int(r["l"]), int(r["w"]), int(r["h"]), r["rot"] == "True") in done]
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(rows)

    blocks_f = open(os.path.join(a.out, f"blocks_{tag}.jsonl"), "a") if a.save_blocks else None
    print(f"{tag}: {len(todo)} item types, {len(done)} already done", flush=True)
    for it, qb in todo:
        if it in done:
            continue
        t0 = time.time()
        try:
            res = algorithm1(it, qb, secs, Lbar, solver=a.solver, threads=a.threads,
                             time_limit=a.time_limit if a.time_limit > 0 else None,
                             max_nnz=int(a.max_nnz) if a.max_nnz > 0 else None)
        except (SolverIncomplete, MemoryError, GurobiError) as e:     # an Inconsistency is not caught: it stops the run
            # No row is written for this item type, so combine.py reports it as missing; it is retried on relaunch.
            with open(os.path.join(a.out, f"pending_{tag}.csv"), "a") as f:
                f.write(f"{it[0]},{it[1]},{it[2]},{it[3]},{qb},{type(e).__name__}: {str(e).replace(',', ';')}\n")
            print(f"{tag}: {it} qbar={qb} PENDING ({type(e).__name__}: {e})", flush=True)
            continue
        out = []
        for (W, H), lst in res.items():
            for q in range(1, qb + 1):
                r = lst[q]
                out.append(dict(dataset=a.dataset, l=it[0], w=it[1], h=it[2], rot=it[3], W=W, H=H, q=q,
                                lam=-1 if r.lam == INF else int(r.lam), method=r.method,
                                seconds=round(r.seconds, 3), nvars=r.nvars))
                if blocks_f is not None and r.lam != INF:
                    blocks_f.write(json.dumps(dict(type=it, W=W, H=H, q=q, lam=int(r.lam),
                                                   items=[[u.x, u.y, u.z, u.dx, u.dy, u.dz] for u in r.items])) + "\n")
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, FIELDS).writerows(out)
        if blocks_f is not None:
            blocks_f.flush()
        print(f"{tag}: {it} qbar={qb} done in {time.time() - t0:.1f} s", flush=True)
    print(f"{tag}: finished", flush=True)


if __name__ == "__main__":
    main()
