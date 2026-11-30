#!/usr/bin/env python3
"""Second test of the linear relaxation bound, combined with the guillotine upper bound.

For a case (item type, cross-section, q, LB, UB) the upper bound is first lowered with the guillotine
construction, whose block is rebuilt and validated. Then the linear relaxation of the block model is solved at
bar X = max Lambda: a value below q proves lambda = UB. Otherwise a binary search over Lambda looks for the largest
length X at which the relaxation value is below q. Such a value proves that q items do not fit in length X, so
lambda is at least the next element of Lambda (or UB). Each certificate is valid on its own; the binary search
assumes that the relaxation value grows with X only to choose which lengths to try.

If results/lp_bound/case_XXX.json (first test) holds a relaxation at the same bar X, it is reused. The result file
is rewritten after each relaxation, so the bounds proved so far survive a walltime kill.

Usage: python3 experiments/lp_bound/lp_search.py --cases experiments/lp_bound/cases.csv --index 0 --threads 8
"""
import argparse
import csv
import gc
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from bindim.block import (INF, Inconsistency, TYPE_ID, build_block_model, guillotine,   # noqa: E402
                          guillotine_packing, guillotine_ub, section, sums)
from bindim.data import SKU, catalog                                                      # noqa: E402
from bindim.validate import validate_block                                                # noqa: E402


def relaxation(sec, q, LB, X, Lbar, threads):
    """Linear relaxation of the block model with bar X = X; returns a dict with the dual bound."""
    bm = build_block_model(sec, q, LB, X + 1, Lbar)
    if bm.status != "built":                 # no placement fits: the count is 0 < q
        return dict(X=X, status_build=bm.status, lp_dual_bound=0.0)
    if bm.Xbar != X:
        raise Inconsistency(f"bar X = {bm.Xbar} instead of {X}")
    import gurobipy as gp
    from gurobipy import GRB
    A = bm.A_pts.tocsr()
    del bm
    nv = A.shape[1]
    r = dict(X=X, status_build="built", nvars=nv, nrows=A.shape[0], nnz=int(A.nnz))
    m = gp.Model()
    m.Params.Threads = threads
    m.Params.Method = 2
    m.Params.Crossover = 0
    xi = m.addMVar(nv, lb=0.0, ub=1.0)
    con = m.addConstr(A @ xi <= 1)
    m.setObjective(xi.sum(), GRB.MAXIMIZE)
    t1 = time.time()
    m.optimize()
    r.update(lp_status=int(m.Status), lp_s=round(time.time() - t1, 1))
    if m.Status == GRB.OPTIMAL:
        raw = np.asarray(con.Pi, dtype=float)
        dual_bound = INF
        for sign in (1.0, -1.0):                       # independent of the sign convention of the duals
            pi = np.maximum(sign * raw, 0.0)
            mu = np.maximum(1.0 - A.T @ pi, 0.0)       # dual feasible: A^T pi + mu >= 1, pi, mu >= 0
            dual_bound = min(dual_bound, float(pi.sum() + mu.sum()))
        r.update(lp_primal=float(m.ObjVal), lp_dual_bound=dual_bound)
    m.dispose()
    del A, xi, con
    gc.collect()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--prev", default="results/lp_bound")
    ap.add_argument("--out", default="results/lp_search")
    a = ap.parse_args()
    with open(a.cases, newline="") as f:
        c = list(csv.DictReader(f))[a.index]
    out = dict(index=a.index, **c)
    path = os.path.join(a.out, f"case_{a.index:03d}.json")
    os.makedirs(a.out, exist_ok=True)

    def save():
        out["max_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
        with open(path, "w") as f:
            json.dump(out, f, indent=1)

    if c["expect"] == "open":                # cases kept open on purpose in the first test
        out["result"] = "skipped"
        save()
        return
    it = (int(c["l"]), int(c["w"]), int(c["h"]), c["rot"] == "True")
    W, H, q, LB = int(c["W"]), int(c["H"]), int(c["q"]), int(c["LB"])
    UB = INF if int(c["UB"]) < 0 else int(c["UB"])
    Lbar = max(t.L for t in catalog(c["dataset"]))
    sec = section(*it, W, H)

    G = guillotine(sec, Lbar if UB == INF else min(UB, Lbar))
    ubg = INF if G is None else guillotine_ub(G, q)
    if ubg < UB:
        items = guillotine_packing(sec, G, q)
        occ = validate_block(SKU(TYPE_ID, *it[:3], d=q, n=q, rot=it[3]), items, q, int(ubg), W, H)
        UB = occ
    out.update(guillotine_too_large=G is None, UB_guillotine=-1 if ubg == INF else int(ubg),
               UB_new=-1 if UB == INF else int(UB), LB_new=LB, lps=[])
    hi = Lbar if UB == INF else min(int(UB) - 1, Lbar)
    S = sums(sec.DX, hi, q)
    Lam = [int(x) for x in S[S >= LB]]
    out["Lambda"] = Lam
    if not Lam:
        out["result"] = "closed by bounds"
        save()
        return

    prev = None
    pp = os.path.join(a.prev, f"case_{a.index:03d}.json")
    if os.path.exists(pp):
        with open(pp) as f:
            prev = json.load(f)

    def lp_at(k):
        X = Lam[k]
        if prev is not None and prev.get("Xbar") == X and "lp_dual_bound" in prev:
            r = {key: prev[key] for key in ("nvars", "nrows", "nnz", "lp_status", "lp_s", "lp_primal",
                                            "lp_dual_bound")}
            r.update(X=X, status_build="built", reused=True)
        else:
            r = relaxation(sec, q, LB, X, Lbar, a.threads)
        out["lps"].append(r)
        save()
        if "lp_dual_bound" not in r:
            raise RuntimeError(f"relaxation at X={X} not solved: status {r.get('lp_status')}")
        return r["lp_dual_bound"] + 1e-6 < q

    # Lam[lo] (lo >= 0) has a certificate (lambda > Lam[lo]); Lam[hi] has none (hi = len(Lam): none tried yet)
    lo, hi = -1, len(Lam)
    if lp_at(len(Lam) - 1):
        lo = len(Lam) - 1
    else:
        hi = len(Lam) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if lp_at(mid):
                lo = mid
            else:
                hi = mid
    if lo == len(Lam) - 1:
        out.update(LB_new=out["UB_new"], result="closed")
    else:
        out.update(LB_new=Lam[lo + 1], result="open")
    save()
    print(json.dumps({k: out[k] for k in ("index", "q", "LB", "UB", "LB_new", "UB_new", "result")}))


if __name__ == "__main__":
    main()
