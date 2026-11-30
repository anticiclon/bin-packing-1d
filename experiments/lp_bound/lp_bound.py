#!/usr/bin/env python3
"""Test of the linear relaxation bound on large block models.

For a case (item type, cross-section, q, LB, UB) the placements K and the point constraints are built for
bar X = max Lambda, and the linear relaxation of  max sum xi  s.t.  A xi <= 1, 0 <= xi <= 1  is solved with
the barrier method. Any packing of q items in a block of length at most bar X has a counterpart in K
(Lemmas 4.2-4.4), so if the relaxation value is below q, no length in Lambda is feasible and lambda = UB.
The value used is a dual bound built from the barrier duals, valid whatever the solver tolerances.

Usage: python3 experiments/lp_bound/lp_bound.py --cases experiments/lp_bound/cases.csv --index 0 --threads 8
"""
import argparse
import csv
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from bindim.block import INF, build_block_model, section      # noqa: E402
from bindim.data import catalog                                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="results/lp_bound")
    a = ap.parse_args()
    with open(a.cases, newline="") as f:
        c = list(csv.DictReader(f))[a.index]
    it = (int(c["l"]), int(c["w"]), int(c["h"]), c["rot"] == "True")
    W, H, q, LB = int(c["W"]), int(c["H"]), int(c["q"]), int(c["LB"])
    UB = INF if int(c["UB"]) < 0 else int(c["UB"])
    Lbar = max(t.L for t in catalog(c["dataset"]))
    out = dict(index=a.index, **c)
    t0 = time.time()
    bm = build_block_model(section(*it, W, H), q, LB, UB, Lbar)
    out.update(status_build=bm.status, build_s=round(time.time() - t0, 1))
    if bm.status == "built":
        import gurobipy as gp
        from gurobipy import GRB
        A = bm.A_pts.tocsr()
        nv = A.shape[1]
        out.update(Xbar=bm.Xbar, nvars=nv, nrows=A.shape[0], nnz=int(A.nnz))
        m = gp.Model()
        m.Params.Threads = a.threads
        m.Params.Method = 2
        m.Params.Crossover = 0
        xi = m.addMVar(nv, lb=0.0, ub=1.0)
        con = m.addConstr(A @ xi <= 1)
        m.setObjective(xi.sum(), GRB.MAXIMIZE)
        t1 = time.time()
        m.optimize()
        out.update(lp_status=int(m.Status), lp_s=round(time.time() - t1, 1))
        if m.Status == GRB.OPTIMAL:
            raw = np.asarray(con.Pi, dtype=float)
            dual_bound = INF
            for sign in (1.0, -1.0):                       # independent of the sign convention of the duals
                pi = np.maximum(sign * raw, 0.0)
                mu = np.maximum(1.0 - A.T @ pi, 0.0)       # dual feasible: A^T pi + mu >= 1, pi, mu >= 0
                dual_bound = min(dual_bound, float(pi.sum() + mu.sum()))
            out.update(lp_primal=float(m.ObjVal), lp_dual_bound=dual_bound, closed=bool(dual_bound + 1e-6 < q))
    out["max_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"case_{a.index:03d}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
