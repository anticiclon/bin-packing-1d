#!/usr/bin/env python3
"""Block model of an unfinished block solved again with Gurobi, changing only solver parameters.

Form "min" is the model of Algorithm 1 (build_block_model and the formulation of _solve): min ell s.t. sum xi = q, point
constraints, right_k xi_k <= ell, LB <= ell <= bar X, xi binary, ell integer. Form "max" only decides whether q items
fit in length bar X: max sum xi s.t. point constraints, xi binary, stopped as soon as an incumbent reaches q
(BestObjStop) or the bound falls below q (BestBdStop). Method and Crossover are Gurobi parameters for the root
relaxation (-1: Gurobi's default). The Gurobi log is printed. Every block returned by the solver is rebuilt and checked
by the independent validator; a block found before the time limit is reported as a valid upper bound.

Usage: python3 experiments/lp_bound/mip_retry.py --cases results/lp_window/cases_DS-4.json --index 77 --threads 8
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from bindim.block import INF, TYPE_ID, build_block_model, section      # noqa: E402
from bindim.data import SKU, PlacedItem, catalog                        # noqa: E402
from bindim.validate import validate_block                              # noqa: E402


def run_case(case, threads, time_limit, method, quiet=False, form="min", crossover=-1):
    import gurobipy as gp
    from gurobipy import GRB
    it, W, H, q, LB, UB = tuple(case["type"]), case["W"], case["H"], case["q"], case["LB"], case["UB"]
    UB = INF if UB < 0 else UB
    Lbar = max(t.L for t in catalog(case["dataset"]))
    out = {k: case[k] for k in ("dataset", "type", "W", "H", "q", "LB", "UB")}
    out.update(form=form, method=method, crossover=crossover, threads=threads, time_limit=time_limit)
    bm = build_block_model(section(*it, W, H), q, LB, UB, Lbar)
    out["status_build"] = bm.status
    if bm.status != "built":
        out["result"] = "model " + bm.status
        return out
    A, right, nv = bm.A_pts.tocsr(), bm.right.astype(float), len(bm.right)
    out.update(Xbar=bm.Xbar, nvars=nv, nrows=A.shape[0], nnz=int(A.nnz))
    env = gp.Env(params={"OutputFlag": 0}) if quiet else None
    m = gp.Model(env=env)
    m.Params.Threads = threads
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.5
    m.Params.DualReductions = 0
    m.Params.Method = method
    m.Params.Crossover = crossover
    if time_limit:
        m.Params.TimeLimit = time_limit
    xi = m.addMVar(nv, vtype=GRB.BINARY)
    if A.shape[0]:
        m.addConstr(A @ xi <= 1)
    if form == "max":                         # every placement ends at or before bar X
        m.setObjective(xi.sum(), GRB.MAXIMIZE)
        m.Params.BestObjStop = q
        m.Params.BestBdStop = q - 0.5
    else:
        ell = m.addVar(lb=LB, ub=bm.Xbar, vtype=GRB.INTEGER)
        m.addConstr(xi.sum() == q)
        m.addConstr(sp.diags(right) @ xi - ell <= 0)
        m.setObjective(ell, GRB.MINIMIZE)
    t0 = time.time()
    m.optimize()
    out.update(gurobi_status=int(m.Status), seconds=round(time.time() - t0, 1), nodes=int(m.NodeCount))
    t = SKU(TYPE_ID, *it[:3], d=q, n=q, rot=it[3])
    if form == "max":
        out["bound"] = float(m.ObjBound) if m.Status != GRB.INFEASIBLE else None
        best = int(round(m.ObjVal)) if m.SolCount > 0 else 0
        if best >= q:
            chosen = np.nonzero(xi.X > 0.5)[0][:q]
            items = [PlacedItem(TYPE_ID, int(bm.var[j, 1]), int(bm.var[j, 2]), int(bm.var[j, 3]), *map(int, bm.d[j]))
                     for j in chosen]
            occ = validate_block(t, items, q, int(bm.Xbar), W, H)    # raises if the block is not a valid packing
            out.update(incumbent_length=int(occ), result="fits in bar X: lambda <= incumbent_length")
        elif m.ObjBound < q - 0.5 + 1e-9:
            out["result"] = "does not fit in bar X: lambda = UB"
        else:
            out["result"] = f"no conclusion (status {m.Status}, best {best})"
    elif m.Status == GRB.INFEASIBLE:
        out["result"] = "infeasible: lambda = UB"
    elif m.SolCount > 0:
        chosen = np.nonzero(xi.X > 0.5)[0]
        items = [PlacedItem(TYPE_ID, int(bm.var[j, 1]), int(bm.var[j, 2]), int(bm.var[j, 3]), *map(int, bm.d[j]))
                 for j in chosen]
        occ = validate_block(t, items, q, int(bm.Xbar), W, H)        # raises if the block is not a valid packing
        out.update(incumbent_length=int(occ), ell=int(round(ell.X)))
        if m.Status == GRB.OPTIMAL and occ == int(round(ell.X)):
            out["result"] = "optimal: lambda = incumbent_length"
        elif m.Status == GRB.OPTIMAL:
            out["result"] = "optimal value above the occupied length (resolve needed)"
        else:
            out["result"] = "time limit with a valid block shorter than UB"
            out["bound"] = float(m.ObjBound)
    else:
        out["result"] = f"no conclusion (status {m.Status})"
        if m.Status == GRB.TIME_LIMIT:
            out["bound"] = float(m.ObjBound)
    out["max_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True, help="JSON file written by lp_window.py --freeze")
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=3600)
    ap.add_argument("--method", type=int, default=2, help="Gurobi Method for the root relaxation (2: barrier)")
    ap.add_argument("--form", choices=("min", "max"), default="min")
    ap.add_argument("--crossover", type=int, default=-1, help="Gurobi Crossover for the root relaxation")
    ap.add_argument("--out", default="results/mip_retry")
    a = ap.parse_args()
    with open(a.cases) as f:
        case = json.load(f)[a.index]
    out = run_case(case, a.threads, a.time_limit, a.method, form=a.form, crossover=a.crossover)
    os.makedirs(a.out, exist_ok=True)
    tag = f"{case['dataset']}_{a.index:03d}_{a.form}_m{a.method}_c{a.crossover}"
    with open(os.path.join(a.out, tag + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
