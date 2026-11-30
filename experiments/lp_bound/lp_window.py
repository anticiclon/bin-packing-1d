#!/usr/bin/env python3
"""Linear relaxation of the block model strengthened with window cuts, on the blocks that Algorithm 1 left unfinished.

For an unfinished block (item type, cross-section W x H, q, LB, UB), the block lengths lambda(k), k < q, of the same
cross-section are exact (partial results of run_algorithm1.py). They give N(X) = max{k : lambda(k) <= X}, the largest
number of items in a block of length X, exactly for every X < LB, because lambda(q) >= LB. Any packing of q items in
length bar X = max Lambda places at most N(b - a) items entirely inside each window [a, b) of the X-axis, so

    sum of xi_k over the placements k with a <= p^X_k and p^X_k + delta^X_k <= b   <=   N(b - a),   b - a < LB,

is valid. The relaxation  max sum xi  s.t. point constraints, window cuts, 0 <= xi <= 1  is solved with the barrier
method; the most violated window cuts are added and the relaxation is solved again, for a few rounds. A dual bound
below q, built from the duals of all the constraints, proves lambda = UB (the case is closed).

The result file is rewritten after each round; the final relaxation solution is saved for later analysis.

The set of unfinished blocks grows while run_algorithm1.py is running, so it is first frozen in a file:
    python3 experiments/lp_bound/lp_window.py --results results/DS-2 --freeze results/lp_window/cases_DS-2.json
    python3 experiments/lp_bound/lp_window.py --cases results/lp_window/cases_DS-2.json --index 0 --threads 8
"""
import argparse
import csv
import glob
import json
import os
import resource
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from bindim.block import INF, build_block_model, section      # noqa: E402
from bindim.data import catalog                                 # noqa: E402


def _type_of(r):
    return int(r["l"]), int(r["w"]), int(r["h"]), r["rot"] == "True"


def unfinished_cases(results_dir):
    """Unfinished blocks of a results directory, in a fixed order, with the exact lambda(k), k < q, of their section."""
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, "unfinished_*.csv"))):
        with open(f, newline="") as fh:
            rows += [r for r in csv.DictReader(fh) if r["q"] != ""]
    rows.sort(key=lambda r: (_type_of(r), int(r["W"]), int(r["H"]), int(r["q"])))
    lam = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "partial_*.csv"))):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                lam[(_type_of(r), int(r["W"]), int(r["H"]), int(r["q"]))] = int(r["lam"])
    cases = []
    for r in rows:
        it, W, H, q = _type_of(r), int(r["W"]), int(r["H"]), int(r["q"])
        prev = [lam.get((it, W, H, k)) for k in range(1, q)]
        if any(x is None for x in prev):
            raise ValueError(f"partial results missing for {it}, {W}x{H}, q < {q}")
        cases.append(dict(dataset=r["dataset"], type=it, W=W, H=H, q=q, LB=int(r["LB"]),
                          UB=INF if int(r["UB"]) < 0 else int(r["UB"]), lam_prev=prev))
    return cases


def window_capacity(lam_prev, LB):
    """N(X) for X < LB as a function: max{k : lambda(k) <= X}, from the exact lambda(1..q-1) (all finite)."""
    lam = np.array(lam_prev, dtype=np.int64)
    if np.any(lam < 0) or np.any(np.diff(lam) < 0):
        raise ValueError("lambda(1..q-1) must be finite and nondecreasing")

    def N(X):
        if X >= LB:
            raise ValueError("N(X) is only known exactly for X < LB")
        return int(np.searchsorted(lam, X, side="right"))
    return N


def separate(x, start, end, LB, N, max_cuts, tol=1e-6):
    """Most violated window cuts for the relaxation solution x: list of (a, b, rhs, violation)."""
    S, si = np.unique(start, return_inverse=True)
    E, ei = np.unique(end, return_inverse=True)
    M = np.zeros((len(S), len(E)))
    np.add.at(M, (si, ei), x)
    # lhs[i, j] = sum of x over placements with start >= S[i] and end <= E[j]
    lhs = np.cumsum(np.cumsum(M[::-1, :], axis=0)[::-1, :], axis=1)
    cnt = np.zeros((len(S), len(E)), dtype=np.int64)
    np.add.at(cnt, (si, ei), 1)
    support = np.cumsum(np.cumsum(cnt[::-1, :], axis=0)[::-1, :], axis=1)
    cuts = []
    for i, a in enumerate(S):
        for j, b in enumerate(E):
            if b <= a or b - a >= LB or support[i, j] == 0:
                continue
            rhs = N(int(b - a))
            if lhs[i, j] > rhs + tol:
                cuts.append((int(a), int(b), rhs, float(lhs[i, j] - rhs)))
    cuts.sort(key=lambda c: -c[3])
    return cuts[:max_cuts]


def cut_matrix(cuts, start, end):
    rows, cols = [], []
    for r, (a, b, _, _) in enumerate(cuts):
        k = np.nonzero((start >= a) & (end <= b))[0]
        rows.append(np.full(len(k), r))
        cols.append(k)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(cuts), len(start)))


def dual_bound(A, C, rhs_c, pi_raw, sigma_raw):
    """Valid upper bound on max sum xi from any duals: pi, sigma >= 0 and mu = max(0, 1 - A^T pi - C^T sigma)."""
    best = INF
    for sign in (1.0, -1.0):                           # independent of the sign convention of the duals
        pi = np.maximum(sign * pi_raw, 0.0)
        sigma = np.maximum(sign * sigma_raw, 0.0) if C is not None else np.zeros(0)
        red = A.T @ pi + (C.T @ sigma if C is not None else 0.0)
        mu = np.maximum(1.0 - red, 0.0)
        best = min(best, float(pi.sum() + (sigma @ rhs_c if C is not None else 0.0) + mu.sum()))
    return best


def run_case(case, threads, rounds, max_cuts, out_path=None, sol_path=None, log=print, quiet=False):
    it, W, H, q, LB, UB = case["type"], case["W"], case["H"], case["q"], case["LB"], case["UB"]
    Lbar = max(t.L for t in catalog(case["dataset"]))
    out = dict(case, type=list(it), UB=-1 if UB == INF else UB, rounds=[])
    out.pop("lam_prev")

    def save():
        out["max_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
        if out_path is not None:
            with open(out_path, "w") as f:
                json.dump(out, f, indent=1)

    t0 = time.time()
    bm = build_block_model(section(*it, W, H), q, LB, UB, Lbar)
    out.update(status_build=bm.status, build_s=round(time.time() - t0, 1))
    if bm.status != "built":
        out["result"] = "model " + bm.status
        save()
        return out
    import gurobipy as gp
    from gurobipy import GRB
    N = window_capacity(case["lam_prev"], LB)
    A = bm.A_pts.tocsr()
    start = bm.var[:, 1].astype(np.int64)
    end = start + bm.d[:, 0].astype(np.int64)
    out.update(Xbar=bm.Xbar, nvars=A.shape[1], nrows=A.shape[0], nnz=int(A.nnz))
    del bm
    env = gp.Env(params={"OutputFlag": 0}) if quiet else None
    m = gp.Model(env=env)
    m.Params.Threads = threads
    m.Params.Method = 2
    m.Params.Crossover = 0
    xi = m.addMVar(A.shape[1], lb=0.0, ub=1.0)
    con = m.addConstr(A @ xi <= 1)
    m.setObjective(xi.sum(), GRB.MAXIMIZE)
    cut_cons, cut_list = [], []
    x = None
    out["result"] = "open"
    for rnd in range(rounds + 1):
        t1 = time.time()
        m.optimize()
        r = dict(round=rnd, cuts=len(cut_list), lp_status=int(m.Status), lp_s=round(time.time() - t1, 1))
        if m.Status != GRB.OPTIMAL:
            out["rounds"].append(r)
            out["result"] = f"relaxation not solved (status {m.Status})"
            save()
            break
        x = np.asarray(xi.X, dtype=float)
        C = cut_matrix(cut_list, start, end) if cut_list else None
        rhs_c = np.array([c[2] for c in cut_list], dtype=float)
        sigma = np.concatenate([np.asarray(cc.Pi, dtype=float) for cc in cut_cons]) if cut_cons else np.zeros(0)
        db = dual_bound(A, C, rhs_c, np.asarray(con.Pi, dtype=float), sigma)
        r.update(lp_primal=float(m.ObjVal), lp_dual_bound=db)
        out["rounds"].append(r)
        log(json.dumps(r))
        if db + 1e-6 < q:
            out["result"] = "closed"
            save()
            break
        if rnd == rounds:
            save()
            break
        new = separate(x, start, end, LB, N, max_cuts)
        r["violated_added"] = len(new)
        r["max_violation"] = new[0][3] if new else 0.0
        if not new:
            out["result"] = "open (no violated window cut)"
            save()
            break
        Cn = cut_matrix(new, start, end)
        cut_cons.append(m.addConstr(Cn @ xi <= np.array([c[2] for c in new], dtype=float)))
        cut_list += new
        save()
    if sol_path is not None and x is not None:
        np.savez_compressed(sol_path, x=x, start=start, end=end, cuts=np.array([c[:3] for c in cut_list]).reshape(-1, 3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", help="results directory of run_algorithm1.py (e.g. results/DS-2)")
    ap.add_argument("--freeze", help="write the unfinished blocks of --results to this JSON file and list them")
    ap.add_argument("--cases", help="JSON file written by --freeze")
    ap.add_argument("--index", type=int, help="index of the unfinished block in --cases (0-based)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--max-cuts", type=int, default=100)
    ap.add_argument("--out", default="results/lp_window")
    a = ap.parse_args()
    if a.freeze:
        cases = unfinished_cases(a.results)
        os.makedirs(os.path.dirname(os.path.abspath(a.freeze)), exist_ok=True)
        with open(a.freeze, "w") as f:
            json.dump([dict(c, type=list(c["type"]), UB=-1 if c["UB"] == INF else c["UB"]) for c in cases], f)
        for i, c in enumerate(cases):
            print(i, c["dataset"], c["type"], c["W"], c["H"], "q", c["q"], "LB", c["LB"], "UB", c["UB"])
        print(f"{len(cases)} unfinished blocks written to {a.freeze}")
        return
    with open(a.cases) as f:
        c = json.load(f)[a.index]
    c = dict(c, type=tuple(c["type"]), UB=INF if c["UB"] < 0 else c["UB"])
    os.makedirs(a.out, exist_ok=True)
    name = f"{c['dataset']}_{a.index:03d}"
    run_case(c, a.threads, a.rounds, a.max_cuts, os.path.join(a.out, name + ".json"),
             os.path.join(a.out, name + "_sol.npz"))


if __name__ == "__main__":
    main()
