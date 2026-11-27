"""One-dimensional problem (Definition 4.4) and its MILP formulation (Section 5).

Pipeline: block lengths X*_{s,q,t} with Algorithm 1, initial upper bound z^UB, number of candidate bins |J_t|
(Proposition 5.1), model (obj)-(c:binary), and reconstruction of a three-dimensional solution from the
optimal blocks (proof of Theorem 4.1), which is checked by the independent validator.
"""
import math
from dataclasses import dataclass

from .block import INF, SolverIncomplete, algorithm1
from .data import Instance, PackedBin, PlacedItem
from .validate import validate_solution


def preprocess(inst: Instance, solver="gurobi", threads=1, time_limit=None, log=None):
    """Runs Algorithm 1 once per item type and returns (blocks, X), where X = {(s, q, t): X*_{s,q,t}}
    contains only the compatible triples, i.e. X has key set F."""
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    Lbar = max(t.L for t in inst.bin_types)
    by_type = {}
    for s in inst.skus:
        by_type.setdefault(s.item_type, []).append(s)
    blocks = {it: algorithm1(it, max(s.nbar for s in ss), secs, Lbar, solver, threads, time_limit, log=log)
              for it, ss in by_type.items()}
    X = {}
    for s in inst.skus:
        res = blocks[s.item_type]
        for t in inst.bin_types:
            for q in range(1, s.nbar + 1):
                lam = res[(t.W, t.H)][q].lam
                if lam != INF and lam <= t.L:
                    X[(s.id, q, t.id)] = int(lam)
    return blocks, X


def initial_upper_bound(inst: Instance, X: dict) -> int:
    """z^UB = sum_s d_s min{V_t : t in T_{s,1}} (each item alone in the smallest compatible bin type)."""
    z = 0
    for s in inst.skus:
        V = [t.V for t in inst.bin_types if (s.id, 1, t.id) in X]
        if not V:
            raise ValueError(f"SKU {s.id} fits in no bin type")
        z += s.d * min(V)
    return z


def num_candidate_bins(inst: Instance, zUB: int) -> dict:
    """|J_t| = min{sum_s d_s, floor(z^UB / V_t)} (equation (eq:num_bins))."""
    D = sum(s.d for s in inst.skus)
    return {t.id: min(D, zUB // t.V) for t in inst.bin_types}


@dataclass
class Solution1D:
    cost: int
    bins: list          # [(bin type id, [(sku id, q), ...]), ...]


def solve_milp(inst: Instance, X: dict, J: dict = None, threads=1, time_limit=None) -> Solution1D:
    """Builds and solves model (obj)-(c:binary) with Gurobi. Volumes are divided by their greatest common
    divisor, so the objective is integer and an absolute gap below 1 proves optimality."""
    import gurobipy as gp
    from gurobipy import GRB
    if J is None:
        J = num_candidate_bins(inst, initial_upper_bound(inst, X))
    gcd = 0
    for t in inst.bin_types:
        gcd = math.gcd(gcd, t.V)
    types = {t.id: t for t in inst.bin_types}
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Threads = threads
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.5
    if time_limit is not None:
        m.Params.TimeLimit = time_limit
    y = {(j, t): m.addVar(vtype=GRB.BINARY, obj=types[t].V // gcd) for t in J for j in range(J[t])}
    p = {(s, q, j, t): m.addVar(vtype=GRB.BINARY) for (s, q, t) in X for j in range(J[t])}
    st = {(s, t) for (s, q, t) in X}
    w = {(s, j, t): m.addVar(vtype=GRB.BINARY) for (s, t) in st for j in range(J[t])}
    terms = {}
    for (s, q, j, t), var in p.items():
        terms.setdefault(s, []).append(q * var)
    for s in inst.skus:                                                                   # (c:demand)
        m.addConstr(gp.quicksum(terms.get(s.id, [])) == s.d)
    byw = {}
    for (s, q, j, t), var in p.items():
        byw.setdefault((s, j, t), []).append(var)
    for key, var in w.items():                                                            # (c:presence)
        m.addConstr(gp.quicksum(byw[key]) == var)
    wb, cap = {}, {}
    for (s, j, t), var in w.items():
        wb.setdefault((j, t), []).append(var)
    for (s, q, j, t), var in p.items():
        cap.setdefault((j, t), []).append(X[(s, q, t)] * var)
    for (j, t), var in y.items():
        m.addConstr(gp.quicksum(wb.get((j, t), [])) <= inst.m * var)                       # (c:max_skus)
        m.addConstr(gp.quicksum(cap.get((j, t), [])) <= types[t].L * var)                 # (c:capacity)
        if j + 1 < J[t]:
            m.addConstr(var >= y[(j + 1, t)])                                             # (c:symmetry)
    m.ModelSense = GRB.MINIMIZE
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise SolverIncomplete(f"Gurobi status {m.Status}")
    bins = []
    for (j, t), var in sorted(y.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if var.X > 0.5:
            groups = sorted((s, q) for (s, q, jj, tt), pv in p.items() if jj == j and tt == t and pv.X > 0.5)
            bins.append((t, groups))
    cost = sum(types[t].V for t, _ in bins)
    if cost != round(m.ObjVal) * gcd:
        raise RuntimeError("objective value does not match the selected bins")
    return Solution1D(cost, bins)


def check_1d(inst: Instance, X: dict, sol: Solution1D):
    """Checks conditions (i)-(iv) of Definition 4.4 and the cost directly."""
    def req(cond, msg):
        if not cond:
            raise RuntimeError(f"invalid one-dimensional solution: {msg}")
    nbar = {s.id: s.nbar for s in inst.skus}
    types = {t.id: t for t in inst.bin_types}
    stored = {s.id: 0 for s in inst.skus}
    for t, groups in sol.bins:
        skus = [s for s, _ in groups]
        req(len(skus) == len(set(skus)) and len(skus) <= inst.m, f"condition (i) in a bin of type {t}")
        req(all(1 <= q <= nbar[s] and (s, q, t) in X for s, q in groups), f"condition (ii) in a bin of type {t}")
        req(sum(X[(s, q, t)] for s, q in groups) <= types[t].L, f"condition (iii) in a bin of type {t}")
        for s, q in groups:
            stored[s] += q
    req(all(stored[s.id] == s.d for s in inst.skus), "condition (iv)")
    req(sol.cost == sum(types[t].V for t, _ in sol.bins), "cost")


def to_3d(inst: Instance, blocks: dict, sol: Solution1D) -> list:
    """Places the optimal blocks of the groups of each bin one after another along the X-axis."""
    skus = {s.id: s for s in inst.skus}
    types = {t.id: t for t in inst.bin_types}
    out = []
    for t, groups in sol.bins:
        tb, x0, items = types[t], 0, []
        for s, q in groups:
            r = blocks[skus[s].item_type][(tb.W, tb.H)][q]
            items += [PlacedItem(s, it.x + x0, it.y, it.z, it.dx, it.dy, it.dz) for it in r.items]
            x0 += r.lam
        out.append(PackedBin(t, items))
    return out


def solve(inst: Instance, solver="gurobi", threads=1, time_limit=None, log=None):
    """Complete method: returns (cost, three-dimensional solution), validated independently."""
    blocks, X = preprocess(inst, solver, threads, time_limit, log)
    sol = solve_milp(inst, X, threads=threads, time_limit=time_limit)
    check_1d(inst, X, sol)
    bins = to_3d(inst, blocks, sol)
    if validate_solution(inst, bins) != sol.cost:
        raise RuntimeError("cost of the three-dimensional solution differs from the MILP cost")
    return sol.cost, bins
