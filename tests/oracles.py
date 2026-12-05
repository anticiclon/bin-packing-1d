"""Independent methods used only to test the implementation. They share no code with bindim, except the
data classes and the solver interface of gurobipy / scipy."""
import itertools
import math

INF = math.inf


def admissible_orientations(l, w, h, rot):
    """Written independently of bindim.data.orientations."""
    if rot:
        return sorted(set(itertools.permutations((l, w, h))))
    return sorted({(l, w, h), (w, l, h)})


def brute_lambda(l, w, h, rot, W, H, q, Lbar):
    """Minimum X <= Lbar such that q items can be packed in [0,X]x[0,W]x[0,H], by exhaustive search over
    integer positions (sufficient for integer data); INF if there is none. For tiny instances only."""
    O = [d for d in admissible_orientations(l, w, h, rot) if d[1] <= W and d[2] <= H]
    if not O:
        return INF
    v = l * w * h
    for X in range(1, Lbar + 1):
        if q * v > X * W * H:
            continue
        cell = lambda x, y, z: (x * W + y) * H + z
        pl = []
        for (dx, dy, dz) in O:
            for x in range(X - dx + 1):
                for y in range(W - dy + 1):
                    for z in range(H - dz + 1):
                        m = 0
                        for a in range(x, x + dx):
                            for b in range(y, y + dy):
                                for c in range(z, z + dz):
                                    m |= 1 << cell(a, b, c)
                        pl.append(m)
        pl = sorted(set(pl))
        ncell = X * W * H

        def dfs(start, used, k):
            if k == q:
                return True
            if (ncell - bin(used).count("1")) < (q - k) * v:
                return False
            for i in range(start, len(pl)):
                if not (pl[i] & used) and dfs(i + 1, used | pl[i], k + 1):
                    return True
            return False
        if dfs(0, 0, 0):
            return X
    return INF


def bigM_lambda(l, w, h, rot, W, H, q, Lbar):
    """Minimum length with a continuous-position formulation and big-M disjunctions (Gurobi)."""
    import gurobipy as gp
    from gurobipy import GRB
    O = [d for d in admissible_orientations(l, w, h, rot) if d[1] <= W and d[2] <= H]
    if not O:
        return INF
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 1e-6
    m.Params.DualReductions = 0
    o = m.addVars(q, len(O), vtype=GRB.BINARY)
    p = m.addVars(q, 3, lb=0.0)
    ell = m.addVar(lb=0.0, ub=Lbar)
    size = (Lbar, W, H)
    ext = {(i, a): gp.quicksum(O[k][a] * o[i, k] for k in range(len(O))) for i in range(q) for a in range(3)}
    for i in range(q):
        m.addConstr(o.sum(i, "*") == 1)
        m.addConstr(p[i, 0] + ext[i, 0] <= ell)
        for a in (1, 2):
            m.addConstr(p[i, a] + ext[i, a] <= size[a])
    for i, j in itertools.combinations(range(q), 2):
        b = m.addVars(3, 2, vtype=GRB.BINARY)
        m.addConstr(b.sum() >= 1)
        for a in range(3):
            m.addConstr(p[i, a] + ext[i, a] <= p[j, a] + size[a] * (1 - b[a, 0]))
            m.addConstr(p[j, a] + ext[j, a] <= p[i, a] + size[a] * (1 - b[a, 1]))
    for i in range(q - 1):
        m.addConstr(p[i, 0] <= p[i + 1, 0])          # identical items: order by x
    m.setObjective(ell, GRB.MINIMIZE)
    m.optimize()
    if m.Status == GRB.INFEASIBLE:
        return INF
    assert m.Status == GRB.OPTIMAL, m.Status
    val = ell.X
    r = round(val)
    assert abs(val - r) < 1e-5, val
    return int(r)


def brute_1d(inst, X):
    """Optimal cost of the one-dimensional problem (Definition 4.4) by dynamic programming over the
    remaining demands; independent of the MILP and of the number of candidate bins."""
    from functools import lru_cache
    S = [s for s in inst.skus]
    configs = []
    for t in inst.bin_types:
        choices = [[0] + [q for q in range(1, s.nbar + 1) if (s.id, q, t.id) in X] for s in S]
        for qs in itertools.product(*choices):
            k = sum(1 for q in qs if q)
            if k == 0 or k > inst.m:
                continue
            if sum(X[(s.id, q, t.id)] for s, q in zip(S, qs) if q) <= t.L:
                configs.append((t.V, qs))

    @lru_cache(maxsize=None)
    def f(rem):
        if not any(rem):
            return 0
        best = INF
        for V, qs in configs:
            if all(q <= r for q, r in zip(qs, rem)):
                best = min(best, V + f(tuple(r - q for q, r in zip(qs, rem))))
        return best
    return f(tuple(s.d for s in S))


def oracle_3d(inst):
    """Optimal cost of the bin dimensioning problem with a direct three-dimensional MILP (Section 3):
    every item is a separate object, at most one bin per item and type, big-M disjunctions."""
    import gurobipy as gp
    from gurobipy import GRB
    items = [s for s in inst.skus for _ in range(s.d)]
    n = len(items)
    bins = [t for t in inst.bin_types for _ in range(n)]
    Mx = (max(t.L for t in inst.bin_types), max(t.W for t in inst.bin_types), max(t.H for t in inst.bin_types))
    O = [admissible_orientations(s.l, s.w, s.h, s.rot) for s in items]
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.5
    a = m.addVars(n, len(bins), vtype=GRB.BINARY)
    u = m.addVars(len(bins), vtype=GRB.BINARY, obj=[t.V for t in bins])
    o = {(i, k): m.addVar(vtype=GRB.BINARY) for i in range(n) for k in range(len(O[i]))}
    p = m.addVars(n, 3, lb=0.0)
    ext = {(i, c): gp.quicksum(O[i][k][c] * o[i, k] for k in range(len(O[i]))) for i in range(n) for c in range(3)}
    for i in range(n):
        m.addConstr(gp.quicksum(o[i, k] for k in range(len(O[i]))) == 1)
        m.addConstr(a.sum(i, "*") == 1)
        for b, t in enumerate(bins):
            m.addConstr(a[i, b] <= u[b])
            for c, size in enumerate((t.L, t.W, t.H)):
                m.addConstr(p[i, c] + ext[i, c] <= size + Mx[c] * (1 - a[i, b]))
    for i, j in itertools.combinations(range(n), 2):
        same = m.addVar(vtype=GRB.BINARY)
        for b in range(len(bins)):
            m.addConstr(same >= a[i, b] + a[j, b] - 1)
        beta = m.addVars(3, 2, vtype=GRB.BINARY)
        for c in range(3):
            m.addConstr(p[i, c] + ext[i, c] <= p[j, c] + Mx[c] * (1 - beta[c, 0]))
            m.addConstr(p[j, c] + ext[j, c] <= p[i, c] + Mx[c] * (1 - beta[c, 1]))
        if items[i].id == items[j].id:
            m.addConstr(beta.sum() >= same)
        else:
            m.addConstr(beta[0, 0] + beta[0, 1] >= same)          # stacking constraint: separated along X
    for b in range(len(bins)):
        pres = {}
        for s in inst.skus:
            idx = [i for i in range(n) if items[i].id == s.id]
            pres[s.id] = m.addVar(vtype=GRB.BINARY)
            for i in idx:
                m.addConstr(pres[s.id] >= a[i, b])
            m.addConstr(gp.quicksum(a[i, b] for i in idx) <= s.n)
        m.addConstr(gp.quicksum(pres.values()) <= inst.m)
    for b in range(len(bins) - 1):
        if bins[b] is bins[b + 1] or bins[b] == bins[b + 1]:
            m.addConstr(u[b] >= u[b + 1])
    m.ModelSense = GRB.MINIMIZE
    m.optimize()
    assert m.Status == GRB.OPTIMAL, m.Status
    return int(round(m.ObjVal))


# ------------------------------------------------------------------ constructive heuristics and lower bound
# Written directly from the working document on the heuristics (Sections 3 and 4), without the data structures of
# bindim.heuristics and bindim.lower_bound. X is a dict {(sku id, q, bin type id): length} with the finite values of
# the upper (heuristics) or lower (bound) block lengths.

def naive_heuristic(inst, X, order, rule, opening):
    """Algorithm 2 with a scan over all open bins; returns [(bin type id, [(sku id, q), ...]), ...]."""
    from fractions import Fraction
    types = list(inst.bin_types)
    per_sku = []
    for s in inst.skus:
        nh = max(q for q in range(1, s.nbar + 1) if any((s.id, q, t.id) in X for t in types))
        sizes = [nh] * (s.d // nh) + ([s.d % nh] if s.d % nh else [])
        per_sku.append([(s.id, q) for q in sizes])

    def rel(g):
        return min(Fraction(X[(g[0], g[1], t.id)], t.L) for t in types if (g[0], g[1], t.id) in X)

    seq = [g for gs in per_sku for g in gs]
    if order == "decreasing":
        seq = sorted(seq, key=lambda g: -rel(g))
    elif order == "interleaved":
        sk = sorted(range(len(per_sku)), key=lambda i: -rel(per_sku[i][0]))
        seq, r = [], 0
        while any(r < len(per_sku[i]) for i in sk):
            seq += [per_sku[i][r] for i in sk if r < len(per_sku[i])]
            r += 1
    bins = []                                                     # [type index, [groups]]

    def residual(b):
        return types[b[0]].L - sum(X[(s, q, types[b[0]].id)] for s, q in b[1])

    def eligible(b, g):
        key = (g[0], g[1], types[b[0]].id)
        return key in X and X[key] <= residual(b) and len(b[1]) < inst.m and all(s != g[0] for s, _ in b[1])

    def open_bin(g):
        cand = [k for k, t in enumerate(types) if (g[0], g[1], t.id) in X]
        sign = 1 if opening == "cheapest" else -1
        bins.append([min(cand, key=lambda k: (sign * types[k].V, k)), [g]])

    for g in seq:
        if rule == "next_fit":
            if bins and eligible(bins[-1], g):
                bins[-1][1].append(g)
            else:
                open_bin(g)
        elif rule == "first_fit":
            for b in bins:
                if eligible(b, g):
                    b[1].append(g)
                    break
            else:
                open_bin(g)
        else:
            cand = [(residual(b) - X[(g[0], g[1], types[b[0]].id)], j) for j, b in enumerate(bins) if eligible(b, g)]
            if cand:
                bins[min(cand)[1]][1].append(g)
            else:
                open_bin(g)
    out = []
    for k0, gs in bins:
        ok = [k for k, t in enumerate(types)
              if all((s, q, t.id) in X for s, q in gs) and sum(X[(s, q, t.id)] for s, q in gs) <= t.L]
        k = min(ok, key=lambda k: (types[k].V, k))
        assert types[k].V <= types[k0].V
        out.append((types[k].id, list(gs)))
    return out


def exact_prices(inst, X, alpha):
    """pi_s(alpha) of equation (2) in exact rational arithmetic; alpha is {bin type id: float}."""
    from fractions import Fraction
    out = {}
    for s in inst.skus:
        out[s.id] = min(Fraction(t.V) * (Fraction(alpha[t.id]) * Fraction(X[(s.id, q, t.id)], t.L)
                                         + (1 - Fraction(alpha[t.id])) / inst.m) / q
                        for q in range(1, s.nbar + 1) for t in inst.bin_types if (s.id, q, t.id) in X)
    return out


def patterns(inst, X, t):
    """All patterns of type t: tuples of (sku id, q) with distinct SKUs, at most m groups, total length <= L_t."""
    S = list(inst.skus)
    out = []

    def rec(i, cur, length):
        if i == len(S):
            if cur:
                out.append(tuple(cur))
            return
        rec(i + 1, cur, length)
        if len(cur) < inst.m:
            for q in range(1, S[i].nbar + 1):
                key = (S[i].id, q, t.id)
                if key in X and length + X[key] <= t.L:
                    rec(i + 1, cur + [(S[i].id, q)], length + X[key])
    rec(0, [], 0)
    return out


def pattern_lp(inst, X):
    """Optimal value of the linear relaxation of the set covering formulation whose columns are the patterns."""
    import numpy as np
    from scipy.optimize import linprog
    cols, cost = [], []
    ids = [s.id for s in inst.skus]
    for t in inst.bin_types:
        for p in patterns(inst, X, t):
            col = [0] * len(ids)
            for s, q in p:
                col[ids.index(s)] = q
            cols.append(col)
            cost.append(t.V)
    A = np.array(cols, dtype=float).T
    res = linprog(cost, A_ub=-A, b_ub=-np.array([s.d for s in inst.skus], dtype=float), bounds=(0, None),
                  method="highs")
    assert res.status == 0
    return res.fun
