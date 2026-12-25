"""One-dimensional problem (Definition 4.4) and its MILP formulation (Section 6 of the draft).

Pipeline: block lengths X*_{s,q,t} with Algorithm 1, initial upper bound z^UB, number of candidate bins |J_t|
(Proposition 6.1, equation (9)), model (10)-(16), and reconstruction of a three-dimensional solution from the
optimal blocks (proof of Theorem 4.1), which is checked by the independent validator.

The model is built with the matrix interface of gurobipy. Its variables are ordered by family (y, then beta, then
omega) and, within each family, by bin type (in the order of inst.bin_types), candidate bin j and then, for beta, the
compatible pairs (s, q) of the type and, for omega, the SKUs with a compatible pair. `model_size` counts the
variables, constraints and nonzero coefficients before anything is built. `run_milp` solves the model, optionally
from a starting solution and with a time limit, and reports the outcome instead of raising an exception
(experiments on small instances); `solve_milp` keeps the behaviour of a complete method: it returns an optimal
solution or raises SolverIncomplete.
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
    """|J_t| = min{sum_s d_s, floor(z^UB / V_t)} (equation (9), Proposition 6.1)."""
    D = sum(s.d for s in inst.skus)
    return {t.id: min(D, zUB // t.V) for t in inst.bin_types}


@dataclass
class Solution1D:
    cost: int
    bins: list          # [(bin type id, [(sku id, q), ...]), ...]


@dataclass
class ModelSize:
    """Size of model (10)-(16) for given candidate bins, counted without building it."""
    J: dict             # {bin type id: |J_t|}
    bins: int           # sum_t |J_t|: variables y
    beta: int           # variables beta_{sqjt}: sum_t |J_t| |F_t|
    omega: int          # variables omega_{sjt}: sum_t |J_t| |S_t|, S_t = SKUs with some (s, q, t) in F
    constraints: int
    nonzeros: int

    @property
    def variables(self) -> int:
        return self.bins + self.beta + self.omega


@dataclass
class MILPResult:
    """Outcome of a run of model (10)-(16).

    outcome: 'optimal' (proved within the limits), 'time_limit' (best solution and best bound recorded),
    'unproven' (the solver reported an optimal status, but the bound that it reports, rounded, is below the cost of
    its solution, so optimality is not proved; the solution, checked like any other, is kept, and message gives both
    values), 'too_large' (more nonzeros than max_nnz: the model is not built) or 'failure' (any other end; see
    message).
    Costs and bounds are total bin volumes in (0.01 cm)^3. `bound` is the best lower bound proved by the solver,
    rounded up to an attainable value (the objective is an integer multiple of gcd); it equals `solution.cost`
    when the outcome is 'optimal', and it is None if the solver stopped before proving any bound (see round_bound).
    If the time limit stops the solver before it loads the starting solution, the final solution is the starting
    solution. `time_best` is the solver time at which the final solution was found (0 if it is the starting
    solution) and `improvements` the number of solutions found that improved on the best solution known at that
    time, starting from the starting solution. `objval_raw` is ObjVal of the solver times gcd and `int_violation`
    the largest distance of a variable of the solver's final vector to the nearest integer (both None if the solver
    returned no solution)."""
    outcome: str
    size: ModelSize
    solution: Solution1D = None
    bound: int = None
    bound_raw: float = None         # ObjBound of the solver times gcd, before rounding
    status: int = None              # Gurobi status code
    message: str = ""
    start_cost: int = None
    build_seconds: float = 0.0
    solve_seconds: float = 0.0      # Runtime of the solver
    nodes: float = None
    time_best: float = None
    improvements: int = 0
    objval_raw: float = None        # ObjVal of the solver times gcd
    int_violation: float = None     # largest distance to an integer in the solver's final vector


@dataclass
class LPResult:
    """Linear relaxation of model (10)-(16): status 'optimal', 'time_limit', 'too_large' or 'failure'; value is
    the optimal value (total bin volume, in floating point) and is set only when the status is 'optimal'."""
    status: str
    value: float = None
    message: str = ""
    build_seconds: float = 0.0
    solve_seconds: float = 0.0


def _layout(inst: Instance, X: dict):
    """Compatible pairs per bin type: for every type, in the order of inst.bin_types, the arrays (sku index, q, X)
    of F_t sorted by (sku index, q), the position of the SKU of each pair in S_t, and |S_t|. Checks X."""
    import numpy as np
    sidx = {s.id: k for k, s in enumerate(inst.skus)}
    tidx = {t.id: k for k, t in enumerate(inst.bin_types)}
    per = [[] for _ in inst.bin_types]
    for (sid, q, tid), v in X.items():
        if sid not in sidx or tid not in tidx:
            raise ValueError(f"X: unknown SKU or bin type in {(sid, q, tid)}")
        s, t = inst.skus[sidx[sid]], inst.bin_types[tidx[tid]]
        if not isinstance(q, (int, np.integer)) or not 1 <= q <= s.nbar:
            raise ValueError(f"X: q out of range in {(sid, q, tid)}")
        if not isinstance(v, (int, np.integer)) or not 0 < v <= t.L:
            raise ValueError(f"X: invalid block length {v} for {(sid, q, tid)}")
        per[tidx[tid]].append((sidx[sid], int(q), int(v)))
    out = []
    for lst in per:
        lst.sort()
        f_sku = np.array([a for a, _, _ in lst], dtype=np.int64)
        f_q = np.array([b for _, b, _ in lst], dtype=np.int64)
        f_X = np.array([c for _, _, c in lst], dtype=np.int64)
        skus_t, f_u = np.unique(f_sku, return_inverse=True) if len(lst) else (np.zeros(0, np.int64), np.zeros(0, np.int64))
        out.append((f_sku, f_q, f_X, f_u.astype(np.int64), len(skus_t)))
    return out


def model_size(inst: Instance, X: dict, J: dict, layout=None) -> ModelSize:
    """Numbers of variables, constraints and nonzero coefficients of model (10)-(16) with |J_t| = J[t.id]:
    (11) one row per SKU, (12) one row per omega, (13) and (14) one row per candidate bin, (15) |J_t| - 1 rows per
    type; nonzeros: beta appears in (11), (12) and (14), omega in (12) and (13), y in (13), (14) and (15)."""
    layout = layout or _layout(inst, X)
    bins = beta = omega = sym = 0
    for t, (f_sku, _, _, _, nS) in zip(inst.bin_types, layout):
        Jt = int(J[t.id])
        if Jt < 0:
            raise ValueError(f"negative number of candidate bins for {t.id}")
        bins += Jt
        beta += Jt * len(f_sku)
        omega += Jt * nS
        sym += max(Jt - 1, 0)
    constraints = len(inst.skus) + omega + 2 * bins + sym
    nonzeros = 3 * beta + 2 * omega + 2 * bins + 2 * sym
    return ModelSize(dict(J), bins, beta, omega, constraints, nonzeros)


def build_model(inst: Instance, X: dict, J: dict, relax=False, layout=None):
    """Builds model (10)-(16) (its linear relaxation if relax) with the matrix interface of gurobipy.
    Returns (model, x, gcd, layout, offsets), where x is the MVar of all variables and offsets[k] = (first y,
    first beta, first omega) of the k-th bin type. The objective is in units of gcd, the greatest common divisor of
    the bin volumes, so it is integer on integer solutions."""
    import gurobipy as gp
    import numpy as np
    import scipy.sparse as sp
    from gurobipy import GRB
    layout = layout or _layout(inst, X)
    size = model_size(inst, X, J, layout)
    types = inst.bin_types
    gcd = 0
    for t in types:
        gcd = math.gcd(gcd, t.V)
    nv = size.variables
    offsets, oy, ob, ow = [], 0, size.bins, size.bins + size.beta
    for t, (f_sku, _, _, _, nS) in zip(types, layout):
        Jt = int(J[t.id])
        offsets.append((oy, ob, ow))
        oy += Jt
        ob += Jt * len(f_sku)
        ow += Jt * nS
    obj = np.zeros(nv)
    rows = {"dem": [], "pres": [], "max": [], "cap": [], "sym": []}
    nsym = 0
    for k, (t, (f_sku, f_q, f_X, f_u, nS)) in enumerate(zip(types, layout)):
        Jt, nF = int(J[t.id]), len(f_sku)
        y0, b0, w0 = offsets[k]
        if Jt == 0:
            continue
        jy = np.arange(Jt, dtype=np.int64)
        obj[y0:y0 + Jt] = t.V // gcd
        ycol = y0 + jy
        rmax = y0 + jy                                   # rows of (13) and (14) are numbered like the y variables
        if nF:
            jj = np.repeat(jy, nF)
            ff = np.tile(np.arange(nF, dtype=np.int64), Jt)
            bcol = b0 + jj * nF + ff
            rows["dem"].append((f_sku[ff], bcol, f_q[ff].astype(float)))
            prow = (w0 - size.bins - size.beta) + jj * nS + f_u[ff]      # rows of (12) are numbered like omega
            rows["pres"].append((prow, bcol, np.ones(len(bcol))))
            rows["cap"].append((rmax[jj], bcol, f_X[ff].astype(float)))
        if nS:
            jw = np.repeat(jy, nS)
            uu = np.tile(np.arange(nS, dtype=np.int64), Jt)
            wcol = w0 + jw * nS + uu
            rows["pres"].append((wcol - size.bins - size.beta, wcol, -np.ones(len(wcol))))
            rows["max"].append((rmax[jw], wcol, np.ones(len(wcol))))
        rows["max"].append((rmax, ycol, np.full(Jt, -float(inst.m))))
        rows["cap"].append((rmax, ycol, np.full(Jt, -float(t.L))))
        if Jt > 1:                                       # (15): y_{j+1,t} - y_{j,t} <= 0
            r = nsym + np.arange(Jt - 1, dtype=np.int64)
            rows["sym"].append((np.concatenate([r, r]), np.concatenate([ycol[1:], ycol[:-1]]),
                                np.concatenate([np.ones(Jt - 1), -np.ones(Jt - 1)])))
            nsym += Jt - 1

    def matrix(name, nrows):
        parts = rows[name]
        if not parts:
            return sp.csr_matrix((nrows, nv))
        r = np.concatenate([p[0] for p in parts])
        c = np.concatenate([p[1] for p in parts])
        d = np.concatenate([p[2] for p in parts])
        return sp.csr_matrix((d, (r, c)), shape=(nrows, nv))

    m = gp.Model()
    m.Params.OutputFlag = 0
    if relax:
        x = m.addMVar(nv, lb=0.0, ub=1.0, obj=obj, vtype=GRB.CONTINUOUS)
    else:
        x = m.addMVar(nv, obj=obj, vtype=GRB.BINARY)
    m.ModelSense = GRB.MINIMIZE
    d = np.array([s.d for s in inst.skus], dtype=float)
    m.addMConstr(matrix("dem", len(inst.skus)), x, "=", d)                       # (11)
    m.addMConstr(matrix("pres", size.omega), x, "=", np.zeros(size.omega))      # (12)
    m.addMConstr(matrix("max", size.bins), x, "<", np.zeros(size.bins))         # (13)
    m.addMConstr(matrix("cap", size.bins), x, "<", np.zeros(size.bins))         # (14)
    m.addMConstr(matrix("sym", nsym), x, "<", np.zeros(nsym))                   # (15)
    m.update()
    if (m.NumVars, m.NumConstrs, m.NumNZs) != (size.variables, size.constraints, size.nonzeros):
        raise AssertionError("the model built differs from model_size")
    return m, x, gcd, layout, offsets


def _start_vector(inst, X, J, layout, offsets, start: Solution1D, nv):
    """0-1 vector of a solution: the bins of each type are assigned to the candidate bins 1, 2, ... of the type."""
    import numpy as np
    check_1d(inst, X, start)
    sidx = {s.id: k for k, s in enumerate(inst.skus)}
    tidx = {t.id: k for k, t in enumerate(inst.bin_types)}
    v = np.zeros(nv)
    used = [0] * len(inst.bin_types)
    pos = []
    for f_sku, f_q, _, f_u, _ in layout:
        pos.append({(int(a), int(b)): (f, int(u)) for f, (a, b, u) in enumerate(zip(f_sku, f_q, f_u))})
    for tid, groups in start.bins:
        k = tidx[tid]
        j = used[k]
        used[k] += 1
        if j >= int(J[tid]):
            raise ValueError(f"the starting solution has more than |J_t| = {J[tid]} bins of type {tid}")
        y0, b0, w0 = offsets[k]
        nF, nS = len(layout[k][0]), layout[k][4]
        v[y0 + j] = 1
        for sid, q in groups:
            f, u = pos[k][(sidx[sid], q)]
            v[b0 + j * nF + f] = 1
            v[w0 + j * nS + u] = 1
    return v


def _extract(inst, J, layout, offsets, xv) -> Solution1D:
    """Bins of a 0-1 solution vector: every used candidate bin, with the groups (s, q) whose beta is one."""
    import numpy as np
    bins, cost = [], 0
    for k, t in enumerate(inst.bin_types):
        Jt = int(J[t.id])
        y0, b0, _ = offsets[k]
        f_sku, f_q = layout[k][0], layout[k][1]
        nF = len(f_sku)
        for j in np.nonzero(xv[y0:y0 + Jt] > 0.5)[0]:
            sel = np.nonzero(xv[b0 + j * nF:b0 + (j + 1) * nF] > 0.5)[0]
            bins.append((t.id, sorted((inst.skus[int(f_sku[f])].id, int(f_q[f])) for f in sel)))
            cost += t.V
    return Solution1D(cost, bins)


BOUND_MARGIN = 0.2


def round_bound(bound_raw, gcd, cost):
    """Lower bound of the integer model from bound_raw = ObjBound * gcd, where ObjBound is the bound of the solver
    in units of gcd; None if bound_raw is None. The objective is an integer number of units on every solution, so
    ObjBound is rounded up after subtracting a margin for the tolerances of the solver: 1e-6 |ObjBound|, but at most
    BOUND_MARGIN = 0.2 units. Capping the margin keeps the rounding exact on large objectives: if the solver stops
    at optimality with MIPGapAbs = 0.5 and its objective value is less than 0.3 units from the cost of the rounded
    solution, the bound rounds to that cost. The result is at most `cost`."""
    if bound_raw is None:
        return None
    ob = bound_raw / gcd
    return min(math.ceil(ob - min(BOUND_MARGIN, 1e-6 * max(1.0, abs(ob)))) * gcd, cost)


def _bound(m, gcd, cost):
    """(ObjBound * gcd, round_bound of it), or (None, None) if the solver proved no bound."""
    import gurobipy as gp
    try:
        ob = m.ObjBound
    except gp.GurobiError:
        return None, None
    if not math.isfinite(ob) or ob <= -1e30:
        return None, None
    return ob * gcd, round_bound(ob * gcd, gcd, cost)


def check_vector(xv, obj, objval, int_feas_tol):
    """Checks a solution vector of the solver: every variable is within int_feas_tol of an integer (so rounding it
    at 0.5 is unambiguous), and objval, the objective value reported by the solver, is obj @ xv within a relative
    1e-6. Values within the integrality tolerance make objval differ from the objective of the rounded vector by up
    to int_feas_tol times the sum of the objective coefficients of the variables involved, so objval need not be
    an integer. Returns (largest integrality violation, objective of the rounded vector)."""
    import numpy as np
    r = np.round(xv)
    viol = float(np.max(np.abs(xv - r))) if len(xv) else 0.0
    if viol > int_feas_tol * (1 + 1e-9):
        raise RuntimeError(f"the solution of the solver has a variable {viol:g} away from an integer")
    v = float(obj @ xv)
    if abs(objval - v) > 1e-6 * max(1.0, abs(v)):
        raise RuntimeError(f"objective value {objval!r} of the solver differs from that of its vector, {v!r}")
    return viol, float(obj @ r)


def run_milp(inst: Instance, X: dict, J: dict, start: Solution1D = None, threads=1, time_limit=None,
             max_nnz=None, log_file=None) -> MILPResult:
    """Model (10)-(16) with |J_t| = J[t.id], from the starting solution `start` if given (it must use at most |J_t|
    bins of each type). The final solution is checked against Definition 4.4, the solver's vector with check_vector,
    and the cost of the solution against the objective of the rounded vector. Errors of the solver and exhaustion of
    the memory give the outcome 'failure'; inconsistencies raise."""
    import time
    import gurobipy as gp
    from gurobipy import GRB
    layout = _layout(inst, X)
    size = model_size(inst, X, J, layout)
    res = MILPResult("failure", size, start_cost=None if start is None else start.cost)
    if max_nnz is not None and size.nonzeros > max_nnz:
        res.outcome, res.message = "too_large", f"{size.nonzeros} nonzeros > {max_nnz:g}"
        return res
    t0 = time.time()
    try:
        m, x, gcd, layout, offsets = build_model(inst, X, J, False, layout)
        if start is not None:
            x.Start = _start_vector(inst, X, J, layout, offsets, start, size.variables)
        m.Params.Threads = threads
        m.Params.MIPGap = 0.0
        m.Params.MIPGapAbs = 0.5                 # integer objective: a gap below 1 proves optimality
        if time_limit is not None:
            m.Params.TimeLimit = time_limit
        if log_file is not None:
            m.Params.LogFile = log_file
            m.Params.LogToConsole = 0
            m.Params.OutputFlag = 1
        res.build_seconds = time.time() - t0
        sols = []

        def cb(model, where):
            if where == GRB.Callback.MIPSOL:
                sols.append((model.cbGet(GRB.Callback.RUNTIME), model.cbGet(GRB.Callback.MIPSOL_OBJ)))
        m.optimize(cb)
        res.status, res.solve_seconds, res.nodes = m.Status, m.Runtime, m.NodeCount
        if m.SolCount > 0:
            xv = x.X
            sol = _extract(inst, J, layout, offsets, xv)
            check_1d(inst, X, sol)
            res.int_violation, rounded = check_vector(xv, x.Obj, m.ObjVal, m.Params.IntFeasTol)
            res.objval_raw = m.ObjVal * gcd
            fin = sol.cost // gcd
            if rounded != fin:
                raise RuntimeError(f"cost {sol.cost} of the selected bins differs from the objective of the rounded "
                                   f"vector, {rounded!r} units of {gcd}")
            res.solution = sol
            res.bound_raw, res.bound = _bound(m, gcd, sol.cost)
            best = None if start is None else start.cost // gcd
            for rt, ob in sols:
                if best is None or ob < best - 0.5:
                    if best is not None:
                        res.improvements += 1
                    best = ob
            res.time_best = next((rt for rt, ob in sols if ob <= fin + 0.5), 0.0)
            if start is not None and res.improvements == 0:
                res.time_best = 0.0
        elif start is not None and m.Status == GRB.TIME_LIMIT:
            # stopped before the starting solution was loaded: it is still the best solution known
            res.solution, res.time_best = start, 0.0
            res.bound_raw, res.bound = _bound(m, gcd, start.cost)
        if m.Status == GRB.OPTIMAL:
            res.outcome = "optimal"
            if res.solution is None or (res.bound is not None and res.bound > res.solution.cost):
                raise RuntimeError(f"optimal status with bound {res.bound} (ObjBound * gcd = {res.bound_raw!r}) and "
                                   f"cost {None if res.solution is None else res.solution.cost} "
                                   f"(ObjVal * gcd = {res.objval_raw!r})")
            if res.bound != res.solution.cost:                       # seen with Gurobi 12.0.3: not a proof
                res.outcome = "unproven"
                res.message = (f"Gurobi status OPTIMAL with bound {res.bound} (ObjBound * gcd = {res.bound_raw!r}) "
                               f"below the cost {res.solution.cost} (ObjVal * gcd = {res.objval_raw!r})")
        elif m.Status == GRB.TIME_LIMIT and res.solution is not None:
            res.outcome = "time_limit"
        else:
            res.message = f"Gurobi status {m.Status}" + ("" if m.SolCount else ", no solution")
        if start is not None and res.solution is not None and res.solution.cost > start.cost:
            raise RuntimeError("the final solution is worse than the starting solution")
        m.dispose()
    except (MemoryError, gp.GurobiError) as e:
        res.outcome, res.message = "failure", f"{type(e).__name__}: {e}"
        res.solution = None
    return res


def solve_lp_relaxation(inst: Instance, X: dict, J: dict, threads=1, time_limit=None, max_nnz=None,
                        log_file=None) -> LPResult:
    """Linear relaxation of model (10)-(16) with the same candidate bins (0 <= variables <= 1)."""
    import time
    import gurobipy as gp
    from gurobipy import GRB
    layout = _layout(inst, X)
    size = model_size(inst, X, J, layout)
    if max_nnz is not None and size.nonzeros > max_nnz:
        return LPResult("too_large", message=f"{size.nonzeros} nonzeros > {max_nnz:g}")
    t0 = time.time()
    try:
        m, x, gcd, _, _ = build_model(inst, X, J, True, layout)
        m.Params.Threads = threads
        if time_limit is not None:
            m.Params.TimeLimit = time_limit
        if log_file is not None:
            m.Params.LogFile = log_file
            m.Params.LogToConsole = 0
            m.Params.OutputFlag = 1
        res = LPResult("failure", build_seconds=time.time() - t0)
        m.optimize()
        res.solve_seconds = m.Runtime
        if m.Status == GRB.OPTIMAL:
            res.status, res.value = "optimal", m.ObjVal * gcd
        elif m.Status == GRB.TIME_LIMIT:
            res.status = "time_limit"
        else:
            res.message = f"Gurobi status {m.Status}"
        m.dispose()
        return res
    except (MemoryError, gp.GurobiError) as e:
        return LPResult("failure", message=f"{type(e).__name__}: {e}", build_seconds=time.time() - t0)


def solve_milp(inst: Instance, X: dict, J: dict = None, threads=1, time_limit=None) -> Solution1D:
    """Optimal solution of model (10)-(16) (|J_t| by equation (9) with the initial z^UB if J is None); raises
    SolverIncomplete if optimality is not proved."""
    if J is None:
        J = num_candidate_bins(inst, initial_upper_bound(inst, X))
    res = run_milp(inst, X, J, threads=threads, time_limit=time_limit)
    if res.outcome != "optimal":
        raise SolverIncomplete(f"MILP {res.outcome}: {res.message}")
    return res.solution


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
