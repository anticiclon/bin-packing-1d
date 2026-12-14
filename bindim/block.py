"""Block problem (Sections 4.2 and 4.3): exact block lengths lambda_s(q, W, H) and optimal blocks.

Notation follows the paper, except that W denotes the bin depth (D in the paper), so that a cross-section is
written W x H and W* (field Wstar) is D*, and that the sets of extents Delta^X, Delta^Y, Delta^Z are DX, DY, DZ.
Other notation: O' (orientations that fit in the cross-section), Sigma_k, H*, c(theta), g(k), LB^vol(q),
M^Y, M^Z, K, G, Lambda, bar X, LB, UB, bar L.
Lengths are integers (0.01 cm); INF stands for any value greater than bar L.
"""
import dataclasses
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .data import PlacedItem, SKU, orientations
from .validate import validate_block

INF = math.inf
TYPE_ID = "item"  # SKU identifier used for the items of a block (blocks depend only on the item type)


class SolverIncomplete(RuntimeError):
    """The solver stopped without proving optimality or infeasibility. Such a result is never accepted."""


class Inconsistency(RuntimeError):
    """A computed value contradicts a proven bound: indicates an error in the implementation."""


try:                                                   # failures of a block model that the tolerant mode records
    from gurobipy import GurobiError as _GurobiError
    FAILURES = (SolverIncomplete, MemoryError, _GurobiError)
except ImportError:                                    # HiGHS only
    FAILURES = (SolverIncomplete, MemoryError)


# --------------------------------------------------------------------------------------------- Sigma sets

def sums(D, M, k=None) -> np.ndarray:
    """Sigma_k(D) intersected with [0, M], sorted (Sigma_infinity if k is None). D: positive integers."""
    M = int(M)
    if M < 0:
        return np.zeros(0, np.int64)
    dims = sorted({int(d) for d in D if 0 < int(d) <= M})
    r, mask = 1, (1 << (M + 1)) - 1
    if k is None:
        for d in dims:                       # closure under adding multiples of d (shifts d, 2d, 4d, ...)
            s = d
            while s <= M:
                r |= (r << s) & mask
                s <<= 1
    else:
        for _ in range(int(k)):              # after j rounds: sums of at most j elements
            new = r
            for d in dims:
                new |= (r << d) & mask
            if new == r:
                break
            r = new
    bits = np.unpackbits(np.frombuffer(r.to_bytes((M + 8) // 8, "little"), np.uint8), bitorder="little")
    return np.nonzero(bits[:M + 1])[0].astype(np.int64)


# --------------------------------------------------------------------------------------------- sections

@dataclass(frozen=True)
class Section:
    """Data of a cross-section W x H (depth x height) for an item type: O', Delta^X, Delta^Y, Delta^Z, W*, H*."""
    W: int
    H: int
    O: tuple
    DX: tuple
    DY: tuple
    DZ: tuple
    Wstar: int
    Hstar: int

    @property
    def key(self):
        """Cross-sections with the same key have identical block lengths."""
        return (self.O, self.Wstar, self.Hstar)


def section(l, w, h, rot, W, H):
    """Section data, or None if no orientation fits in the cross-section (then lambda = INF)."""
    O = tuple(d for d in orientations(l, w, h, rot) if d[1] <= W and d[2] <= H)
    if not O:
        return None
    DX, DY, DZ = (tuple(sorted({d[a] for d in O})) for a in range(3))
    return Section(W, H, O, DX, DY, DZ, int(sums(DY, W)[-1]), int(sums(DZ, H)[-1]))


# --------------------------------------------------------------------------------------------- bounds

def _grid_count(a, b, r):
    return (a // r[0]) * (b // r[1])


def layer_pattern(sec: Section, theta: int):
    """Capacity c(theta) of a layer of thickness theta (equation (eq:layer)) and the pattern attaining it:
    the best single grid, or two grids separated by a cut kappa parallel to the Y-axis or to the Z-axis."""
    W, H = sec.W, sec.H
    rects = sorted({(d[1], d[2]) for d in sec.O if d[0] <= theta})
    best = (0, None)
    for r in rects:
        c = _grid_count(W, H, r)
        if c > best[0]:
            best = (c, ("grid", r))
    for axis in ("Z", "Y"):
        D = H if axis == "Z" else W
        cuts = sums([r[1] if axis == "Z" else r[0] for r in rects], D)
        cuts = cuts[(cuts > 0) & (cuts < D)]                     # C^Z_theta or C^Y_theta
        if not len(cuts):
            continue
        if axis == "Z":
            A = np.array([_grid_count(W, cuts, r) for r in rects]); B = np.array([_grid_count(W, H - cuts, r) for r in rects])
        else:
            A = np.array([_grid_count(cuts, H, r) for r in rects]); B = np.array([_grid_count(W - cuts, H, r) for r in rects])
        tot = A.max(0) + B.max(0)
        k = int(tot.argmax())
        if tot[k] > best[0]:
            best = (int(tot[k]), ("split" + axis, int(cuts[k]), rects[int(A[:, k].argmax())], rects[int(B[:, k].argmax())]))
    return best


def _expand(W, H, pat):
    """(y, z, dy, dz) of the cells of a layer pattern."""
    out = []

    def fill(y0, z0, Ye, Ze, r):
        for i in range(Ye // r[0]):
            for k in range(Ze // r[1]):
                out.append((y0 + i * r[0], z0 + k * r[1], r[0], r[1]))
    if pat[0] == "grid":
        fill(0, 0, W, H, pat[1])
    elif pat[0] == "splitZ":
        _, c, ra, rb = pat; fill(0, 0, W, c, ra); fill(0, c, W, H - c, rb)
    else:
        _, c, ra, rb = pat; fill(0, 0, c, H, ra); fill(c, 0, W - c, H, rb)
    return out


@dataclass
class Layered:
    """Layered construction: g(k) for k = 0..qmax (equation (eq:layer_dp)) and data to rebuild it."""
    g: list
    choice: list
    layers: list   # (theta, c(theta), pattern)


def layered(sec: Section, qmax: int) -> Layered:
    layers = []
    for theta in sec.DX:
        c, pat = layer_pattern(sec, theta)
        if c >= 1:
            layers.append((theta, c, pat))
    g, choice = [0] + [INF] * qmax, [None] * (qmax + 1)
    for k in range(1, qmax + 1):
        for li, (theta, c, _) in enumerate(layers):
            val = theta + g[max(0, k - c)]
            if val < g[k]:
                g[k], choice[k] = val, li
    return Layered(g, choice, layers)


def layered_packing(sec: Section, lay: Layered, q: int) -> list:
    """The first q items of the layered construction of length g(q)."""
    seq, k = [], q
    while k > 0:
        li = lay.choice[k]; seq.append(li); k = max(0, k - lay.layers[li][1])
    out, x = [], 0
    for li in seq:
        theta, _, pat = lay.layers[li]
        for (y, z, dy, dz) in _expand(sec.W, sec.H, pat):
            dx = min(d[0] for d in sec.O if d[1] == dy and d[2] == dz and d[0] <= theta)
            out.append(PlacedItem(TYPE_ID, x, y, z, dx, dy, dz))
        x += theta
    return out[:q]


def lb_vol(sec: Section, v: int, qmax: int, Lbar: int) -> list:
    """LB^vol(q) = min{x in Sigma_inf(Delta^X): x W* H* >= q v} for q = 0..qmax (INF if greater than bar L)."""
    NX = sums(sec.DX, Lbar)
    area = sec.Wstar * sec.Hstar
    out = [0]
    for q in range(1, qmax + 1):
        need = -(-q * v // area)                                   # ceil(q v / (W* H*))
        i = int(np.searchsorted(NX, need, "left"))
        out.append(int(NX[i]) if i < len(NX) else INF)
    return out


# --------------------------------------------------------------------------------------------- guillotine construction

@dataclass
class Guillotine:
    """Optimal 3D guillotine packing counts on normal sizes: F[i, j, k] is the largest number of units that fit in
    a box NX[i] x NY[j] x NZ[k] by recursive edge-to-edge cuts along X, Y or Z, each final piece holding one unit.
    Layers and columns are particular cases."""
    NX: object
    NY: object
    NZ: object
    K: tuple                # largest normal size <= size minus cut, per axis
    Hc: tuple               # number of cut sizes in (0, size/2] (plus one), per axis
    F: object


def _cut_index(N):
    return np.searchsorted(N, N[:, None] - N[None, :], "right") - 1


def guillotine(sec: Section, Xmax: int, max_states=2e7, max_rows=2e5):
    """Guillotine counts for lengths up to Xmax, or None if the tables would be too large (then only the layered
    construction is used, which affects the upper bound but never the exactness of the results)."""
    NX, NY, NZ = sums(sec.DX, Xmax), sums(sec.DY, sec.W), sums(sec.DZ, sec.H)
    nx, ny, nz = len(NX), len(NY), len(NZ)
    if nx * ny * nz > max_states or nx * ny > max_rows:
        return None
    KX, KY, KZ = _cut_index(NX), _cut_index(NY), _cut_index(NZ)
    HX, HY, HZ = (np.searchsorted(N, N // 2, "right") for N in (NX, NY, NZ))
    F = np.zeros((nx, ny, nz), np.int32)
    for (dx, dy, dz) in sec.O:
        F |= ((NX >= dx)[:, None, None] & (NY >= dy)[None, :, None] & (NZ >= dz)[None, None, :]).astype(np.int32)
    zmask = np.arange(nz)[None, :] < HZ[:, None]
    zmask[:, 0] = False
    KZm = np.where(zmask, KZ, 0)
    for i in range(nx):
        for j in range(ny):
            v = F[i, j, :].copy()
            if HX[i] > 1:
                v = np.maximum(v, (F[1:HX[i], j, :] + F[KX[i, 1:HX[i]], j, :]).max(0))
            if HY[j] > 1:
                v = np.maximum(v, (F[i, 1:HY[j], :] + F[i, KY[j, 1:HY[j]], :]).max(0))
            while True:                                   # cuts along Z, combined until no value improves
                nv_ = np.maximum(v, np.where(zmask, v[None, :] + v[KZm], 0).max(1))
                if np.array_equal(nv_, v):
                    break
                v = nv_
            F[i, j, :] = v
    return Guillotine(NX, NY, NZ, (KX, KY, KZ), (HX, HY, HZ), F)


def guillotine_ub(G: Guillotine, q: int):
    """Smallest normal length whose guillotine count (full cross-section) reaches q, or INF."""
    ok = np.nonzero(G.F[:, -1, -1] >= q)[0]
    return int(G.NX[ok[0]]) if len(ok) else INF


def guillotine_packing(sec: Section, G: Guillotine, q: int) -> list:
    """Rebuilds the guillotine packing of length guillotine_ub(G, q) and keeps q units, those ending last along X."""
    i0 = int(np.nonzero(G.F[:, -1, -1] >= q)[0][0])
    N, (KX, KY, KZ), (HX, HY, HZ), F = (G.NX, G.NY, G.NZ), G.K, G.Hc, G.F
    out, stack = [], [(i0, len(G.NY) - 1, len(G.NZ) - 1, 0, 0, 0)]
    while stack:
        i, j, k, x0, y0, z0 = stack.pop()
        f = F[i, j, k]
        if f == 0:
            continue
        a = next((a for a in range(1, HX[i]) if F[a, j, k] + F[KX[i, a], j, k] == f), None)
        if a is not None:
            stack += [(a, j, k, x0, y0, z0), (KX[i, a], j, k, x0 + int(N[0][a]), y0, z0)]
            continue
        b = next((b for b in range(1, HY[j]) if F[i, b, k] + F[i, KY[j, b], k] == f), None)
        if b is not None:
            stack += [(i, b, k, x0, y0, z0), (i, KY[j, b], k, x0, y0 + int(N[1][b]), z0)]
            continue
        c = next((c for c in range(1, HZ[k]) if F[i, j, c] + F[i, j, KZ[k, c]] == f), None)
        if c is not None:
            stack += [(i, j, c, x0, y0, z0), (i, j, KZ[k, c], x0, y0, z0 + int(N[2][c]))]
            continue
        if f != 1:
            raise Inconsistency("guillotine table cannot be rebuilt")
        d = next(o for o in sec.O if o[0] <= N[0][i] and o[1] <= N[1][j] and o[2] <= N[2][k])
        out.append(PlacedItem(TYPE_ID, int(x0), int(y0), int(z0), *d))
    out.sort(key=lambda u: -(u.x + u.dx))
    return out[:q]


# --------------------------------------------------------------------------------------------- 0-1 model

def mim_sets(Dlen: int, D, k: int, tau: int) -> dict:
    """M(delta) of equation (eq:mim) for every extent delta in D, with threshold tau in (0, Dlen]."""
    S = sums(D, Dlen, k)
    out = {}
    for d in sorted(set(D)):
        low = S[(S < tau) & (S <= Dlen - d)]
        high = (Dlen - d - S[S <= Dlen - d - tau]) if Dlen - d - tau >= 0 else np.zeros(0, np.int64)
        out[d] = np.unique(np.concatenate([low, high]))
    return out


def best_tau(Dlen: int, D, k: int) -> int:
    """Threshold minimizing the total number of positions sum_delta |M(delta)|."""
    S = sums(D, Dlen, k)
    ts = np.arange(1, Dlen + 1)
    tot = np.zeros(len(ts), np.int64)
    for d in sorted(set(D)):
        nlow = np.searchsorted(S, np.minimum(ts - 1, Dlen - d), "right")    # sigma <= min(tau-1, Dlen-d)
        rr = Dlen - d - ts
        tot += nlow + np.where(rr >= 0, np.searchsorted(S, np.maximum(rr, 0), "right"), 0)
    return int(ts[np.argmin(tot)])


@dataclass
class ModelResult:
    status: str                 # 'empty' (Lambda empty), 'infeasible' or 'optimal'
    length: object = None       # optimal value
    items: list = None          # optimal block
    nvars: int = 0
    nrows: int = 0


@dataclass
class BuiltModel:
    """Data of model (eq:dec_obj)-(eq:dec_dom): status 'empty' (Lambda empty), 'infeasible' (no placement) or 'built'."""
    status: str
    Xbar: int = None
    A_pts: object = None        # point constraints (eq:dec_overlap), rows covered by at least two placements
    right: object = None        # p^X_k + delta^X_k
    var: object = None          # placements: orientation index, p^X, p^Y, p^Z
    d: object = None            # extents of the placements
    nnz: int = 0


def build_block_model(sec: Section, q: int, LB, UB, Lbar: int, use_mim=True, max_nnz=None) -> BuiltModel:
    """Placements K and point constraints for Lambda = {x in Sigma_q(Delta^X): LB <= x < UB, x <= bar L}."""
    hi = Lbar if UB == INF else min(int(UB) - 1, Lbar)
    S = sums(sec.DX, hi, q)
    Lam = S[S >= LB]
    if not len(Lam):
        return BuiltModel("empty")
    Xbar = int(Lam.max())
    # Every item of a block of length at most bar X has delta^X <= bar X, and the proofs of Lemmas 4.2 and 4.3 only
    # use the extents of the items of the block: both lemmas hold with O' replaced by O'(bar X).
    O = tuple(d for d in sec.O if d[0] <= Xbar)
    if not O:
        return BuiltModel("infeasible", Xbar)
    DX, DY, DZ = (sorted({d[a] for d in O}) for a in range(3))
    if Xbar < 2 * DX[0]:
        # Single layer: two items of a block of length at most bar X overlap along X (delta^X + delta^X' > bar X),
        # so their YZ projections are disjoint, and moving every item to x = 0 keeps a packing in the same length.
        PX = np.zeros(1, dtype=np.int64)
    else:
        PX = sums(DX, Xbar, q - 1)
    tY = best_tau(sec.W, DY, q - 1) if use_mim else sec.W
    tZ = best_tau(sec.H, DZ, q - 1) if use_mim else sec.H
    MY, MZ = mim_sets(sec.W, DY, q - 1, tY), mim_sets(sec.H, DZ, q - 1, tZ)
    cols = []
    for oi, (dx, dy, dz) in enumerate(O):
        px = PX[PX + dx <= Xbar]
        if len(px) and len(MY[dy]) and len(MZ[dz]):
            g = np.array(np.meshgrid(px, MY[dy], MZ[dz], indexing="ij")).reshape(3, -1).T
            cols.append(np.column_stack([np.full(len(g), oi), g]))
    if not cols:
        return BuiltModel("infeasible", Xbar)
    var = np.vstack(cols); nv = len(var)
    d = np.array(O, dtype=np.int64)[var[:, 0]]
    GX = PX[PX < Xbar]
    GY = np.unique(np.concatenate(list(MY.values())))
    GZ = np.unique(np.concatenate(list(MZ.values())))
    ix0, ix1 = np.searchsorted(GX, var[:, 1]), np.searchsorted(GX, var[:, 1] + d[:, 0])   # points in [p, p+delta)
    iy0, iy1 = np.searchsorted(GY, var[:, 2]), np.searchsorted(GY, var[:, 2] + d[:, 1])
    iz0, iz1 = np.searchsorted(GZ, var[:, 3]), np.searchsorted(GZ, var[:, 3] + d[:, 2])
    nnz = int(((ix1 - ix0) * (iy1 - iy0) * (iz1 - iz0)).sum())
    if max_nnz is not None and nnz > max_nnz:
        raise SolverIncomplete(f"model too large: {nnz} nonzeros")
    ny, nz = len(GY), len(GZ)
    rows, colidx = [], []
    for j in range(nv):
        a, b, c = np.arange(ix0[j], ix1[j]), np.arange(iy0[j], iy1[j]), np.arange(iz0[j], iz1[j])
        pts = ((a[:, None, None] * ny + b[None, :, None]) * nz + c[None, None, :]).ravel()
        rows.append(pts); colidx.append(np.full(len(pts), j))
    rows, colidx = np.concatenate(rows), np.concatenate(colidx)
    uniq, inv, cnt = np.unique(rows, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= 2                     # a point covered by a single placement gives a redundant row
    _, rinv = np.unique(inv[keep], return_inverse=True)
    rows, colidx = rinv, colidx[keep]
    nrows = int(rows.max()) + 1 if len(rows) else 0
    right = (var[:, 1] + d[:, 0]).astype(np.int64)            # p^X_k + delta^X_k
    from scipy.sparse import csr_matrix
    A_pts = csr_matrix((np.ones(len(rows)), (rows, colidx)), shape=(nrows, nv))
    return BuiltModel("built", Xbar, A_pts, right, var, d, nnz)


def solve_block_model(sec: Section, q: int, LB, UB, Lbar: int, solver="gurobi", threads=1, time_limit=None,
                      use_mim=True, max_nnz=None) -> ModelResult:
    """Builds and solves model (eq:dec_obj)-(eq:dec_dom) for
    Lambda = {x in Sigma_q(Delta^X): LB <= x < UB, x <= bar L}."""
    bm = build_block_model(sec, q, LB, UB, Lbar, use_mim, max_nnz)
    if bm.status != "built":
        return ModelResult(bm.status)
    nv, nrows = len(bm.var), bm.A_pts.shape[0]
    status, ell, chosen = _solve(bm.A_pts, bm.right, q, LB, bm.Xbar, solver, threads, time_limit)
    if status == "infeasible":
        return ModelResult("infeasible", nvars=nv, nrows=nrows)
    var, d = bm.var, bm.d
    items = [PlacedItem(TYPE_ID, int(var[j, 1]), int(var[j, 2]), int(var[j, 3]), *map(int, d[j])) for j in chosen]
    return ModelResult("optimal", ell, items, nv, nrows)


def _solve(A_pts, right, q, LB, Xbar, solver, threads, time_limit):
    """min ell s.t. sum xi = q, A_pts xi <= 1, right_k xi_k <= ell, LB <= ell <= Xbar, xi binary, ell integer."""
    nv = len(right)
    if solver == "gurobi":
        import gurobipy as gp
        from gurobipy import GRB
        m = gp.Model()
        m.Params.OutputFlag = 0
        m.Params.Threads = threads
        m.Params.MIPGap = 0.0
        m.Params.MIPGapAbs = 0.5            # ell is integer: a gap below 1 proves optimality
        m.Params.DualReductions = 0         # distinguishes infeasible from unbounded
        if time_limit is not None:
            m.Params.TimeLimit = time_limit
        xi = m.addMVar(nv, vtype=GRB.BINARY)
        ell = m.addVar(lb=LB, ub=Xbar, vtype=GRB.INTEGER)
        m.addConstr(xi.sum() == q)
        if A_pts.shape[0]:
            m.addConstr(A_pts @ xi <= 1)
        import scipy.sparse as sp
        m.addConstr(sp.diags(right.astype(float)) @ xi - ell <= 0)
        m.setObjective(ell, GRB.MINIMIZE)
        m.optimize()
        if m.Status == GRB.INFEASIBLE:
            return "infeasible", None, None
        if m.Status != GRB.OPTIMAL:
            raise SolverIncomplete(f"Gurobi status {m.Status}")
        return "optimal", int(round(ell.X)), [int(j) for j in np.nonzero(xi.X > 0.5)[0]]
    if solver == "highs":
        from scipy.optimize import Bounds, LinearConstraint, milp
        import scipy.sparse as sp
        n = nv + 1
        cons = [LinearConstraint(sp.csr_matrix(np.r_[np.ones(nv), 0.0][None, :]), q, q),
                LinearConstraint(sp.hstack([sp.diags(right.astype(float)), -np.ones((nv, 1))]).tocsr(), -np.inf, 0)]
        if A_pts.shape[0]:
            cons.append(LinearConstraint(sp.hstack([A_pts, sp.csr_matrix((A_pts.shape[0], 1))]).tocsr(), -np.inf, 1))
        opts = {"mip_rel_gap": 0.0}
        if time_limit is not None:
            opts["time_limit"] = time_limit
        r = milp(np.r_[np.zeros(nv), 1.0], constraints=cons, integrality=np.ones(n),
                 bounds=Bounds(np.r_[np.zeros(nv), LB], np.r_[np.ones(nv), Xbar]), options=opts)
        if r.status == 2:
            return "infeasible", None, None
        if r.status != 0:
            raise SolverIncomplete(f"HiGHS status {r.status}: {r.message}")
        return "optimal", int(round(r.x[-1])), [int(j) for j in np.nonzero(r.x[:nv] > 0.5)[0]]
    raise ValueError(f"unknown solver {solver}")


@dataclass
class Decision:
    """Whether q items fit in length bar X = max Lambda: status 'fits' (items: q placements), 'no' or 'empty'."""
    status: str
    items: list = None
    nvars: int = 0
    by: str = ""                # 'build', 'lp' (dual bound of the linear relaxation) or 'mip'


def decide_block(sec: Section, q: int, LB, UB, Lbar: int, solver="gurobi", threads=1, time_limit=None,
                 use_mim=True, max_nnz=None, use_lp=True) -> Decision:
    """Decides whether q items fit in length bar X = max{x in Sigma_q(Delta^X): LB <= x < UB, x <= bar L}.

    'empty': Lambda is empty. 'no': no packing of q items in length bar X, proved by the model having no placement,
    by a dual bound of the linear relaxation below q, or by the solver. 'fits': q placements of the model, those
    with the smallest right ends among the placements of a solution with at least q items (not yet validated)."""
    bm = build_block_model(sec, q, LB, UB, Lbar, use_mim, max_nnz)
    if bm.status == "empty":
        return Decision("empty", by="build")
    if bm.status == "infeasible":
        return Decision("no", by="build")
    nv = len(bm.var)
    if use_lp and bm.A_pts.shape[0]:
        bound = _lp_upper_bound(bm.A_pts, solver, threads)
        if bound is not None and bound < q - 1e-6:
            return Decision("no", nvars=nv, by="lp")
    status, chosen = _decide(bm.A_pts, nv, q, solver, threads, time_limit)
    if status == "no":
        return Decision("no", nvars=nv, by="mip")
    chosen = sorted(set(int(j) for j in chosen), key=lambda j: (int(bm.right[j]), j))
    if len(chosen) < q:
        raise SolverIncomplete(f"solver reported {q} items but returned {len(chosen)} placements")
    chosen = chosen[:q]
    var, d = bm.var, bm.d
    items = [PlacedItem(TYPE_ID, int(var[j, 1]), int(var[j, 2]), int(var[j, 3]), *map(int, d[j])) for j in chosen]
    return Decision("fits", items, nv, "mip")


def _dual_bound(A, pi_raw):
    """Upper bound on max sum xi s.t. A xi <= 1, 0 <= xi <= 1 from any duals: pi >= 0, mu = max(0, 1 - A^T pi)."""
    best = INF
    for sign in (1.0, -1.0):                           # independent of the sign convention of the duals
        pi = np.maximum(sign * np.asarray(pi_raw, dtype=float), 0.0)
        mu = np.maximum(1.0 - A.T @ pi, 0.0)
        best = min(best, float(pi.sum() + mu.sum()))
    return best


def _lp_upper_bound(A_pts, solver, threads):
    """Valid upper bound on the number of items (linear relaxation, barrier without crossover), or None."""
    A = A_pts.tocsr()
    nv = A.shape[1]
    if solver == "gurobi":
        import gurobipy as gp
        from gurobipy import GRB
        m = gp.Model()
        m.Params.OutputFlag = 0
        m.Params.Threads = threads
        m.Params.Method = 2
        m.Params.Crossover = 0
        xi = m.addMVar(nv, lb=0.0, ub=1.0)
        con = m.addConstr(A @ xi <= 1)
        m.setObjective(xi.sum(), GRB.MAXIMIZE)
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            return None
        return _dual_bound(A, con.Pi)
    if solver == "highs":
        from scipy.optimize import linprog
        r = linprog(-np.ones(nv), A_ub=A, b_ub=np.ones(A.shape[0]), bounds=(0, 1), method="highs")
        if r.status != 0:
            return None
        return _dual_bound(A, r.ineqlin.marginals)
    raise ValueError(f"unknown solver {solver}")


def _decide(A_pts, nv, q, solver, threads, time_limit):
    """max sum xi s.t. A_pts xi <= 1, xi binary, stopped as soon as q items or a bound below q are reached.
    Returns ('fits', placements of a solution with at least q items) or ('no', None)."""
    if A_pts.shape[0] == 0:                            # no two placements overlap
        return ("fits", list(range(nv))) if nv >= q else ("no", None)
    if solver == "gurobi":
        import gurobipy as gp
        from gurobipy import GRB
        m = gp.Model()
        m.Params.OutputFlag = 0
        m.Params.Threads = threads
        m.Params.MIPGap = 0.0
        m.Params.MIPGapAbs = 0.5            # integer objective: a gap below 1 proves optimality
        m.Params.Method = 2                 # barrier at the root: the point relaxations are highly degenerate
        m.Params.Crossover = 0
        m.Params.BestObjStop = q
        m.Params.BestBdStop = q - 0.5
        if time_limit is not None:
            m.Params.TimeLimit = time_limit
        xi = m.addMVar(nv, vtype=GRB.BINARY)
        m.addConstr(A_pts @ xi <= 1)
        m.setObjective(xi.sum(), GRB.MAXIMIZE)
        m.optimize()
        if m.SolCount > 0 and m.ObjVal >= q - 0.5:
            return "fits", [int(j) for j in np.nonzero(xi.X > 0.5)[0]]
        if m.Status in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT) and m.ObjBound < q - 0.5 + 1e-9:
            return "no", None
        raise SolverIncomplete(f"Gurobi status {m.Status}")
    if solver == "highs":
        from scipy.optimize import Bounds, LinearConstraint, milp
        opts = {"mip_rel_gap": 0.0}
        if time_limit is not None:
            opts["time_limit"] = time_limit
        r = milp(-np.ones(nv), constraints=[LinearConstraint(A_pts, -np.inf, 1)], integrality=np.ones(nv),
                 bounds=Bounds(np.zeros(nv), np.ones(nv)), options=opts)
        if r.x is not None and -r.fun >= q - 0.5:
            return "fits", [int(j) for j in np.nonzero(r.x > 0.5)[0]]
        if r.status == 0:
            return "no", None
        raise SolverIncomplete(f"HiGHS status {r.status}: {r.message}")
    raise ValueError(f"unknown solver {solver}")


# --------------------------------------------------------------------------------------------- compaction

def compact(items: list, axis: int) -> list:
    """Moves the items, in nondecreasing order of their coordinate along `axis`, as far as possible towards
    the origin (as in the proof of Lemma 4.2). The result is again a packing."""
    coord = ("x", "y", "z")[axis]
    ext = ("dx", "dy", "dz")[axis]
    others = [(("x", "dx"), ("y", "dy"), ("z", "dz"))[a] for a in range(3) if a != axis]
    done = []
    for it in sorted(items, key=lambda u: getattr(u, coord)):
        new = 0
        for j in done:
            if all(getattr(it, c) < getattr(j, c) + getattr(j, e) and getattr(j, c) < getattr(it, c) + getattr(it, e)
                   for c, e in others):
                new = max(new, getattr(j, coord) + getattr(j, ext))
        done.append(dataclasses.replace(it, **{coord: new}))
    return done


def concatenate(items1: list, items2: list, shift: int) -> list:
    """Block made of two blocks placed one after the other along X, the second one shifted by `shift`."""
    return list(items1) + [dataclasses.replace(u, x=u.x + shift) for u in items2]


# --------------------------------------------------------------------------------------------- Algorithm 1

@dataclass
class BlockResult:
    lam: object                  # lambda_s(q, W, H): integer, or INF (greater than bar L); for an interval, the upper
                                 # bound lambda^+, that is, the length of the packing `items` (INF if none is known)
    items: list = None           # optimal block, or for an interval a packing of length lam; None if lam is INF or
                                 # for a value taken from an earlier run whose block was not kept (method "seeded...")
    method: str = ""
    seconds: float = 0.0
    nvars: int = 0
    lo: object = None            # None if lam is exact; otherwise a proven lower bound lambda^- < lam

    @property
    def lower(self):
        """The exact value, or the lower bound lambda^- of an interval."""
        return self.lam if self.lo is None else self.lo


def _certify(t: SKU, res: BlockResult, q: int, W: int, H: int):
    """Validates the block and checks that its occupied length equals lam (the exact value, or the upper bound of an
    interval). Values of an earlier run without their block are not checked again (they were checked then)."""
    if res.lam == INF or (res.items is None and "seeded" in res.method):
        return
    occ = validate_block(t, res.items, q, int(res.lam), W, H)
    if occ != res.lam:
        raise Inconsistency(f"q={q}, W={W}, H={H}: block of length {occ} but lambda = {res.lam}")


def _interval(sec: Section, q: int, LB, UB, Lbar: int, items, method: str) -> BlockResult:
    """Result for a block whose model is not solved, given LB <= lambda_s(q, W, H) and a packing of length UB (`items`,
    None if UB is INF or the packing is not available). If Lambda = {x in Sigma_q(Delta^X): LB <= x < UB,
    x <= bar L} is empty, lambda = UB, or lambda > bar L if UB is INF (Proposition 4.3); otherwise lambda lies in
    [min Lambda, UB], because lambda belongs to Sigma_q(Delta^X) (Lemma 4.2)."""
    hi = Lbar if UB == INF else min(int(UB) - 1, Lbar)
    S = sums(sec.DX, hi, q)
    Lam = S[S >= LB]
    if not len(Lam):
        return BlockResult(UB, items, method + ":empty")
    return BlockResult(UB, items, method, lo=int(Lam.min()))


def _seeded(sec: Section, q: int, LB, UB, Lbar: int, s: BlockResult, construct) -> BlockResult:
    """A value of an earlier run (exact, or an interval [s.lo, s.lam]) combined with the current bounds LB and UB (a
    packing of length UB is built by `construct`)."""
    if s.lam != INF and s.lam < LB:
        raise Inconsistency(f"q={q}, W={sec.W}, H={sec.H}: value {s.lam} of an earlier run below LB = {LB}")
    if s.lo is None:
        if UB != INF and s.lam > UB:
            raise Inconsistency(f"q={q}, W={sec.W}, H={sec.H}: value {s.lam} of an earlier run above UB = {UB}")
        return BlockResult(s.lam, s.items, "seeded:" + s.method)
    lo = max(s.lo, LB)
    hi, items = (UB, construct()) if UB != INF and (s.lam == INF or UB <= s.lam) else (s.lam, s.items)
    if hi != INF and lo > hi:
        raise Inconsistency(f"q={q}, W={sec.W}, H={sec.H}: interval [{lo}, {hi}] of an earlier run is empty")
    return _interval(sec, q, lo, hi, Lbar, items, "seeded:" + s.method)


def algorithm1(item_type, qbar: int, sections, Lbar: int, solver="gurobi", threads=1, time_limit=None,
               use_bounds=True, use_mim=True, use_cache=True, log=None, max_nnz=None, use_guillotine=True,
               use_concat=True, use_lp=True, mode="exact", max_failures=1, seeds=None, type_time_limit=None) -> dict:
    """Algorithm 1: lambda_s(q, W, H) and an optimal block for q = 1..qbar and every cross-section (W, H).

    Returns {(W, H): [None, BlockResult(q=1), ..., BlockResult(q=qbar)]}. The flags disable the bounds,
    the meet-in-the-middle reduction, the reuse of equivalent cross-sections, the guillotine construction, the
    concatenation of optimal blocks or the linear relaxation before the decision model (used only for testing).

    mode = "exact": every value is exact. If an exception interrupts the computation (for example SolverIncomplete), it
    is re-raised with two attributes: `partial`, {(W, H): [BlockResult(q=1), ..., BlockResult(q=k)]} with the block
    lengths already computed, and `case`, dict(W, H, q, LB, UB) of the block being computed (None if the failure
    happened outside a block).

    mode = "tolerant": when the model of a block cannot be solved (SolverIncomplete, MemoryError, GurobiError), the
    block gets an interval (BlockResult with lo set; see _interval) and the computation goes on; after max_failures
    such blocks in a cross-section, its remaining blocks are computed without models. mode = "bounds": no model is
    solved; a block whose bounds differ gets an interval (or an exact value if Lambda is empty). In both modes the
    lower bound of an interval is used wherever an exact value would be used as a lower bound, and only known packings
    are used as upper bounds. `seeds`, {(W, H): {q: BlockResult}}, gives values of an earlier run (exact or intervals,
    possibly without their blocks), used instead of computing those blocks; a seeded interval counts as a failure.

    type_time_limit (mode "tolerant" only): seconds after the start of the item type; once they have elapsed, no further
    block model is started for it, and its remaining blocks are computed without models (method "budget:...")."""
    state = dict(out={}, W=None, H=None, res=None, q=0, LB=None, UB=None)
    try:
        return _algorithm1(item_type, qbar, sections, Lbar, solver, threads, time_limit, use_bounds, use_mim,
                           use_cache, log, max_nnz, use_guillotine, use_concat, use_lp, state, mode, max_failures,
                           seeds or {}, type_time_limit)
    except BaseException as e:
        out = state["out"]
        e.partial = {s: r[1:] for s, r in out.items()}
        if state["q"] > 0 and (state["W"], state["H"]) not in out:
            e.partial[(state["W"], state["H"])] = state["res"][1:state["q"]]
        e.case = None if state["q"] == 0 else {k: state[k] for k in ("W", "H", "q", "LB", "UB")}
        raise


def _algorithm1(item_type, qbar, sections, Lbar, solver, threads, time_limit, use_bounds, use_mim, use_cache, log,
                max_nnz, use_guillotine, use_concat, use_lp, state, mode, max_failures, seeds, type_time_limit) -> dict:
    if mode not in ("exact", "tolerant", "bounds"):
        raise ValueError(f"unknown mode {mode}")
    if type_time_limit is not None and mode != "tolerant":
        raise ValueError("type_time_limit needs the mode tolerant")
    t_type = time.time()
    if mode != "exact" and not use_bounds:
        raise ValueError(f"mode {mode} needs the bounds")
    l, w, h, rot = item_type
    t = SKU(TYPE_ID, l, w, h, d=qbar, n=qbar, rot=rot)
    v = l * w * h
    out, done, cache = state["out"], [], {}
    for (W, H) in sorted(set(sections), key=lambda s: (-s[0] * s[1], -s[0], -s[1])):
        sec = section(l, w, h, rot, W, H)
        res = [None] + [BlockResult(INF, method="no_orientation") for _ in range(qbar)]
        state.update(W=W, H=H, res=res, q=0, LB=None, UB=None)
        if sec is not None and use_cache and sec.key in cache:
            src = cache[sec.key]
            for q in range(1, qbar + 1):
                r = src[q]
                if r.items is None:
                    res[q] = BlockResult(r.lam, None, "equivalent" if r.lam == INF else "equivalent:seeded", lo=r.lo)
                else:
                    res[q] = BlockResult(r.lam, compact(compact(r.items, 1), 2), "equivalent", lo=r.lo)
                _certify(t, res[q], q, W, H)
        elif sec is not None:
            seed = seeds.get((W, H), {})
            failures = 0
            lay = layered(sec, qbar) if use_bounds else None
            lbv = lb_vol(sec, v, qbar, Lbar) if use_bounds else None
            G, G_tried = None, not use_guillotine
            for q in range(1, qbar + 1):
                t0 = time.time()
                state.update(q=q, LB=None, UB=None)
                src = ""
                if use_bounds:
                    LB = max([lbv[q], res[q - 1].lower if q > 1 else 0] +
                             [out[s][q].lower for s in done if s[0] >= W and s[1] >= H])
                    if LB > Lbar:
                        for k in range(q, qbar + 1):
                            res[k] = BlockResult(INF, method="LB>Lbar")
                        break
                    UB = lay.g[q] if lay.g[q] <= Lbar else INF
                    construct, src = (lambda q=q: layered_packing(sec, lay, q)), "layers"
                    if LB < UB and not G_tried:       # the guillotine tables are built only when the layers do not suffice
                        G_tried = True
                        G = guillotine(sec, lay.g[qbar] if lay.g[qbar] <= Lbar else Lbar)
                    if LB < UB and G is not None and guillotine_ub(G, q) < UB:
                        UB = guillotine_ub(G, q)
                        construct, src = (lambda q=q: guillotine_packing(sec, G, q)), "guillotine"
                    if LB < UB and use_concat:
                        # known blocks of q1 and q - q1 items (both already computed) one after the other along X
                        c, q1 = min(((res[k].lam + res[q - k].lam, k) for k in range(1, q // 2 + 1)
                                     if res[k].items is not None and res[q - k].items is not None), default=(INF, None))
                        if c < UB and c <= Lbar:
                            UB = c
                            construct = lambda q=q, q1=q1: concatenate(res[q1].items, res[q - q1].items, res[q1].lam)
                            src = "concat"
                else:
                    LB, UB = 0, INF
                state.update(LB=LB, UB=UB)
                if q in seed:
                    r = _seeded(sec, q, LB, UB, Lbar, seed[q], construct)
                    failures += r.lo is not None
                elif use_bounds and LB == UB:
                    r = BlockResult(UB, construct(), "bounds:" + src)
                elif mode == "bounds" or (mode == "tolerant" and failures >= max_failures):
                    r = _interval(sec, q, LB, UB, Lbar, construct() if UB != INF else None, "nomodel:" + src)
                elif type_time_limit is not None and time.time() - t_type >= type_time_limit:
                    r = _interval(sec, q, LB, UB, Lbar, construct() if UB != INF else None, "budget:" + src)
                else:
                    # Decision version of the block model: does a packing of q items fit in bar X = max Lambda? If
                    # not, lambda = UB (Proposition 4.3); if so, the validated block gives a new UB, and the next
                    # bar X is the largest length of Lambda below it.
                    best, nv, steps = None, 0, []
                    try:
                        while True:
                            dr = decide_block(sec, q, LB, UB, Lbar, solver, threads, time_limit, use_mim, max_nnz,
                                              use_lp)
                            nv = max(nv, dr.nvars)
                            if dr.status != "fits":
                                steps.append(dr.status + ("-" + dr.by if dr.status == "no" else ""))
                                break
                            occ = validate_block(t, dr.items, q, int(UB) if UB != INF else Lbar, W, H)
                            if occ < LB or (UB != INF and occ >= UB):
                                raise Inconsistency(f"q={q}, W={W}, H={H}: block of length {occ} with LB = {LB}, "
                                                    f"UB = {UB}")
                            UB, best = occ, dr.items
                            state.update(UB=UB)
                            steps.append("fits")
                    except FAILURES as e:
                        if mode != "tolerant":
                            raise
                        failures += 1
                        items = best if best is not None else (construct() if UB != INF else None)
                        r = _interval(sec, q, LB, UB, Lbar, items,
                                      "failed:" + type(e).__name__ + ("" if best is not None else ":" + src))
                        r.nvars = nv
                    else:
                        tag = "model:" + "/".join(steps)
                        if best is not None:
                            r = BlockResult(UB, best, tag, nvars=nv)
                        elif UB != INF:
                            r = BlockResult(UB, construct(), tag + ":" + src, nvars=nv)
                        else:
                            r = BlockResult(INF, None, tag, nvars=nv)
                r.seconds = time.time() - t0
                _certify(t, r, q, W, H)
                if use_bounds and r.lam != INF and r.lam < LB:
                    raise Inconsistency(f"q={q}, W={W}, H={H}: lambda = {r.lam} < LB = {LB}")
                res[q] = r
                if log is not None:
                    log(dict(type=item_type, W=W, H=H, q=q, lam=r.lam, lo=r.lo, method=r.method,
                             seconds=round(r.seconds, 3), nvars=r.nvars))
                if use_bounds and r.lam == INF and r.lo is None:
                    for k in range(q + 1, qbar + 1):
                        res[k] = BlockResult(INF, method="monotone")
                    break
            if use_cache:
                cache[sec.key] = res
        out[(W, H)] = res
        done.append((W, H))
    return out


def block_lengths(results: dict, bin_types, qbar: int) -> dict:
    """X*_{s,q,t} of equation (eq:block_length) from the output of Algorithm 1: {(q, t.id): value or INF}."""
    X = {}
    for tb in bin_types:
        res = results[(tb.W, tb.H)]
        for q in range(1, qbar + 1):
            lam = res[q].lam
            X[(q, tb.id)] = lam if lam <= tb.L else INF
    return X
