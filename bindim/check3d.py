"""Three-dimensional check of bins of a solution built with the upper block lengths (Section 2 of the working document
on the heuristics).

For a group (s, q) in a bin of type t, X^+_{s,q,t} is the length of a known packing of q items in the cross-section
W_t x H_t: lambda^+_s(q, W, H), made nondecreasing in q by the smallest value over q' >= q, so that it may come from a
packing of q* > q items from which q* - q items are removed. The packings were not stored, so the check finds again,
for each group, a packing of q items of length at most lambda^+ = X^+, trying in this order

  1. the layered construction of Algorithm 1;
  2. the guillotine construction of Algorithm 1;
  3. the concatenation of packings of q1 and q - q1 items, found in the same way, whose values lambda^+ add up to at
     most lambda^+(q);
  4. the decision model of Algorithm 1 for q items and the largest length of Sigma_q(Delta^X) not above lambda^+(q);
  5. the same model for q* items and length lambda^+(q), where q* is the largest q' with lambda^+(q') = lambda^+(q),
     keeping q of the items of its packing.

Every packing is validated in [0, lambda^+] x W x H; the groups of the bin are placed side by side in slots of
length X^+, whose sum does not exceed L_t, and the bin is validated as a solution of the instance formed by its groups.
If a decision model proves that no packing exists, the recorded lambda^+ is wrong and Inconsistency is raised. If no
step finds a packing within the limits of the models, the bin is reported as not reproduced; no bin is skipped.
"""
import math
import random
import time

from .block import (Inconsistency, SolverIncomplete, concatenate, decide_block, guillotine,
                    guillotine_packing, guillotine_ub, layered, layered_packing, section, sums)
from .data import SKU, Instance, PackedBin, PlacedItem
from .lengths import UPPER
from .validate import validate_block, validate_solution

try:
    from gurobipy import GurobiError
except ImportError:                                           # pragma: no cover
    class GurobiError(Exception):
        pass

ROUTES = ("layers", "guillotine", "concat", "decision", "qstar")
LIMITS = (SolverIncomplete, MemoryError, GurobiError)


class Reproducer:
    """Finds packings of q items of length at most lambda^+_s(q, W, H) for the item types of an instance, with a memo
    shared by all the bins checked. routes: the steps allowed (all of ROUTES by default; fewer only for testing)."""

    def __init__(self, inst, lengths, solver="gurobi", threads=1, time_limit=3600.0, max_nnz=5e7, routes=ROUTES):
        if any(r not in ROUTES for r in routes):
            raise ValueError(f"unknown route in {routes}")
        self.inst, self.lengths, self.routes = inst, lengths, tuple(routes)
        self.solver, self.threads, self.time_limit, self.max_nnz = solver, threads, time_limit, max_nnz
        self.Lbar = max(t.L for t in inst.bin_types)
        self.qmax = {}
        for s in inst.skus:
            self.qmax[s.item_type] = max(self.qmax.get(s.item_type, 0), s.nbar)
        self.memo, self._sec, self._lay, self._gui = {}, {}, {}, {}

    def lam(self, it, wh, q):
        return self.lengths.lam(it, wh, q, UPPER)

    def sec(self, it, wh):
        if (it, wh) not in self._sec:
            self._sec[(it, wh)] = section(*it, *wh)
        return self._sec[(it, wh)]

    def _layered(self, it, wh, q):
        lay = self._lay.get((it, wh))
        if lay is None or len(lay.g) <= q:
            lay = layered(self.sec(it, wh), max(q, self.qmax[it]))
            self._lay[(it, wh)] = lay
        return lay

    def _gtable(self, it, wh, Xmax):
        key = (it, wh, Xmax)
        if key not in self._gui:
            self._gui[key] = guillotine(self.sec(it, wh), Xmax)
        return self._gui[key]

    def packing(self, it, wh, q):
        """(items, route) with q items of the item type (identifier TYPE_ID) packed in [0, lambda^+(q)] x W x H, or
        None if no route finds one within the limits."""
        key = (it, wh, q)
        if key in self.memo:
            return self.memo[key]
        X = self.lam(it, wh, q)
        if X == math.inf:
            raise ValueError(f"no known packing of {q} items of {it} in {wh}")
        sec = self.sec(it, wh)
        found = None
        for route in self.routes:
            try:
                items = getattr(self, "_" + route)(it, wh, q, X, sec)
            except LIMITS:
                items = None
            if items is not None:
                found = (items, route)
                break
        self.memo[key] = found
        return found

    def _layers(self, it, wh, q, X, sec):
        lay = self._layered(it, wh, q)
        return layered_packing(sec, lay, q) if lay.g[q] <= X else None

    def _guillotine(self, it, wh, q, X, sec):
        top = self.lam(it, wh, self.qmax[it])                     # one table for all the q of the item type
        G = self._gtable(it, wh, min(top, self.Lbar) if top != math.inf else self.Lbar)
        if G is None:                                             # too large: a table up to X only
            G = self._gtable(it, wh, X)
        return guillotine_packing(sec, G, q) if G is not None and guillotine_ub(G, q) <= X else None

    def _concat(self, it, wh, q, X, sec):
        splits = sorted((self.lam(it, wh, a) + self.lam(it, wh, q - a), a) for a in range(1, q // 2 + 1))
        for total, a in splits:
            if total > X:
                break
            p1, p2 = self.packing(it, wh, a), self.packing(it, wh, q - a)
            if p1 is not None and p2 is not None:
                return concatenate(p1[0], p2[0], self.lam(it, wh, a))
        return None

    def _decide(self, sec, k, X):
        Xk = int(sums(sec.DX, X, k).max())
        d = decide_block(sec, k, Xk, X + 1, self.Lbar, self.solver, self.threads, self.time_limit,
                         max_nnz=self.max_nnz)
        if d.status != "fits":
            raise Inconsistency(f"no packing of {k} items of length at most {X} in {sec.W} x {sec.H} "
                                f"(decision: {d.status}, by {d.by}), although lambda^+ = {X} was recorded")
        return d.items

    def _decision(self, it, wh, q, X, sec):
        return self._decide(sec, q, X)

    def _qstar(self, it, wh, q, X, sec):
        qs = q
        while qs < self.qmax[it] and self.lam(it, wh, qs + 1) == X:
            qs += 1
        if qs == q:
            return None
        return sorted(self._decide(sec, qs, X), key=lambda u: (u.x + u.dx, u.x, u.y, u.z))[:q]


def sample_bins(sol, k, seed, name):
    """Indices of the k bins of `sol` checked (all if it has fewer), drawn as in the earlier check of
    run_heuristics.check3d: random.Random(f"{seed}:{name}").sample."""
    return random.Random(f"{seed}:{name}").sample(range(len(sol.bins)), min(k, len(sol.bins)))


def check_bin(rep, sol, j):
    """Checks the bin j of `sol` (Solution1D with the upper block lengths). Returns a dict: index, type, groups,
    status ('checked' or 'not reproduced'), routes (one per group, '-' if not found) and seconds."""
    t0 = time.time()
    tid, groups = sol.bins[j]
    t = next(b for b in rep.inst.bin_types if b.id == tid)
    skus = {s.id: s for s in rep.inst.skus}
    items, x0, routes, ok = [], 0, [], True
    for sid, q in groups:
        s = skus[sid]
        Xp = rep.lengths.X(s, q, t, UPPER)
        if Xp == math.inf:
            raise Inconsistency(f"group ({sid}, {q}) does not fit in bin type {tid}")
        found = rep.packing(s.item_type, (t.W, t.H), q)
        if found is None:
            routes.append("-")
            ok = False
            continue
        block = [PlacedItem(sid, u.x, u.y, u.z, u.dx, u.dy, u.dz) for u in found[0]]
        validate_block(s, block, q, Xp, t.W, t.H)
        items += [PlacedItem(sid, u.x + x0, u.y, u.z, u.dx, u.dy, u.dz) for u in block]
        x0 += Xp
        routes.append(found[1])
    if ok:
        if x0 > t.L:
            raise Inconsistency(f"bin {j}: the groups need {x0} > L = {t.L}")
        count = {}
        for sid, q in groups:
            count[sid] = count.get(sid, 0) + q
        sub = Instance(skus=tuple(SKU(sid, skus[sid].l, skus[sid].w, skus[sid].h, d=c, n=skus[sid].n,
                                      rot=skus[sid].rot) for sid, c in sorted(count.items())),
                       bin_types=rep.inst.bin_types, m=rep.inst.m)
        validate_solution(sub, [PackedBin(tid, items)])
    return dict(bin=j, type=tid, groups=";".join(f"{sid}:{q}" for sid, q in groups),
                status="checked" if ok else "not reproduced", routes=";".join(routes),
                seconds=round(time.time() - t0, 3))
