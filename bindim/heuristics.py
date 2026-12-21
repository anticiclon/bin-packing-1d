"""Constructive heuristics (Section 3 of the working document on the heuristics).

The items of each SKU are placed in bins one group at a time, and the size of each group is chosen when it is
placed. A SKU s with r_s > 0 items still to be placed is taken in one of three orders (input, decreasing,
interleaved). A group of it goes to an eligible open bin chosen by a placement rule (next fit, first fit, best fit),
with the largest size q <= min(r_s, bar n_s) such that X^+_{s,q,t} fits in the residual length of the bin, or, if no
open bin is eligible, to a new bin whose type t and group size q are chosen together by an opening rule (cheapest,
largest, densest, priced). Finally the type of every bin is reduced to the cheapest one that holds its groups. All lengths are
the upper block lengths X^+.

An open bin j of type t_j and residual length R_j is eligible for SKU s if it holds fewer than m groups and no group
of SKU s, and if X^+_{s,1,t_j} <= R_j. Orders: input (SKUs in input order, each one taken until all its items are
placed); decreasing (SKUs by decreasing relative length rho_s = min_t X^+_{s,1,t}/L_t, ties by input order, each one
taken until all its items are placed); interleaved (the SKUs of the decreasing order taken in rounds, one group per
SKU and round). Placement rules: next fit (the most recently opened bin, if eligible), first fit (the eligible bin
opened earliest), best fit (the eligible bin with the smallest residual length, ties by the bin opened earliest).
Opening rules: among the pairs (t, q) with 1 <= q <= min(r_s, bar n_s) and t in T^+_{s,q}, the one that minimizes
V_t/q (cheapest), V_t X^+_{s,q,t}/(L_t q) (densest) or V_t (alpha_t X^+_{s,q,t}/L_t + (1 - alpha_t)/m)/q (priced,
with the weights alpha_t of the lower bound), ties by the larger q and then by the smaller index of the type, in
exact rational arithmetic; or the type of largest volume in T^+_{s,1} (ties by the smaller index) with the largest
group that fits in it (largest).

First fit and best fit use, for every bin type, a structure over its open bins (Section 3.2): for first fit a binary
tree over the bins in opening order with the largest residual length in every node; for best fit a binary tree over
the residual lengths 0..L_t that marks the values held by some open bin, with the bins of each value in a heap
ordered by opening. Bins that hold m groups leave the structures. The pair chosen by an opening rule depends on the
SKU only through its item type and c = min(r_s, bar n_s); it is computed beforehand for every item type and every c.
"""
import heapq
import math
from fractions import Fraction

import numpy as np

from .lengths import BIG, UPPER, XView
from .milp1d import Solution1D, check_1d

ORDERS = ("input", "decreasing", "interleaved")
RULES = ("next_fit", "first_fit", "best_fit")
OPENINGS = ("cheapest", "largest", "densest", "priced")
HEURISTICS = tuple((o, r, p) for o in ORDERS for r in RULES for p in OPENINGS)
_INFX = 10 ** 12               # X^+ = INF in the final reduction (sums of at most m such values do not overflow)
_BIGI = int(BIG)
_NEAR = 1e-9                   # relative difference below which the priced rule compares in rational arithmetic


class _MaxTree:
    """Array of integers with appendable positions and leftmost search: find(start, x) returns the smallest position
    p >= start whose value is at least x, or -1. Unused positions hold `fill`, which must be below every x."""
    __slots__ = ("cap", "n", "t", "fill")

    def __init__(self, size=0, fill=-1):
        c = 1
        while c < size:
            c *= 2
        self.cap, self.n, self.fill, self.t = c, size, fill, [fill] * (2 * c)

    def set(self, p, v):
        t = self.t
        i = p + self.cap
        t[i] = v
        i >>= 1
        while i:
            a, b = t[2 * i], t[2 * i + 1]
            m = a if a > b else b
            if t[i] == m:
                break
            t[i] = m
            i >>= 1

    def append(self, v):
        if self.n == self.cap:
            old, c = self.t, self.cap
            t = [self.fill] * (4 * c)
            t[2 * c:3 * c] = old[c:2 * c]
            for i in range(2 * c - 1, 0, -1):
                a, b = t[2 * i], t[2 * i + 1]
                t[i] = a if a > b else b
            self.t, self.cap = t, 2 * c
        self.n += 1
        self.set(self.n - 1, v)

    def find(self, start, x):
        if start >= self.cap:
            return -1
        t, cap = self.t, self.cap
        i = start + cap
        while True:
            if t[i] >= x:
                while i < cap:
                    i <<= 1
                    if t[i] < x:
                        i += 1
                return i - cap
            while i & 1:
                i >>= 1
            if i == 0:
                return -1
            i += 1


class Prepared:
    """Data shared by the heuristics: upper block lengths of single items, relative lengths and orders of the SKUs,
    and the pairs (type, group size) of the opening rules. `alpha`, the weights of the bin types in the order of
    inst.bin_types, is needed only by the priced rule."""

    def __init__(self, inst, lengths, alpha=None):
        self.inst, self.lengths = inst, lengths
        types = inst.bin_types
        nT = len(types)
        self.L = [t.L for t in types]
        self.V = [t.V for t in types]
        self.A = [t.V // t.L for t in types]                       # W * H, so that V_t X / L_t = A_t X
        if any(a * t.L != t.V for a, t in zip(self.A, types)):
            raise AssertionError("bin volume not a multiple of its length")
        if alpha is not None:
            alpha = [float(a) for a in alpha]
            if len(alpha) != nT or not all(0.0 <= a <= 1.0 for a in alpha):
                raise ValueError("alpha must have one weight in [0, 1] per bin type")
        self.alpha = alpha
        self.sec = [lengths.sec_of[t.id] for t in types]
        self.hi = lengths.hi
        self.off = [int(o) for o in lengths.off]
        self.qmax = [int(q) for q in lengths.qmax]
        self.sku_it = [lengths.tindex[s.item_type] for s in inst.skus]
        self.nbar = [s.nbar for s in inst.skus]
        nI = len(lengths.types)
        # X^+ of a single item, per item type and bin type (BIG if it does not fit)
        if nI:
            o = np.array(self.off, dtype=np.int64)
            self.x1 = np.stack([np.where(self.hi[self.sec[k], o] <= self.L[k], self.hi[self.sec[k], o], BIG)
                                for k in range(nT)], axis=1)
        else:
            self.x1 = np.zeros((0, nT), dtype=np.int64)
        fits = (self.x1 < BIG).any(axis=1)
        if not fits.all():
            i = int(np.argmin(fits))
            raise ValueError(f"item type {lengths.types[i]} fits in no bin type")
        # relative length min_t X^+_{s,1,t}/L_t, scaled by the lcm of the lengths (exact; x <= L_t, so x * lcm/L_t
        # is at most lcm)
        lcm = math.lcm(*self.L)
        if lcm < 2 ** 62:
            f = np.array([lcm // L for L in self.L], dtype=np.int64)
            sc = np.where(self.x1 < BIG, np.where(self.x1 < BIG, self.x1, 0) * f[None, :], BIG)
            self.rel_it = [int(v) for v in sc.min(axis=1)]
        else:
            self.rel_it = [min(int(x) * (lcm // self.L[k]) for k, x in enumerate(row) if x < _BIGI)
                           for row in self.x1.tolist()]
        self._orders, self._open = {}, {}

    def single(self, i):
        """(X^+ of a single item of item type i for every bin type, with BIG where it does not fit; the pairs
        (bin type, X^+) of the types where it fits)."""
        row = self.x1[i].tolist()
        return row, [(k, x) for k, x in enumerate(row) if x < _BIGI]

    def sku_order(self, name):
        """SKU indices in the input order or by decreasing relative length (ties by input order); the interleaved
        order takes the SKUs of the decreasing order in rounds."""
        if name not in ORDERS:
            raise ValueError(f"unknown order {name}")
        key = "input" if name == "input" else "decreasing"
        if key not in self._orders:
            n = len(self.inst.skus)
            if key == "input":
                self._orders[key] = list(range(n))
            else:
                rel, it = self.rel_it, self.sku_it
                self._orders[key] = sorted(range(n), key=lambda s: -rel[it[s]])     # stable: ties in input order
        return self._orders[key]

    def _exact_priced(self, k, x):
        a = Fraction(self.alpha[k])
        return a * self.A[k] * x + (1 - a) * Fraction(self.V[k], self.inst.m)

    def opening_table(self, rule):
        """(type, group size) chosen by the opening rule for every item type i and c = 1..qmax_i, as two lists
        indexed by off[i] + c - 1."""
        if rule not in OPENINGS:
            raise ValueError(f"unknown opening rule {rule}")
        if rule == "priced" and self.alpha is None:
            raise ValueError("the priced rule needs the weights alpha")
        if rule not in self._open:
            self._open[rule] = self._compute_opening(rule)
        return self._open[rule]

    def _compute_opening(self, rule):
        N, nT, hi = self.lengths.N, len(self.L), self.hi
        if rule == "largest":
            # the type of largest volume that holds one item (ties by the smaller index), with the largest group of
            # at most c items that fits in it (a prefix of the group sizes, since X^+ is nondecreasing in q)
            out_t, out_q = [0] * N, [0] * N
            for i, (o, Q) in enumerate(zip(self.off, self.qmax)):
                row = self.x1[i].tolist()
                k = min((k for k in range(nT) if row[k] < _BIGI), key=lambda k: (-self.V[k], k))
                cap = int(np.searchsorted(hi[self.sec[k], o:o + Q], self.L[k], side="right"))
                for c in range(1, Q + 1):
                    out_t[o + c - 1], out_q[o + c - 1] = k, min(c, cap)
            return out_t, out_q
        bt = np.full(N, -1, dtype=np.int64)
        # best type for every column (item type, q): minimum numerator, ties by the smaller index
        if rule in ("cheapest", "densest"):
            best = np.full(N, np.iinfo(np.int64).max, dtype=np.int64)
            for k in range(nT):
                col = hi[self.sec[k]]
                ok = col <= self.L[k]
                val = np.full(N, self.V[k], dtype=np.int64) if rule == "cheapest" else \
                    self.A[k] * np.where(ok, col, 0)
                upd = ok & (val < best)
                best[upd], bt[upd] = val[upd], k
            num = best.tolist()
        else:
            m, alpha = self.inst.m, self.alpha

            def fval(k):
                col = hi[self.sec[k]]
                ok = col <= self.L[k]
                v = alpha[k] * self.A[k] * col.astype(np.float64) + (1.0 - alpha[k]) * self.V[k] / m
                return np.where(ok, v, np.inf)
            fmin = np.full(N, np.inf)
            for k in range(nT):
                fmin = np.minimum(fmin, fval(k))
            cnt = np.zeros(N, dtype=np.int64)
            for k in range(nT):
                v = fval(k)
                near = np.isfinite(v) & (v <= fmin * (1.0 + _NEAR))
                bt[near & (bt == -1)] = k
                cnt += near
            num = fmin.tolist()
            for p in np.nonzero(cnt > 1)[0].tolist():                 # near ties: exact comparison
                cand = [k for k in range(nT) if hi[self.sec[k], p] <= self.L[k]
                        and fval_scalar(self, k, p) <= fmin[p] * (1.0 + _NEAR)]
                k = min(cand, key=lambda k: (self._exact_priced(k, int(hi[self.sec[k], p])), k))
                bt[p], num[p] = k, fval_scalar(self, k, p)
        # prefix over the group sizes: the best pair with q <= c is the best of size c or the best with q <= c - 1;
        # a pair of size c that is as good as the best so far replaces it (ties by the larger group)
        bt = bt.tolist()
        out_t, out_q = [0] * N, [0] * N
        for i, (o, Q) in enumerate(zip(self.off, self.qmax)):
            cur = None
            for c in range(1, Q + 1):
                p = o + c - 1
                k = bt[p]
                if k >= 0 and (cur is None or self._not_worse(rule, num, k, p, c, cur)):
                    cur = (k, c, p)
                if cur is None:
                    raise AssertionError(f"item type {self.lengths.types[i]} fits in no bin type")
                out_t[p], out_q[p] = cur[0], cur[1]
        return out_t, out_q

    def _not_worse(self, rule, num, k, p, c, cur):
        """Whether the pair (k, c) of column p has a value num[p]/c not larger than that of cur = (kb, qb, pb)."""
        kb, qb, pb = cur
        if rule != "priced":
            return num[p] * qb <= num[pb] * c
        a, b = num[p] * qb, num[pb] * c
        if abs(a - b) > _NEAR * max(a, b):
            return a < b
        hi = self.hi
        return (self._exact_priced(k, int(hi[self.sec[k], p])) * qb
                <= self._exact_priced(kb, int(hi[self.sec[kb], pb])) * c)


def fval_scalar(prep, k, p):
    """Floating-point value of the priced rule for bin type k and column p (as in _compute_opening)."""
    x = float(prep.hi[prep.sec[k], p])
    a = prep.alpha[k]
    return a * prep.A[k] * x + (1.0 - a) * prep.V[k] / prep.inst.m


def construct(prep, order, rule, opening):
    """Algorithm 2 with the given order, placement rule and opening rule; returns a Solution1D whose bins appear in
    opening order, with their groups in placement order."""
    if order not in ORDERS or rule not in RULES or opening not in OPENINGS:
        raise ValueError(f"unknown heuristic {order}:{rule}:{opening}")
    op_t, op_q = prep.opening_table(opening)
    inst = prep.inst
    m, nT = inst.m, len(inst.bin_types)
    hi, sec, L, off, it_of, nbar = prep.hi, prep.sec, prep.L, prep.off, prep.sku_it, prep.nbar
    r = [s.d for s in inst.skus]
    b_type, b_R, b_skus, b_groups = [], [], [], []
    seq = prep.sku_order(order)

    def steps():
        if order == "interleaved":
            active = seq
            while active:
                for s in active:
                    yield s
                active = [s for s in active if r[s] > 0]
        else:
            for s in seq:
                while r[s] > 0:
                    yield s

    def put(s, i, j):
        """Places the largest group of s that fits in bin j (which is eligible)."""
        t, o, c = b_type[j], off[i], min(r[s], nbar[s])
        q = int(np.searchsorted(hi[sec[t], o:o + c], b_R[j], side="right"))
        if q < 1:
            raise AssertionError("no item fits in an eligible bin")
        b_R[j] -= int(hi[sec[t], o + q - 1])
        b_skus[j].append(s)
        b_groups[j].append((s, q))
        r[s] -= q

    def open_new(s, i):
        p = off[i] + min(r[s], nbar[s]) - 1
        t, q = op_t[p], op_q[p]
        j = len(b_type)
        b_type.append(t), b_R.append(L[t] - int(hi[sec[t], off[i] + q - 1]))
        b_skus.append([s]), b_groups.append([(s, q)])
        r[s] -= q
        return j

    if rule == "next_fit":
        cur = -1
        for s in steps():
            i = it_of[s]
            if cur >= 0 and len(b_skus[cur]) < m and s not in b_skus[cur] and \
                    prep.x1[i, b_type[cur]] <= b_R[cur]:
                put(s, i, cur)
            else:
                cur = open_new(s, i)

    elif rule == "first_fit":
        trees = [_MaxTree() for _ in range(nT)]
        pos2bin = [[] for _ in range(nT)]
        b_pos = []
        for s in steps():
            i = it_of[s]
            best = -1
            for t, x in prep.single(i)[1]:
                tr, pb = trees[t], pos2bin[t]
                p = tr.find(0, x)
                while p != -1:
                    j = pb[p]
                    if best != -1 and j > best:
                        break
                    if s not in b_skus[j]:
                        best = j
                        break
                    p = tr.find(p + 1, x)
            if best != -1:
                j = best
                put(s, i, j)
                trees[b_type[j]].set(b_pos[j], b_R[j] if len(b_skus[j]) < m else -1)
            else:
                j = open_new(s, i)
                t = b_type[j]
                b_pos.append(len(pos2bin[t]))
                pos2bin[t].append(j)
                trees[t].append(b_R[j] if m > 1 else -1)

    else:  # best fit
        flags = [_MaxTree(t.L + 1, fill=0) for t in inst.bin_types]
        cnt = [[0] * (t.L + 1) for t in inst.bin_types]
        heaps = [[[] for _ in range(t.L + 1)] for t in inst.bin_types]
        active = []

        def enter(t, j, v):
            heapq.heappush(heaps[t][v], j)
            cnt[t][v] += 1
            if cnt[t][v] == 1:
                flags[t].set(v, 1)

        def leave(t, v):
            cnt[t][v] -= 1
            if cnt[t][v] == 0:
                flags[t].set(v, 0)

        for s in steps():
            i = it_of[s]
            best = None                                           # (residual length, bin)
            for t, x in prep.single(i)[1]:
                fl, ht = flags[t], heaps[t]
                v = fl.find(x, 1)
                while v != -1:
                    if best is not None and v > best[0]:
                        break
                    h, aside, found = ht[v], [], -1
                    while h:
                        j = h[0]
                        if not active[j] or b_R[j] != v:          # stale entry
                            heapq.heappop(h)
                        elif s in b_skus[j]:
                            aside.append(heapq.heappop(h))
                        else:
                            found = j
                            break
                    for j in aside:
                        heapq.heappush(h, j)
                    if found != -1:
                        if best is None or (v, found) < best:
                            best = (v, found)
                        break
                    v = fl.find(v + 1, 1)
            if best is not None:
                j = best[1]
                t = b_type[j]
                leave(t, b_R[j])
                put(s, i, j)
                if len(b_skus[j]) < m:
                    enter(t, j, b_R[j])
                else:
                    active[j] = False
            else:
                j = open_new(s, i)
                active.append(m > 1)
                if m > 1:
                    enter(b_type[j], j, b_R[j])

    if any(r):
        raise AssertionError("items left unplaced")
    return _reduce_and_build(prep, b_type, b_groups)


def _reduce_and_build(prep, b_type, b_groups):
    """Final reduction of the types (cheapest type that holds the groups, ties by index) and output."""
    inst = prep.inst
    types = inst.bin_types
    V = np.array([t.V for t in types], dtype=object)
    L = np.array(prep.L, dtype=np.int64)
    B = len(b_type)
    if B == 0:
        return Solution1D(0, [])
    P = np.array([prep.off[prep.sku_it[s]] + q - 1 for gs in b_groups for s, q in gs], dtype=np.int64)
    counts = np.array([len(gs) for gs in b_groups], dtype=np.int64)
    if (counts == 0).any():
        raise AssertionError("empty bin")
    starts = np.zeros(B, dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    S = np.empty((B, len(types)), dtype=np.int64)
    for k in range(len(types)):
        col = prep.hi[prep.sec[k], P]
        S[:, k] = np.add.reduceat(np.where(col <= prep.L[k], col, _INFX), starts)
    perm = np.array(sorted(range(len(types)), key=lambda k: (types[k].V, k)), dtype=np.int64)
    feas = (S <= L[None, :])[:, perm]
    first = feas.argmax(axis=1)
    if not feas[np.arange(B), first].all() or not feas[np.arange(B), np.argsort(perm)[b_type]].all():
        raise AssertionError("a bin does not fit in its own type")
    new = perm[first]
    if any(V[new[j]] > V[b_type[j]] for j in range(B)):
        raise AssertionError("the reduction increased the volume of a bin")
    skus = inst.skus
    bins = [(types[int(new[j])].id, [(skus[s].id, q) for s, q in b_groups[j]]) for j in range(B)]
    return Solution1D(int(sum(V[new])), bins)


def run(inst, lengths, order, rule, opening, alpha=None, prep=None):
    """Runs one heuristic and validates its solution; returns the Solution1D."""
    prep = prep or Prepared(inst, lengths, alpha)
    sol = construct(prep, order, rule, opening)
    validate(inst, lengths, sol)
    return sol


def validate(inst, lengths, sol):
    """Independent check (Section 3.2): conditions of Definition 4.4 with X^+ and T^+ (milp1d.check_1d)."""
    check_1d(inst, XView(inst, lengths, UPPER), sol)
    return sol.cost
