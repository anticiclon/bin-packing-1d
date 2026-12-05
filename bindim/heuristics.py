"""Constructive heuristics (Section 3 of the working document on the heuristics).

The items of each SKU s are divided into groups of hat n_s items (the last one may be smaller), where hat n_s is
the largest q <= bar n_s with T^+_{s,q} nonempty. The groups are processed one at a time in one of three orders
(input, decreasing, interleaved); each one is placed in an eligible open bin chosen by a placement rule (next fit,
first fit, best fit) or in a new bin whose type is chosen by an opening rule (cheapest, largest); finally the type of
every bin is reduced to the cheapest one that holds its groups. All lengths are the upper block lengths X^+.

An open bin j of type t_j and residual length R_j is eligible for a group (s, q) if t_j is in T^+_{s,q},
X^+_{s,q,t_j} <= R_j, and the bin holds fewer than m groups and no group of SKU s. Ties: in the decreasing and
interleaved orders by the input order; in best fit by the bin opened earliest; between bin types by the smaller
index (position in inst.bin_types).

First fit and best fit use, for every bin type, a structure over its open bins (Section 3.2): for first fit a
binary tree over the bins in opening order with the largest residual length in every node; for best fit a binary
tree over the residual lengths 0..L_t that marks the values held by some open bin, with the bins of each value in a
heap ordered by opening. Bins that hold m groups leave the structures.
"""
import heapq
import math

import numpy as np

from .lengths import BIG, UPPER, XView
from .milp1d import Solution1D, check_1d

ORDERS = ("input", "decreasing", "interleaved")
RULES = ("next_fit", "first_fit", "best_fit")
OPENINGS = ("cheapest", "largest")
HEURISTICS = tuple((o, r, p) for o in ORDERS for r in RULES for p in OPENINGS)
_INFX = 10 ** 12               # X^+ = INF in the final reduction (sums of at most m such values do not overflow)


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
    """Groups, upper block lengths of the groups and orders, shared by the eighteen heuristics."""

    def __init__(self, inst, lengths):
        self.inst, self.lengths = inst, lengths
        types = inst.bin_types
        V, L = [t.V for t in types], [t.L for t in types]
        lcm = math.lcm(*L)
        # hat n_s: X^+ is nondecreasing in q, so the q with X^+_{s,q,t} finite form a prefix 1..qcap_t
        qcap = np.zeros(len(lengths.types), dtype=np.int64)
        if lengths.N:
            for t in types:
                ok = (lengths.column(t, UPPER) != BIG).astype(np.int64)
                qcap = np.maximum(qcap, np.add.reduceat(ok, lengths.off))
        self.nhat, self.g_sku, self.g_q, self.g_kind, self.sku_groups = [], [], [], [], []
        kind_of, self.kind_row, self.kind_types, self.kind_rel = {}, [], [], []
        self.open_cheapest, self.open_largest = [], []
        for si, s in enumerate(inst.skus):
            i = lengths.tindex[s.item_type]
            nh = min(s.nbar, int(qcap[i]))
            if nh < 1:
                raise ValueError(f"SKU {s.id} fits in no bin type")
            self.nhat.append(nh)
            sizes = [nh] * (s.d // nh) + ([s.d % nh] if s.d % nh else [])
            mine = []
            for q in sizes:
                if (i, q) not in kind_of:
                    kind_of[(i, q)] = len(self.kind_row)
                    p = lengths.off[i] + q - 1
                    row = []
                    for t in types:
                        v = int(lengths.hi[lengths.sec_of[t.id], p])
                        row.append(v if v <= t.L else None)
                    cand = tuple((k, x) for k, x in enumerate(row) if x is not None)
                    if not cand:
                        raise AssertionError(f"group ({s.id}, {q}) fits in no bin type")
                    self.kind_row.append(tuple(row))
                    self.kind_types.append(cand)
                    self.kind_rel.append(min(x * (lcm // L[k]) for k, x in cand))   # min_t X/L_t, scaled by lcm
                    self.open_cheapest.append(min(cand, key=lambda c: (V[c[0]], c[0])))
                    self.open_largest.append(min(cand, key=lambda c: (-V[c[0]], c[0])))
                mine.append(len(self.g_sku))
                self.g_sku.append(si)
                self.g_q.append(q)
                self.g_kind.append(kind_of[(i, q)])
            self.sku_groups.append(mine)
        self._orders = {}

    def order(self, name):
        """Sequence of group indices in the input, decreasing or interleaved order."""
        if name not in self._orders:
            G = len(self.g_sku)
            if name == "input":
                seq = list(range(G))
            elif name == "decreasing":
                rel = self.kind_rel
                kind = self.g_kind
                seq = sorted(range(G), key=lambda g: -rel[kind[g]])          # stable: ties in input order
            elif name == "interleaved":
                first = [self.kind_rel[self.g_kind[gs[0]]] for gs in self.sku_groups]
                active = sorted(range(len(self.sku_groups)), key=lambda s: -first[s])
                seq, r = [], 0
                while active:
                    seq.extend(self.sku_groups[s][r] for s in active)
                    r += 1
                    active = [s for s in active if len(self.sku_groups[s]) > r]
            else:
                raise ValueError(f"unknown order {name}")
            self._orders[name] = seq
        return self._orders[name]


def construct(prep, order, rule, opening):
    """Algorithm 2 with the given order, placement rule and opening rule; returns a Solution1D whose bins appear in
    opening order, with their groups in placement order."""
    if rule not in RULES or opening not in OPENINGS:
        raise ValueError(f"unknown rule {rule} or opening rule {opening}")
    inst = prep.inst
    m, types = inst.m, inst.bin_types
    nT = len(types)
    rows, ktypes, g_sku, g_kind = prep.kind_row, prep.kind_types, prep.g_sku, prep.g_kind
    opener = prep.open_cheapest if opening == "cheapest" else prep.open_largest
    b_type, b_R, b_skus, b_groups = [], [], [], []

    if rule == "next_fit":
        cur = -1
        for g in prep.order(order):
            s, k = g_sku[g], g_kind[g]
            if cur >= 0:
                x = rows[k][b_type[cur]]
                if x is not None and x <= b_R[cur] and len(b_skus[cur]) < m and s not in b_skus[cur]:
                    b_R[cur] -= x
                    b_skus[cur].append(s)
                    b_groups[cur].append(g)
                    continue
            t, x = opener[k]
            cur = len(b_type)
            b_type.append(t), b_R.append(types[t].L - x), b_skus.append([s]), b_groups.append([g])

    elif rule == "first_fit":
        trees = [_MaxTree() for _ in range(nT)]
        pos2bin = [[] for _ in range(nT)]
        b_pos = []
        for g in prep.order(order):
            s, k = g_sku[g], g_kind[g]
            best = -1
            for t, x in ktypes[k]:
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
                b_R[j] -= rows[k][b_type[j]]
                b_skus[j].append(s)
                b_groups[j].append(g)
                trees[b_type[j]].set(b_pos[j], b_R[j] if len(b_skus[j]) < m else -1)
            else:
                t, x = opener[k]
                j = len(b_type)
                b_type.append(t), b_R.append(types[t].L - x), b_skus.append([s]), b_groups.append([g])
                b_pos.append(len(pos2bin[t]))
                pos2bin[t].append(j)
                trees[t].append(b_R[j] if m > 1 else -1)

    else:  # best fit
        flags = [_MaxTree(t.L + 1, fill=0) for t in types]
        cnt = [[0] * (t.L + 1) for t in types]
        heaps = [[[] for _ in range(t.L + 1)] for t in types]
        active = []

        def enter(t, j, r):
            heapq.heappush(heaps[t][r], j)
            cnt[t][r] += 1
            if cnt[t][r] == 1:
                flags[t].set(r, 1)

        def leave(t, r):
            cnt[t][r] -= 1
            if cnt[t][r] == 0:
                flags[t].set(r, 0)

        for g in prep.order(order):
            s, k = g_sku[g], g_kind[g]
            best = None                                           # (residual after insertion, bin)
            for t, x in ktypes[k]:
                fl, ht = flags[t], heaps[t]
                r = fl.find(x, 1)
                while r != -1:
                    if best is not None and r - x > best[0]:
                        break
                    h, aside, found = ht[r], [], -1
                    while h:
                        j = h[0]
                        if not active[j] or b_R[j] != r:          # stale entry
                            heapq.heappop(h)
                        elif s in b_skus[j]:
                            aside.append(heapq.heappop(h))
                        else:
                            found = j
                            break
                    for j in aside:
                        heapq.heappush(h, j)
                    if found != -1:
                        if best is None or (r - x, found) < best:
                            best = (r - x, found)
                        break
                    r = fl.find(r + 1, 1)
            if best is not None:
                j = best[1]
                t = b_type[j]
                leave(t, b_R[j])
                b_R[j] -= rows[k][t]
                b_skus[j].append(s)
                b_groups[j].append(g)
                if len(b_skus[j]) < m:
                    enter(t, j, b_R[j])
                else:
                    active[j] = False
            else:
                t, x = opener[k]
                j = len(b_type)
                b_type.append(t), b_R.append(types[t].L - x), b_skus.append([s]), b_groups.append([g])
                active.append(m > 1)
                if m > 1:
                    enter(t, j, b_R[j])

    return _reduce_and_build(prep, b_type, b_groups)


def _reduce_and_build(prep, b_type, b_groups):
    """Final reduction of the types (cheapest type that holds the groups, ties by index) and output."""
    inst = prep.inst
    types = inst.bin_types
    V = np.array([t.V for t in types], dtype=object)
    L = np.array([t.L for t in types], dtype=np.int64)
    B = len(b_type)
    if B == 0:
        return Solution1D(0, [])
    kindX = np.array([[_INFX if x is None else x for x in row] for row in prep.kind_row], dtype=np.int64)
    counts = np.array([len(gs) for gs in b_groups], dtype=np.int64)
    gk = np.array([prep.g_kind[g] for gs in b_groups for g in gs], dtype=np.int64)
    starts = np.zeros(B, dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    S = np.add.reduceat(kindX[gk], starts, axis=0)
    perm = np.array(sorted(range(len(types)), key=lambda k: (types[k].V, k)), dtype=np.int64)
    feas = (S <= L[None, :])[:, perm]
    first = feas.argmax(axis=1)
    if not feas[np.arange(B), first].all() or not feas[np.arange(B), np.argsort(perm)[b_type]].all():
        raise AssertionError("a bin does not fit in its own type")
    new = perm[first]
    if any(V[new[j]] > V[b_type[j]] for j in range(B)):
        raise AssertionError("the reduction increased the volume of a bin")
    skus, g_sku, g_q = inst.skus, prep.g_sku, prep.g_q
    bins = [(types[int(new[j])].id, [(skus[g_sku[g]].id, g_q[g]) for g in b_groups[j]]) for j in range(B)]
    return Solution1D(int(sum(V[new])), bins)


def run(inst, lengths, order, rule, opening, prep=None):
    """Runs one heuristic and validates its solution; returns the Solution1D."""
    prep = prep or Prepared(inst, lengths)
    sol = construct(prep, order, rule, opening)
    validate(inst, lengths, sol)
    return sol


def validate(inst, lengths, sol):
    """Independent check (Section 3.2): conditions of Definition 4.4 with X^+ and T^+ (milp1d.check_1d)."""
    check_1d(inst, XView(inst, lengths, UPPER), sol)
    return sol.cost
