"""Combinatorial local search (Section 3 of the design of the third pilot).

Two moves, each of which lowers the cost and keeps a solution of Definition 4.4 with X^+ and T^+:

  emptying a bin j: its groups, in decreasing order of their block length in bin j (ties by the order in the bin),
    are placed in other bins, whose types do not change. A bin k that holds a group (s, q') can take q items if
    q' + q <= bar n_s, t_k in T^+_{s,q'+q} and its residual length is at least X^+_{s,q'+q,t_k} - X^+_{s,q',t_k}; a
    bin that holds no group of s can take them as a new group if it holds fewer than m groups, t_k in T^+_{s,q} and
    its residual length is at least X^+_{s,q,t_k}. The bins that hold a group of s are tried first; among the bins
    that can take the whole group, the first in the order of the solution (the order of the keys) is chosen. If no
    bin can take the whole group, the largest number of its items that some bin can take is placed in the first bin
    that takes it, and the rest is placed in the same way. If every item is placed, bin j is removed; otherwise the
    move is undone.
  merging two bins a and b: their groups of the same SKU are joined; if the result has at most m groups, each with
    at most bar n_s items, and some type holds it, the two bins are replaced by one bin of the cheapest such type
    (ties by the order of the types), provided that its volume is less than V_{t_a} + V_{t_b}.

After a move, every bin that changed is given the cheapest type that holds its groups (ties by the order of the
types). The search makes passes over the bins, taken in increasing order of the share of their length used by their
groups (computed at the start of the pass; ties by key); for each bin still in the solution the emptying is tried,
and if it fails the merge with the bins that hold a group of an SKU of the bin, at most `partners` of them, in
increasing order of the share of their length used (at that moment; ties by key), the first merge that lowers the
cost being made. The search stops after a pass that changes nothing ("local optimum") or when the time limit is
reached ("time"), checked before each bin. Keys: the bins of the starting solution are 0, 1, ..., and each merge
gives its bin the next key.
"""
import bisect
import heapq
import time
from array import array

from .lengths import BIG

_NONE = -1


class _MaxTree:
    """Maximum over a fixed array of integers, with the first index >= lo whose value is >= need."""

    def __init__(self, n):
        size = 1
        while size < max(n, 1):
            size *= 2
        self.size = size
        self.t = array("q", [_NONE]) * (2 * size)

    def set(self, i, v):
        t, i = self.t, i + self.size
        t[i] = v
        i >>= 1
        while i:
            a, b = t[2 * i], t[2 * i + 1]
            m = a if a > b else b
            if t[i] == m:
                break
            t[i] = m
            i >>= 1

    def first(self, lo, need):
        """The smallest index i >= lo with value >= need, or -1."""
        t, size = self.t, self.size
        if lo >= size:
            return -1
        i = lo + size
        if t[i] >= need:
            return lo
        while i > 1:
            if not i & 1 and t[i + 1] >= need:
                i += 1
                while i < size:
                    i = 2 * i if t[2 * i] >= need else 2 * i + 1
                return i - size
            i >>= 1
        return -1


class LocalSearch:
    """The state of the local search on an instance `inst` with block lengths `lengths` (bindim.lengths), from a
    solution `start` (Solution1D) that uses the upper block lengths."""

    def __init__(self, inst, lengths, start):
        self.inst, self.lengths = inst, lengths
        self.types = list(inst.bin_types)
        self.tpos = {t.id: i for i, t in enumerate(self.types)}
        self.cheap = sorted(range(len(self.types)), key=lambda i: (self.types[i].V, i))
        self.skus = {s.id: s for s in inst.skus}
        self.m = inst.m
        self._xcache = {}
        n = len(start.bins)
        cap = 2 * n + 2                                    # each merge adds one key and removes two bins
        self.cap = cap
        self.tix = [None] * cap                            # type index of each key, None if not a bin
        self.groups = [None] * cap                         # {sku id: q}
        self.used = [0] * cap
        self.fill = [0.0] * cap
        self.trees = [_MaxTree(cap) for _ in self.types]
        self.sku_bins, self.open_groups, self.sku_fill = {}, {}, {}
        self.next_key = 0
        self.cost = 0
        for tid, groups in start.bins:
            k = self.next_key
            self.next_key += 1
            self._set(k, self.tpos[tid], dict(groups))
        if self.cost != start.cost:
            raise AssertionError("the starting cost differs from the volume of the bins")
        self.moves = dict(empty=0, merge=0)
        self.passes = 0

    # block lengths -------------------------------------------------------------------------------------------
    def X(self, sid, q, ti):
        """X^+_{s,q,t} as an integer, or None if it is infinite; q must be between 1 and bar n_s (the callers check
        it). The values are kept for each item type and bin type that the search meets."""
        it = self.skus[sid].item_type
        row = self._xcache.get((it, ti))
        if row is None:
            t, L = self.types[ti], self.lengths
            i = L.tindex[it]
            o = int(L.off[i])
            vals = L.hi[L.sec_of[t.id], o:o + int(L.qmax[i])].tolist()
            row = [None if (v == BIG or v > t.L) else int(v) for v in vals]
            self._xcache[(it, ti)] = row
        return row[q - 1]

    # bins ----------------------------------------------------------------------------------------------------
    def _drop(self, k):
        ti, gs = self.tix[k], self.groups[k]
        if ti is None:
            return
        self.trees[ti].set(k, _NONE)
        for sid, q in gs.items():
            self.sku_bins[sid].discard(k)
            self.open_groups[sid].discard(k)
            lst = self.sku_fill[sid]
            i = bisect.bisect_left(lst, (self.fill[k], k))
            if i == len(lst) or lst[i] != (self.fill[k], k):
                raise AssertionError("the fill index of a SKU is out of date")
            del lst[i]
        self.cost -= self.types[ti].V
        self.tix[k] = self.groups[k] = None

    def _set(self, k, ti, gs):
        """Makes key k a bin of type index ti with groups gs ({sku id: q}), replacing what it was."""
        self._drop(k)
        t = self.types[ti]
        used = 0
        for sid, q in gs.items():
            x = self.X(sid, q, ti)
            if x is None:
                raise AssertionError(f"group ({sid}, {q}) incompatible with type {t.id}")
            used += x
        if used > t.L or len(gs) > self.m:
            raise AssertionError("bin over its length or its number of groups")
        self.tix[k], self.groups[k], self.used[k] = ti, gs, used
        self.fill[k] = used / t.L
        self.trees[ti].set(k, t.L - used if len(gs) < self.m else _NONE)
        for sid, q in gs.items():
            self.sku_bins.setdefault(sid, set()).add(k)
            og = self.open_groups.setdefault(sid, set())
            if q < self.skus[sid].nbar:
                og.add(k)
            bisect.insort(self.sku_fill.setdefault(sid, []), (self.fill[k], k))
        self.cost += t.V

    def _cheapest(self, gs, below=None):
        """The cheapest type index (ties by index) that holds the groups gs, with volume below `below` if given."""
        for ti in self.cheap:
            t = self.types[ti]
            if below is not None and t.V >= below:
                return None
            used = 0
            for sid, q in gs.items():
                x = self.X(sid, q, ti)
                if x is None:
                    break
                used += x
                if used > t.L:
                    break
            else:
                return ti
        return None

    def bins(self):
        """The current solution as [(bin type id, [(sku id, q), ...])], in the order of the keys."""
        return [(self.types[self.tix[k]].id, list(self.groups[k].items()))
                for k in range(self.next_key) if self.tix[k] is not None]

    # emptying ------------------------------------------------------------------------------------------------
    def _takes(self, k, sid, q):
        """Whether bin k can take q items of SKU sid (types unchanged)."""
        ti, gs = self.tix[k], self.groups[k]
        t = self.types[ti]
        if sid in gs:
            q2 = gs[sid] + q
            if q2 > self.skus[sid].nbar:
                return False
            x2 = self.X(sid, q2, ti)
            return x2 is not None and self.used[k] - self.X(sid, gs[sid], ti) + x2 <= t.L
        if len(gs) >= self.m:
            return False
        x = self.X(sid, q, ti)
        return x is not None and self.used[k] + x <= t.L

    def _find(self, sid, q, j):
        """The bin that takes q items of sid by the rule of the emptying (bin j excluded), or None."""
        for k in sorted(self.open_groups.get(sid, ())):
            if k != j and self._takes(k, sid, q):
                return k
        has = self.sku_bins.get(sid, ())
        best = None
        for ti in range(len(self.types)):
            x = self.X(sid, q, ti)
            if x is None:
                continue
            tree, lo = self.trees[ti], 0
            while True:
                k = tree.first(lo, x)
                if k < 0 or (best is not None and k >= best):
                    break
                if k != j and k not in has:
                    best = k
                    break
                lo = k + 1
        return best

    def _place(self, k, sid, q):
        gs = dict(self.groups[k])
        gs[sid] = gs.get(sid, 0) + q
        self._set(k, self.tix[k], gs)

    def empty(self, j):
        """Tries the emptying of bin j; returns whether it was made."""
        saved = {}
        tj, gj = self.tix[j], self.groups[j]
        self.trees[tj].set(j, _NONE)
        order = sorted(enumerate(gj.items()), key=lambda e: (-self.X(e[1][0], e[1][1], tj), e[0]))
        ok = True
        for _, (sid, q) in order:
            left = q
            while left > 0:
                k = self._find(sid, left, j)
                take = left
                if k is None:
                    lo, hi = 0, left - 1                      # largest number of items that some bin takes
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if self._find(sid, mid, j) is not None:
                            lo = mid
                        else:
                            hi = mid - 1
                    if lo == 0:
                        ok = False
                        break
                    take = lo
                    k = self._find(sid, take, j)
                if k not in saved:
                    saved[k] = (self.tix[k], dict(self.groups[k]))
                self._place(k, sid, take)
                left -= take
            if not ok:
                break
        if not ok:
            for k, (ti, gs) in saved.items():
                self._set(k, ti, gs)
            self.trees[tj].set(j, self.types[tj].L - self.used[j] if len(gj) < self.m else _NONE)
            return False
        self._drop(j)
        for k in sorted(saved):
            ti = self._cheapest(self.groups[k])
            if ti != self.tix[k]:
                self._set(k, ti, dict(self.groups[k]))
        self.moves["empty"] += 1
        return True

    # merging -------------------------------------------------------------------------------------------------
    def partners(self, a, limit):
        """The bins that hold a group of an SKU of bin a, at most `limit`, by increasing share of length used."""
        lists = [self.sku_fill[sid] for sid in self.groups[a]]
        out, seen = [], {a}
        for _, k in heapq.merge(*lists):
            if k not in seen:
                seen.add(k)
                out.append(k)
                if len(out) == limit:
                    break
        return out

    def merge(self, a, limit):
        """Tries the merge of bin a with its partners; returns whether one was made."""
        Va = self.types[self.tix[a]].V
        for b in self.partners(a, limit):
            gs = dict(self.groups[a])
            for sid, q in self.groups[b].items():
                gs[sid] = gs.get(sid, 0) + q
            if len(gs) > self.m or any(q > self.skus[sid].nbar for sid, q in gs.items()):
                continue
            ti = self._cheapest(gs, below=Va + self.types[self.tix[b]].V)
            if ti is None:
                continue
            self._drop(a)
            self._drop(b)
            k = self.next_key
            self.next_key += 1
            self._set(k, ti, gs)
            self.moves["merge"] += 1
            return True
        return False

    # search --------------------------------------------------------------------------------------------------
    def run(self, time_limit=3600.0, partners=50, clock=time.monotonic):
        """Passes until a pass changes nothing or the time limit is reached. Returns a dict with the reason for
        stopping, the seconds, the passes, the moves of each kind and the history [(seconds, cost)] (the start and
        one entry per move)."""
        t0 = clock()
        history = [(0.0, self.cost)]
        stopped = None
        while stopped is None:
            self.passes += 1
            changed = False
            keys = sorted((k for k in range(self.next_key) if self.tix[k] is not None),
                          key=lambda k: (self.fill[k], k))
            for k in keys:
                if clock() - t0 >= time_limit:
                    stopped = "time"
                    break
                if self.tix[k] is None:
                    continue
                if self.empty(k) or self.merge(k, partners):
                    changed = True
                    history.append((round(clock() - t0, 3), self.cost))
            if stopped is None and not changed:
                stopped = "local optimum"
        return dict(stopped=stopped, seconds=round(clock() - t0, 3), passes=self.passes, moves=dict(self.moves),
                    history=history)
