"""The combinatorial local search (bindim/localsearch.py, Section 3 of the design of the third pilot), against a
reference implementation that recomputes everything by linear scans: the same moves are made in the same order, every
solution passes the independent check, the cost falls at every move, and when the search stops at a local optimum no
merge of two bins lowers the cost and no bin can be emptied."""
import random

import pytest

from bindim.heuristics import HEURISTICS, run
from bindim.lengths import LOWER, UPPER, BlockLengths, XView
from bindim.localsearch import LocalSearch, _MaxTree
from bindim.lower_bound import lower_bound
from bindim.milp1d import Solution1D, check_1d
from synthetic import synthetic


def case(rng, **kw):
    inst, rows, _ = synthetic(rng, **kw)
    bl = BlockLengths(inst, rows)
    b = lower_bound(inst, bl, LOWER)
    return inst, bl, run(inst, bl, *rng.choice(HEURISTICS), alpha=b.alpha)


class Reference:
    """The local search written plainly: bins in a dict by key, every quantity recomputed when needed."""

    def __init__(self, inst, bl, sol):
        self.inst, self.X = inst, XView(inst, bl, UPPER)
        self.types = list(inst.bin_types)
        self.skus = {s.id: s for s in inst.skus}
        self.bins = {k: (tid, dict(gs)) for k, (tid, gs) in enumerate(sol.bins)}
        self.next = len(sol.bins)
        self.moves = dict(empty=0, merge=0)

    def V(self, tid):
        return next(t.V for t in self.types if t.id == tid)

    def L(self, tid):
        return next(t.L for t in self.types if t.id == tid)

    def used(self, tid, gs):
        return sum(self.X[(s, q, tid)] for s, q in gs.items())

    def fits(self, tid, gs):
        return (len(gs) <= self.inst.m and all(q <= self.skus[s].nbar and (s, q, tid) in self.X for s, q in gs.items())
                and self.used(tid, gs) <= self.L(tid))

    def cheapest(self, gs):
        order = sorted(range(len(self.types)), key=lambda i: (self.types[i].V, i))
        return next(self.types[i].id for i in order if self.fits(self.types[i].id, gs))

    def fill(self, k):
        tid, gs = self.bins[k]
        return self.used(tid, gs) / self.L(tid)

    def takes(self, k, s, q):
        tid, gs = self.bins[k]
        g = dict(gs)
        g[s] = g.get(s, 0) + q
        return self.fits(tid, g)

    def find(self, s, q, j):
        hold = [k for k in sorted(self.bins) if k != j and s in self.bins[k][1]]
        for k in hold:
            if self.takes(k, s, q):
                return k
        for k in sorted(self.bins):
            if k != j and s not in self.bins[k][1] and self.takes(k, s, q):
                return k
        return None

    def empty(self, j):
        saved = {k: (tid, dict(gs)) for k, (tid, gs) in self.bins.items()}
        tj, gj = self.bins[j]
        items = sorted(enumerate(gj.items()), key=lambda e: (-self.X[(e[1][0], e[1][1], tj)], e[0]))
        touched = set()
        for _, (s, q) in items:
            left = q
            while left:
                take = next((x for x in range(left, 0, -1) if self.find(s, x, j) is not None), 0)
                if take == 0:
                    self.bins = saved
                    return False
                k = self.find(s, take, j)
                tid, gs = self.bins[k]
                gs = dict(gs)
                gs[s] = gs.get(s, 0) + take
                self.bins[k] = (tid, gs)
                touched.add(k)
                left -= take
        del self.bins[j]
        for k in sorted(touched):
            self.bins[k] = (self.cheapest(self.bins[k][1]), self.bins[k][1])
        self.moves["empty"] += 1
        return True

    def merge(self, a, limit):
        sk = set(self.bins[a][1])
        cand = sorted((k for k in self.bins if k != a and sk & set(self.bins[k][1])), key=lambda k: (self.fill(k), k))
        for b in cand[:limit]:
            gs = dict(self.bins[a][1])
            for s, q in self.bins[b][1].items():
                gs[s] = gs.get(s, 0) + q
            if len(gs) > self.inst.m or any(q > self.skus[s].nbar for s, q in gs.items()):
                continue
            order = sorted(range(len(self.types)), key=lambda i: (self.types[i].V, i))
            limit_v = self.V(self.bins[a][0]) + self.V(self.bins[b][0])
            tid = next((self.types[i].id for i in order if self.types[i].V < limit_v
                        and self.fits(self.types[i].id, gs)), None)
            if tid is None:
                continue
            del self.bins[a], self.bins[b]
            self.bins[self.next] = (tid, gs)
            self.next += 1
            self.moves["merge"] += 1
            return True
        return False

    def run(self, partners=50):
        while True:
            changed = False
            for k in sorted(self.bins, key=lambda k: (self.fill(k), k)):
                if k in self.bins and (self.empty(k) or self.merge(k, partners)):
                    changed = True
            if not changed:
                return

    def solution(self):
        return [(tid, list(gs.items())) for k, (tid, gs) in sorted(self.bins.items())]


def test_max_tree():
    rng = random.Random(1)
    for n in (1, 2, 7, 64, 100):
        tr, vals = _MaxTree(n), [-1] * n
        for _ in range(300):
            i, v = rng.randrange(n), rng.randint(-1, 20)
            tr.set(i, v)
            vals[i] = v
            lo, need = rng.randrange(n + 1), rng.randint(0, 21)
            want = next((k for k in range(lo, n) if vals[k] >= need), -1)
            assert tr.first(lo, need) == want


def test_same_moves_as_the_reference():
    rng = random.Random(7)
    kinds = dict(empty=0, merge=0)
    for _ in range(60):
        inst, bl, sol = case(rng, max_skus=12, max_d=12)
        for partners in (50, 1):
            ls = LocalSearch(inst, bl, sol)
            out = ls.run(time_limit=10 ** 9, partners=partners)
            ref = Reference(inst, bl, sol)
            ref.run(partners=partners)
            assert out["stopped"] == "local optimum"
            assert ls.bins() == ref.solution() and out["moves"] == ref.moves
            new = Solution1D(ls.cost, ls.bins())
            check_1d(inst, XView(inst, bl, UPPER), new)
            assert new.cost == sum(t.V for b in new.bins for t in inst.bin_types if t.id == b[0])
            costs = [c for _, c in out["history"]]
            assert costs[0] == sol.cost and costs[-1] == ls.cost and all(x > y for x, y in zip(costs, costs[1:]))
            assert len(costs) - 1 == sum(out["moves"].values())
            for k in kinds:
                kinds[k] += out["moves"][k]
    assert kinds["empty"] > 0 and kinds["merge"] > 0


def test_local_optimum():
    """At the end no pair of bins that share an SKU merges into a cheaper bin (all partners are tried in these small
    instances), and no bin can be emptied (by the reference, on a copy)."""
    rng = random.Random(8)
    for _ in range(40):
        inst, bl, sol = case(rng, max_skus=10, max_d=10)
        ls = LocalSearch(inst, bl, sol)
        ls.run(time_limit=10 ** 9, partners=10 ** 6)
        ref = Reference(inst, bl, Solution1D(ls.cost, ls.bins()))
        keys = sorted(ref.bins)
        for a in keys:
            for b in keys:
                if a < b and set(ref.bins[a][1]) & set(ref.bins[b][1]):
                    gs = dict(ref.bins[a][1])
                    for s, q in ref.bins[b][1].items():
                        gs[s] = gs.get(s, 0) + q
                    if ref.fits(ref.bins[a][0], gs) or any(ref.fits(t.id, gs) for t in inst.bin_types):
                        assert min(t.V for t in inst.bin_types if ref.fits(t.id, gs)) >= \
                            ref.V(ref.bins[a][0]) + ref.V(ref.bins[b][0])
            copy = Reference(inst, bl, Solution1D(ls.cost, ls.bins()))
            assert not copy.empty(a)


def test_time_limit_and_inconsistent_start():
    rng = random.Random(9)
    inst, bl, sol = case(rng, max_skus=8, max_d=8)
    out = LocalSearch(inst, bl, sol).run(time_limit=0)
    assert out["stopped"] == "time" and out["history"] == [(0.0, sol.cost)] and out["passes"] == 1
    with pytest.raises(AssertionError):
        LocalSearch(inst, bl, Solution1D(sol.cost + 1, sol.bins))


def test_hand_merge_and_emptying():
    """Two full bins of type t1 that share SKU s1: neither can be emptied, but their union fits a bin of type t2,
    cheaper than the two. With room in the second bin, the first is emptied into it instead."""
    from bindim.data import BinType, Instance, SKU
    types = (BinType("t1", 10, 4, 5), BinType("t2", 18, 4, 5))
    skus = (SKU("s1", 3, 2, 1, d=2, n=2, rot=False), SKU("s2", 3, 2, 1, d=1, n=2, rot=False),
            SKU("s3", 3, 2, 1, d=1, n=2, rot=False))
    inst = Instance(skus=skus, bin_types=types, m=4)
    it = skus[0].item_type
    bl = BlockLengths(inst, [(it, (4, 5), 1, 5, 5), (it, (4, 5), 2, 8, 8)])
    sol = Solution1D(400, [("t1", [("s1", 1), ("s2", 1)]), ("t1", [("s1", 1), ("s3", 1)])])
    ls = LocalSearch(inst, bl, sol)
    out = ls.run(time_limit=10 ** 9)
    assert out["moves"] == dict(empty=0, merge=1) and ls.bins() == [("t2", [("s1", 2), ("s2", 1), ("s3", 1)])]
    assert ls.cost == 360 and out["passes"] == 2
    sol2 = Solution1D(560, [("t1", [("s2", 1)]), ("t2", [("s1", 2), ("s3", 1)])])
    ls = LocalSearch(inst, bl, sol2)
    out = ls.run(time_limit=10 ** 9)
    assert out["moves"] == dict(empty=1, merge=0) and ls.bins() == [("t2", [("s1", 2), ("s3", 1), ("s2", 1)])]
    assert ls.cost == 360
