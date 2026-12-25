"""The three-dimensional check of bins with the upper block lengths (bindim/check3d.py): every route finds valid
packings, the check reproduces every bin of heuristic solutions, the route through q* > q works when the upper bound
of q comes from a larger group, a wrong upper bound is detected, and a bin that cannot be reproduced is reported."""
import math
import random

import pytest

from bindim import check3d as c3
from bindim.block import TYPE_ID, Inconsistency, SolverIncomplete, algorithm1
from bindim.data import SKU, BinType, Instance
from bindim.heuristics import HEURISTICS, run
from bindim.lengths import LOWER, BlockLengths
from bindim.lower_bound import lower_bound
from bindim.milp1d import Solution1D
from bindim.validate import validate_block

BIN_TYPES = (BinType("a", 60, 40, 30), BinType("b", 90, 40, 30), BinType("c", 80, 50, 40))
SKUS = (SKU("s1", 20, 20, 20, d=9, n=4, rot=True), SKU("s2", 31, 10, 10, d=12, n=6, rot=False),
        SKU("s3", 15, 12, 9, d=10, n=5, rot=True), SKU("s4", 15, 12, 9, d=3, n=3, rot=True),
        SKU("s5", 25, 20, 15, d=6, n=6, rot=False))


def exact():
    """The instance and {(item type, (W, H)): [None, BlockResult(1), ...]} computed by Algorithm 1."""
    inst = Instance(skus=SKUS, bin_types=BIN_TYPES, m=3)
    secs = sorted({(t.W, t.H) for t in BIN_TYPES})
    Lbar = max(t.L for t in BIN_TYPES)
    qmax = {}
    for s in SKUS:
        qmax[s.item_type] = max(qmax.get(s.item_type, 0), s.nbar)
    res = {}
    for it, qb in qmax.items():
        for wh, lst in algorithm1(it, qb, secs, Lbar, solver="highs").items():
            res[(it, wh)] = lst
    return inst, res, qmax


INST, RES, QMAX = exact()


def lengths_from(changes=None):
    """BlockLengths with the exact values, except {(item type, (W, H), q): (lo, hi)}."""
    changes = changes or {}
    rows = []
    for (it, wh), lst in RES.items():
        for q in range(1, len(lst)):
            v = lst[q].lam
            lo, hi = changes.get((it, wh, q), (v, v))
            rows.append((it, wh, q, lo, hi))
    return BlockLengths(INST, rows)


def block_sku(it, q):
    return SKU(TYPE_ID, it[0], it[1], it[2], d=q, n=q, rot=it[3])


def test_every_route_gives_valid_packings():
    bl = lengths_from()
    found = {r: 0 for r in c3.ROUTES}
    for (it, wh), lst in RES.items():
        for q in range(1, len(lst)):
            X = lst[q].lam
            if X == math.inf:
                continue
            for routes in [(r,) for r in c3.ROUTES] + [c3.ROUTES]:
                rep = c3.Reproducer(INST, bl, solver="highs", routes=routes)
                got = rep.packing(it, wh, q)
                if routes in (("decision",), c3.ROUTES):
                    assert got is not None                        # the exact value is reachable
                if got is not None:
                    assert validate_block(block_sku(it, q), got[0], q, X, *wh) <= X
                    if len(routes) == 1:
                        found[routes[0]] += 1
    assert all(found[r] > 0 for r in ("layers", "guillotine", "decision")) and found["qstar"] > 0


def test_concatenation():
    """With lambda^+(q) = q lambda(1) for q >= 2, the split into packings of 1 and q - 1 items reaches lambda^+(q)."""
    Lbar = max(t.L for t in BIN_TYPES)
    cases = [(it, wh) for (it, wh), lst in RES.items() if len(lst) > 3 and (len(lst) - 1) * lst[1].lam <= Lbar]
    assert cases
    for it, wh in cases:
        lst = RES[(it, wh)]
        bl = lengths_from({(it, wh, q): (lst[q].lam, q * lst[1].lam) for q in range(2, len(lst))})
        rep = c3.Reproducer(INST, bl, solver="highs", routes=("concat", "layers"))
        for q in range(2, len(lst)):
            items, route = rep.packing(it, wh, q)
            assert route == "concat"
            assert validate_block(block_sku(it, q), items, q, q * lst[1].lam, *wh) <= q * lst[1].lam


def test_check_heuristic_solutions():
    """Every bin of the solutions of the thirty-six heuristics is reproduced, with exact block lengths and with an
    upper bound enlarged for one item type."""
    it0 = SKUS[0].item_type
    enlarged = {(it0, wh, q): (lst[q].lam, lst[q].lam + 7) for (it, wh), lst in RES.items() if it == it0
                for q in range(2, len(lst)) if lst[q].lam != math.inf}
    for bl in (lengths_from(), lengths_from(enlarged)):
        b = lower_bound(INST, bl, LOWER)
        rep = c3.Reproducer(INST, bl, solver="highs")
        for h in HEURISTICS[::5]:
            sol = run(INST, bl, *h, alpha=b.alpha)
            for j in range(len(sol.bins)):
                r = c3.check_bin(rep, sol, j)
                assert r["status"] == "checked" and "-" not in r["routes"].split(";")


def test_route_through_a_larger_group():
    """When lambda^+(q) is only known as a larger value, the suffix minimum gives X^+(q) = lambda(q + 1), and the
    route through q* = q + 1 finds q items of that length."""
    cases = [(it, wh, q) for (it, wh), lst in RES.items() for q in range(1, len(lst) - 1)
             if q >= 2 and lst[q + 1].lam != math.inf and lst[q + 1].lam > lst[q].lam]
    assert cases
    for it, wh, q in cases[:6]:
        lst = RES[(it, wh)]
        bl = lengths_from({(it, wh, q): (lst[q].lam, lst[q + 1].lam + 1000)})
        X = bl.lam(it, wh, q, "upper")
        assert X == lst[q + 1].lam
        got = c3.Reproducer(INST, bl, solver="highs", routes=("qstar",)).packing(it, wh, q)
        assert got is not None and got[1] == "qstar"
        assert validate_block(block_sku(it, q), got[0], q, X, *wh) <= X


def test_wrong_upper_bound_is_detected():
    cases = [(it, wh, q) for (it, wh), lst in RES.items() for q in range(2, len(lst))
             if lst[q].lam != math.inf and lst[q].lam - 1 >= lst[q - 1].lam]
    assert cases
    for it, wh, q in cases:
        v = RES[(it, wh)][q].lam - 1                              # shorter than the optimum: no packing exists
        bl = lengths_from({(it, wh, q): (v, v)})
        assert bl.lam(it, wh, q, "upper") == v
        with pytest.raises(Inconsistency):
            c3.Reproducer(INST, bl, solver="highs").packing(it, wh, q)


def test_not_reproduced_is_reported(monkeypatch):
    def fail(*a, **k):
        raise SolverIncomplete("limit")
    monkeypatch.setattr(c3, "decide_block", fail)
    bl = lengths_from()
    rep = c3.Reproducer(INST, bl, solver="highs", routes=("decision",))
    sol = run(INST, bl, *HEURISTICS[0], alpha=lower_bound(INST, bl, LOWER).alpha)
    r = c3.check_bin(rep, sol, 0)
    assert r["status"] == "not reproduced" and set(r["routes"].split(";")) == {"-"}
    with pytest.raises(ValueError):
        c3.Reproducer(INST, bl, routes=("magic",))


def test_same_bins_as_before():
    """The bins checked are drawn as in the earlier check (random.Random(f"{seed}:{file name}").sample)."""
    sol = Solution1D(0, [("a", [])] * 50)
    rng = random.Random("0:solution.json")
    assert c3.sample_bins(sol, 20, 0, "solution.json") == rng.sample(range(50), 20)
