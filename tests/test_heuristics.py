"""Tests of the block length bounds (lengths.py) and of the constructive heuristics (heuristics.py)."""
import csv
import random

import pytest

from bindim.block import Inconsistency
from bindim.data import BinType, Instance, SKU
from bindim.heuristics import HEURISTICS, Prepared, _MaxTree, construct, run, validate
from bindim.lengths import INF, LOWER, UPPER, BlockLengths, XView, read_rows
from bindim.milp1d import Solution1D, check_1d, preprocess, solve_milp, to_3d
from bindim.validate import validate_solution
from oracles import naive_heuristic
from synthetic import X_dict, exact_X, synthetic
from test_milp1d import rand_instance


# ------------------------------------------------------------------------------------------ block length bounds

def test_closure_and_X():
    """Nondecreasing closure (lower: prefix maxima, upper: suffix minima) and X = bound if <= L_t, else INF."""
    rng = random.Random(1)
    for _ in range(300):
        inst, rows, lam = synthetic(rng)
        bl = BlockLengths(inst, rows)
        raw = {(it, sec, q): (a, b) for it, sec, q, a, b in rows}
        for (it, sec, q), (a, b) in raw.items():
            qm = max(s.nbar for s in inst.skus if s.item_type == it)
            lo = max(raw[(it, sec, k)][0] for k in range(1, q + 1))
            hi = min(raw[(it, sec, k)][1] for k in range(q, qm + 1))
            assert bl.lam(it, sec, q, LOWER) == lo and bl.lam(it, sec, q, UPPER) == hi
            assert lo <= lam[(it, sec, q)] <= hi
        for s in inst.skus:
            for t in inst.bin_types:
                for q in range(1, s.nbar + 1):
                    for which in (LOWER, UPPER):
                        v = bl.lam(s.item_type, (t.W, t.H), q, which)
                        assert bl.X(s, q, t, which) == (v if v <= t.L else INF)


def test_lengths_errors():
    t = BinType("t", 10, 5, 5)
    s = SKU("a", 2, 1, 1, d=3, n=2, rot=False)
    inst = Instance(skus=(s,), bin_types=(t,), m=2)
    it, sec = s.item_type, (5, 5)
    BlockLengths(inst, [(it, sec, 1, 3, 3), (it, sec, 2, 4, 6)])
    with pytest.raises(ValueError, match="missing"):
        BlockLengths(inst, [(it, sec, 1, 3, 3)])
    with pytest.raises(ValueError, match="single item"):
        BlockLengths(inst, [(it, sec, 1, 2, 3), (it, sec, 2, 4, 6)])
    with pytest.raises(Inconsistency):
        BlockLengths(inst, [(it, sec, 1, 3, 3), (it, sec, 2, 7, 6)])
    with pytest.raises(Inconsistency):                       # after the closure lambda^+(1) = 4 < lambda^-(1) = 5
        BlockLengths(inst, [(it, sec, 1, 5, 5), (it, sec, 2, 1, 4)])
    with pytest.raises(ValueError, match="conflicting"):
        BlockLengths(inst, [(it, sec, 1, 3, 3), (it, sec, 2, 4, 6), (it, sec, 2, 4, 5)])
    with pytest.raises(ValueError, match="positive"):
        BlockLengths(inst, [(it, sec, 1, 0, 0), (it, sec, 2, 4, 6)])
    bl = BlockLengths(inst, [(it, sec, 1, 3, 3), (it, sec, 2, 4, 6), (it, sec, 2, 4, 6), (it, (9, 9), 1, 1, 1),
                             (it, sec, 3, 1, 1), ((9, 9, 9, False), sec, 1, 1, 1)])   # repeated or unused rows
    assert bl.lam(it, sec, 2, LOWER) == 4 and bl.lam(it, sec, 2, UPPER) == 6
    with pytest.raises(ValueError):
        bl.lam(it, sec, 3, UPPER)
    v = XView(inst, bl, UPPER)
    assert ("a", 2, "t") in v and v[("a", 2, "t")] == 6 and ("a", 3, "t") not in v and ("b", 1, "t") not in v
    with pytest.raises(KeyError):
        v[("a", 3, "t")]


def test_read_rows(tmp_path):
    p1, p2 = tmp_path / "lam.csv", tmp_path / "int.csv"
    with open(p1, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "l", "w", "h", "rot", "W", "H", "q", "lam", "method", "seconds", "nvars"])
        w.writerow(["X", 2, 1, 1, "False", 5, 5, 1, 3, "bounds", 0, 0])
        w.writerow(["X", 2, 1, 1, "False", 5, 5, 2, -1, "model", 0, 0])
    with open(p2, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["l", "w", "h", "rot", "W", "H", "q", "lo", "hi"])
        w.writerow([2, 1, 1, "True", 5, 5, 2, 4, -1])
    assert list(read_rows([p1, p2])) == [((2, 1, 1, False), (5, 5), 1, 3, 3), ((2, 1, 1, False), (5, 5), 2, INF, INF),
                                         ((2, 1, 1, True), (5, 5), 2, 4, INF)]


# ------------------------------------------------------------------------------------------ heuristics

def test_max_tree():
    rng = random.Random(2)
    for _ in range(200):
        tr, ref = _MaxTree(), []
        for _ in range(rng.randint(1, 80)):
            op = rng.random()
            if op < 0.4 or not ref:
                v = rng.randint(-1, 30)
                tr.append(v), ref.append(v)
            elif op < 0.7:
                p, v = rng.randrange(len(ref)), rng.randint(-1, 30)
                tr.set(p, v)
                ref[p] = v
            start, x = rng.randint(0, len(ref) + 2), rng.randint(0, 31)
            exp = next((p for p in range(start, len(ref)) if ref[p] >= x), -1)
            assert tr.find(start, x) == exp
    fixed = _MaxTree(13, fill=0)
    fixed.set(12, 1), fixed.set(3, 1)
    assert fixed.find(0, 1) == 3 and fixed.find(4, 1) == 12 and fixed.find(13, 1) == -1


def same(sol, ref):
    return [(t, list(g)) for t, g in sol.bins] == ref


@pytest.mark.parametrize("big", [False, True])
def test_heuristics_against_naive(big):
    """The eighteen heuristics coincide, bin by bin and group by group, with a direct implementation that scans all
    open bins; every solution passes the independent check."""
    rng = random.Random(3 if big else 4)
    for _ in range(25 if big else 250):
        inst, rows, lam = synthetic(rng, max_skus=40 if big else 12, max_d=40 if big else 15)
        bl = BlockLengths(inst, rows)
        prep = Prepared(inst, bl)
        Xp = X_dict(inst, bl, UPPER)
        for h in HEURISTICS:
            sol = construct(prep, *h)
            assert same(sol, naive_heuristic(inst, Xp, *h)), h
            assert validate(inst, bl, sol) == sol.cost
            check_1d(inst, Xp, sol)
            check_1d(inst, exact_X(inst, lam), sol)          # X* <= X^+: also a solution with the exact lengths


def test_groups_and_orders():
    rng = random.Random(5)
    for _ in range(200):
        inst, rows, _ = synthetic(rng)
        bl = BlockLengths(inst, rows)
        prep = Prepared(inst, bl)
        Xp = X_dict(inst, bl, UPPER)
        for si, s in enumerate(inst.skus):
            nh = max(q for q in range(1, s.nbar + 1) if any((s.id, q, t.id) in Xp for t in inst.bin_types))
            assert prep.nhat[si] == nh
            sizes = [prep.g_q[g] for g in prep.sku_groups[si]]
            assert sum(sizes) == s.d and all(q == nh for q in sizes[:-1]) and 1 <= sizes[-1] <= nh
        G = len(prep.g_sku)
        for name in ("input", "decreasing", "interleaved"):
            assert sorted(prep.order(name)) == list(range(G))
        assert prep.order("input") == list(range(G))


def test_hand_example():
    """Two bin types; SKU a has groups of 2 items (X^+ = 6 in t1, 9 in t2), SKU b single items (X^+ = 5, 3)."""
    t1, t2 = BinType("t1", 12, 5, 5), BinType("t2", 10, 6, 5)       # V = 300, 300: ties by index
    a, b = SKU("a", 2, 1, 1, d=4, n=2, rot=False), SKU("b", 3, 1, 1, d=2, n=1, rot=False)
    inst = Instance(skus=(a, b), bin_types=(t1, t2), m=2)
    rows = [(a.item_type, (5, 5), 1, 4, 4), (a.item_type, (5, 5), 2, 6, 6),
            (a.item_type, (6, 5), 1, 5, 5), (a.item_type, (6, 5), 2, 9, 9),
            (b.item_type, (5, 5), 1, 5, 5), (b.item_type, (6, 5), 1, 3, 3)]
    bl = BlockLengths(inst, rows)
    sol = run(inst, bl, "input", "first_fit", "cheapest")
    # a2 -> t1 (R=6); a2 -> new t1 (R=6); b1 -> bin 0 (R=1); b1 -> bin 1 (R=1)
    assert sol.bins == [("t1", [("a", 2), ("b", 1)]), ("t1", [("a", 2), ("b", 1)])] and sol.cost == 600
    sol = run(inst, bl, "interleaved", "next_fit", "largest")
    # order a2, b1, a2, b1: a2 -> t1 (tie in volume, smaller index), b1 -> same bin (now full), a2 -> new t1, b1 -> it
    assert sol.bins == [("t1", [("a", 2), ("b", 1)]), ("t1", [("a", 2), ("b", 1)])]
    sol = run(inst, bl, "input", "next_fit", "cheapest")
    # order a2, a2, b1, b1: a2 -> t1; a2 -> new t1 (same SKU); b1 -> bin 1; b1 -> new bin (bin 1 holds b), whose
    # type is reduced from t1 to t1 (t2 has the same volume but a larger index)
    assert sol.bins == [("t1", [("a", 2)]), ("t1", [("a", 2), ("b", 1)]), ("t1", [("b", 1)])]


# ------------------------------------------------------------------------------------------ with real blocks

def test_heuristics_with_blocks():
    """Instances with block lengths from Algorithm 1: every heuristic solution is a solution of the one-dimensional
    problem, its three-dimensional arrangement passes the validator with the same cost, and its cost is at least the
    optimum. With enlarged upper bounds the arrangement with the optimal blocks is still feasible."""
    rng = random.Random(6)
    for _ in range(30):
        inst = rand_instance(rng, 8)
        blocks, X = preprocess(inst, solver="highs")
        opt = solve_milp(inst, X).cost
        rows = [(it, sec, q, lst[q].lam, lst[q].lam if lst[q].lam == INF or rng.random() < 0.5
                 else lst[q].lam + rng.randint(1, 3)) for it, res in blocks.items() for sec, lst in res.items()
                for q in range(1, len(lst))]
        rows = [(it, sec, q, a, a if q == 1 else b) for it, sec, q, a, b in rows]
        for bl in (BlockLengths.from_results(inst, blocks), BlockLengths(inst, rows)):
            prep = Prepared(inst, bl)
            for h in HEURISTICS:
                sol = construct(prep, *h)
                validate(inst, bl, sol)
                check_1d(inst, X, sol)
                assert validate_solution(inst, to_3d(inst, blocks, sol)) == sol.cost >= opt


def test_empty_bins_never_and_reduction_cost():
    """No bin is empty and the reduction never increases the cost (checked also inside construct)."""
    rng = random.Random(7)
    for _ in range(100):
        inst, rows, _ = synthetic(rng, max_skus=20, max_d=30)
        prep = Prepared(inst, BlockLengths(inst, rows))
        for h in HEURISTICS:
            sol = construct(prep, *h)
            assert all(gs for _, gs in sol.bins)
            assert isinstance(sol, Solution1D) and sol.cost == sum(
                next(t.V for t in inst.bin_types if t.id == tid) for tid, _ in sol.bins)
