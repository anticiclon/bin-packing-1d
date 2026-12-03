"""Tests of the block problem (Sections 4.2-4.3) and Algorithm 1."""
import itertools
import random

import numpy as np
import pytest

from bindim.block import INF, algorithm1, layered, lb_vol, section, sums
from bindim.data import SKU
from bindim.validate import validate_block
from oracles import bigM_lambda, brute_lambda


def rand_type(rng, lo, hi):
    return (rng.randint(lo, hi), rng.randint(lo, hi), rng.randint(lo, hi), rng.random() < 0.6)


def lams(res):
    return {s: [r.lam for r in v[1:]] for s, v in res.items()}


# ------------------------------------------------------------------------------- building blocks

def test_sums_against_enumeration():
    rng = random.Random(1)
    for _ in range(300):
        D = [rng.randint(1, 12) for _ in range(rng.randint(1, 3))]
        M = rng.randint(0, 40)
        k = rng.choice([None, 0, 1, 2, 3, 5])
        kk = 40 if k is None else k
        ref = {sum(c) for r in range(kk + 1) for c in itertools.combinations_with_replacement(D, r) if sum(c) <= M}
        assert list(sums(D, M, k)) == sorted(ref)


def test_grid_points_detect_overlap():
    """Lemma 4.4: two boxes overlap iff they share a point whose coordinates are coordinates of their corners."""
    rng = random.Random(2)
    for _ in range(3000):
        b = [(tuple(rng.randint(0, 6) for _ in range(3)), tuple(rng.randint(1, 4) for _ in range(3))) for _ in range(2)]
        direct = all(b[0][0][a] < b[1][0][a] + b[1][1][a] and b[1][0][a] < b[0][0][a] + b[0][1][a] for a in range(3))
        G = [sorted({b[0][0][a], b[1][0][a]}) for a in range(3)]
        inside = lambda r, bx: all(bx[0][a] <= r[a] < bx[0][a] + bx[1][a] for a in range(3))
        grid = any(inside(r, b[0]) and inside(r, b[1]) for r in itertools.product(*G))
        assert direct == grid


# ------------------------------------------------------------------------------- oracles

def test_against_brute_force():
    rng = random.Random(3)
    for _ in range(60):
        it = rand_type(rng, 1, 4)
        W, H, Lbar, qbar = rng.randint(1, 6), rng.randint(1, 6), rng.randint(3, 9), rng.randint(1, 4)
        res = algorithm1(it, qbar, [(W, H)], Lbar, solver="highs")
        for q in range(1, qbar + 1):
            assert res[(W, H)][q].lam == brute_lambda(*it, W, H, q, Lbar), (it, W, H, Lbar, q)


def test_against_bigM_formulation():
    rng = random.Random(4)
    for _ in range(40):
        it = rand_type(rng, 2, 9)
        W, H, Lbar, qbar = rng.randint(3, 15), rng.randint(3, 15), rng.randint(10, 40), rng.randint(1, 5)
        res = algorithm1(it, qbar, [(W, H)], Lbar, solver="gurobi")
        for q in range(1, qbar + 1):
            assert res[(W, H)][q].lam == bigM_lambda(*it, W, H, q, Lbar), (it, W, H, Lbar, q)


def test_variants_and_solvers_agree():
    """Same block lengths with and without bounds, meet-in-the-middle reduction and reuse of equivalent
    cross-sections, and with Gurobi and HiGHS."""
    rng = random.Random(5)
    for _ in range(25):
        it = rand_type(rng, 2, 9)
        secs = list({(rng.randint(3, 16), rng.randint(3, 16)) for _ in range(3)})
        Lbar, qbar = rng.randint(12, 30), rng.randint(1, 6)
        ref = lams(algorithm1(it, qbar, secs, Lbar, solver="gurobi"))
        assert lams(algorithm1(it, qbar, secs, Lbar, solver="highs")) == ref
        assert lams(algorithm1(it, qbar, secs, Lbar, solver="highs", use_bounds=False)) == ref
        assert lams(algorithm1(it, qbar, secs, Lbar, solver="highs", use_mim=False)) == ref
        assert lams(algorithm1(it, qbar, secs, Lbar, solver="highs", use_cache=False)) == ref
        assert lams(algorithm1(it, qbar, secs, Lbar, solver="highs", use_guillotine=False)) == ref
        assert lams(algorithm1(it, qbar, secs, Lbar, solver="highs", use_concat=False)) == ref
        assert lams(algorithm1(it, qbar, secs, Lbar, solver="gurobi", use_lp=False)) == ref


def test_concatenation_bound():
    """The concatenation of optimal blocks is used as upper bound and gives the same block lengths (its blocks are
    validated inside algorithm1). In small random cases it is rarely needed, so a case where it is used is fixed;
    the agreement on random cases is checked in test_variants_and_solvers_agree."""
    case = ((3, 5, 5, False), 8, [(8, 7), (11, 15), (4, 7)], 34)
    for guillotine in (True, False):
        res = algorithm1(*case, solver="gurobi", use_guillotine=guillotine)
        assert any("concat" in r.method for lst in res.values() for r in lst[1:])
        assert lams(res) == lams(algorithm1(*case, solver="gurobi", use_guillotine=guillotine, use_concat=False))


def test_partial_results_on_failure(monkeypatch):
    """When a block model cannot be solved, the exception carries the block lengths computed before it (equal to
    those of a complete run) and the block that failed, with its bounds."""
    import bindim.block as blk
    from bindim.block import SolverIncomplete
    from bindim.data import SKU
    from bindim.validate import validate_block
    rng = random.Random(13)
    original = blk.decide_block
    tested = 0
    for _ in range(40):
        it = rand_type(rng, 2, 9)
        secs = list({(rng.randint(3, 16), rng.randint(3, 16)) for _ in range(3)})
        Lbar, qbar = rng.randint(12, 40), rng.randint(2, 8)
        calls = []
        monkeypatch.setattr(blk, "decide_block", lambda *a, **k: calls.append(a) or original(*a, **k))
        ref = algorithm1(it, qbar, secs, Lbar, solver="gurobi")
        if len(calls) < 2:
            continue
        fail_at = rng.randint(2, len(calls))                          # the failing call is not the first one
        failed = []

        def fake(*a, **k):
            failed.append(a)
            if len(failed) == fail_at:
                raise SolverIncomplete("test")
            return original(*a, **k)
        monkeypatch.setattr(blk, "decide_block", fake)
        with pytest.raises(SolverIncomplete) as ei:
            algorithm1(it, qbar, secs, Lbar, solver="gurobi")
        sec, q, LB, UB = failed[-1][:4]
        e = ei.value
        assert e.case == dict(W=sec.W, H=sec.H, q=q, LB=LB, UB=UB)
        assert len(e.partial[(sec.W, sec.H)]) == q - 1
        t = SKU("item", *it[:3], d=qbar, n=qbar, rot=it[3])
        for (W, H), lst in e.partial.items():
            assert len(lst) == (q - 1 if (W, H) == (sec.W, sec.H) else qbar)
            for k, r in enumerate(lst, start=1):
                assert r.lam == ref[(W, H)][k].lam
                if r.lam != INF:
                    assert validate_block(t, r.items, k, int(r.lam), W, H) == r.lam
        tested += 1
    monkeypatch.setattr(blk, "decide_block", original)
    assert tested >= 10


# ------------------------------------------------------------------------------- properties

def test_properties():
    rng = random.Random(6)
    for _ in range(40):
        it = rand_type(rng, 2, 9)
        secs = list({(rng.randint(3, 18), rng.randint(3, 18)) for _ in range(4)})
        Lbar, qbar = rng.randint(12, 40), rng.randint(2, 7)
        res = algorithm1(it, qbar, secs, Lbar, solver="highs")
        L = lams(res)
        for (W, H), lam in L.items():
            sec = section(*it, W, H)
            assert all(a <= b for a, b in zip(lam, lam[1:]))                                  # Prop. 4.1(b)
            if sec is None:
                assert all(x == INF for x in lam)
                continue
            q1 = min(d[0] for d in sec.O)
            assert lam[0] == (q1 if q1 <= Lbar else INF)                                     # q = 1
            g, lbv = layered(sec, qbar).g, lb_vol(sec, it[0] * it[1] * it[2], qbar, Lbar)
            for q, x in enumerate(lam, start=1):
                if x != INF:
                    assert x in set(sums(sec.DX, x, q))                                       # Lemma 4.2
                    assert lbv[q] <= x <= g[q]                                                # Prop. 4.3
                else:
                    assert g[q] > Lbar
            for (W2, H2), lam2 in L.items():                                                  # Prop. 4.1(c)
                if W2 >= W and H2 >= H:
                    assert all(a <= b for a, b in zip(lam2, lam))


def test_symmetries_and_scaling():
    rng = random.Random(7)
    for _ in range(25):
        l, w, h, rot = rand_type(rng, 2, 8)
        W, H, Lbar, qbar = rng.randint(3, 14), rng.randint(3, 14), rng.randint(10, 30), rng.randint(1, 5)
        ref = lams(algorithm1((l, w, h, rot), qbar, [(W, H)], Lbar, solver="highs"))[(W, H)]
        if rot:
            for perm in itertools.permutations((l, w, h)):
                assert lams(algorithm1((*perm, True), qbar, [(W, H)], Lbar, solver="highs"))[(W, H)] == ref
            assert lams(algorithm1((l, w, h, True), qbar, [(H, W)], Lbar, solver="highs"))[(H, W)] == ref
        else:
            assert lams(algorithm1((w, l, h, False), qbar, [(W, H)], Lbar, solver="highs"))[(W, H)] == ref
        c = rng.randint(2, 5)
        sc = lams(algorithm1((c * l, c * w, c * h, rot), qbar, [(c * W, c * H)], c * Lbar, solver="highs"))[(c * W, c * H)]
        assert sc == [x * c if x != INF else INF for x in ref]


def test_untrusted_solver_answers(monkeypatch):
    """A block reported by the solver is never accepted without validation: an overlapping set of placements is
    rejected by the validator, and fewer distinct placements than q stop the computation."""
    import bindim.block as blk
    from bindim.block import SolverIncomplete
    from bindim.validate import InvalidSolution

    def overlapping(A_pts, nv, q, *a):
        pair = list(A_pts.tocsr()[0].indices[:2])              # two placements covering a common grid point
        rest = [j for j in range(nv) if j not in pair][:q - 2]
        return "fits", pair + rest

    def too_few(A_pts, nv, q, *a):
        return "fits", [0] * q
    rng = random.Random(9)
    tested = 0
    while tested < 10:
        it = rand_type(rng, 1, 4)
        W, H, Lbar, qbar = rng.randint(2, 6), rng.randint(2, 6), rng.randint(4, 9), rng.randint(2, 4)
        sec = blk.section(*it, W, H)
        if sec is None:
            continue
        bm = blk.build_block_model(sec, qbar, 0, INF, Lbar)
        if bm.status != "built" or bm.A_pts.shape[0] == 0 or len(bm.var) < qbar:
            continue
        for fake, exc in ((overlapping, InvalidSolution), (too_few, SolverIncomplete)):
            monkeypatch.setattr(blk, "_decide", fake)
            with pytest.raises(exc):
                blk.algorithm1(it, qbar, [(W, H)], Lbar, solver="highs", use_bounds=False, use_lp=False)
        tested += 1


def test_decision_and_single_layer():
    """decide_block agrees with the exhaustive optimum, with and without the linear relaxation, in particular when
    bar X is below twice the smallest X-extent and every item is moved to x = 0 (single layer)."""
    from bindim.block import build_block_model, decide_block
    rng = random.Random(10)
    single = tested = 0
    while tested < 60:
        it = rand_type(rng, 1, 5)
        W, H, Lbar, q = rng.randint(2, 8), rng.randint(2, 8), rng.randint(4, 12), rng.randint(1, 5)
        sec = section(*it, W, H)
        if sec is None:
            continue
        UB = rng.randint(1, 2 * min(sec.DX) + 1) if rng.random() < 0.7 else INF
        lam = brute_lambda(*it, W, H, q, Lbar)
        bm = build_block_model(sec, q, 0, UB, Lbar)
        for solver in ("highs", "gurobi"):
            for use_lp in (True, False):
                dr = decide_block(sec, q, 0, UB, Lbar, solver=solver, use_lp=use_lp)
                if bm.status == "empty":
                    assert dr.status == "empty"
                else:
                    assert (dr.status == "fits") == (lam <= bm.Xbar)
                    if dr.status == "fits":
                        t = SKU("item", *it[:3], d=q, n=q, rot=it[3])
                        assert lam <= validate_block(t, dr.items, q, bm.Xbar, W, H) <= bm.Xbar
        if bm.status == "built" and bm.Xbar < 2 * min(d[0] for d in sec.O if d[0] <= bm.Xbar):
            assert set(bm.var[:, 1]) == {0}
            single += 1
        tested += 1
    assert single >= 10


def test_guillotine_construction():
    """The guillotine construction is a valid packing: never below the exhaustive optimum, rebuilt and validated,
    and never worse than the layered construction."""
    from bindim.block import guillotine, guillotine_packing, guillotine_ub, TYPE_ID
    from bindim.data import SKU
    from bindim.validate import validate_block
    rng = random.Random(10)
    for _ in range(80):
        it = rand_type(rng, 1, 4)
        W, H, Lbar, qbar = rng.randint(1, 6), rng.randint(1, 6), rng.randint(3, 12), rng.randint(1, 5)
        sec = section(*it, W, H)
        if sec is None:
            continue
        G = guillotine(sec, Lbar)
        g = layered(sec, qbar).g
        for q in range(1, qbar + 1):
            ub = guillotine_ub(G, q)
            assert ub <= g[q] or g[q] > Lbar          # the tables only cover lengths up to Lbar
            if ub != INF:
                assert ub >= brute_lambda(*it, W, H, q, Lbar)
                items = guillotine_packing(sec, G, q)
                t = SKU(TYPE_ID, *it[:3], d=q, n=q, rot=it[3])
                assert validate_block(t, items, q, ub, W, H) == ub


def test_guillotine_closes_real_case():
    """Regression: a large DS-4 case that the guillotine construction solves exactly (upper = lower bound)."""
    from bindim.block import guillotine, guillotine_ub
    sec = section(480, 1240, 600, True, 6000, 5500)
    G = guillotine(sec, 2880)
    assert guillotine_ub(G, 247) == 2760 == lb_vol(sec, 480 * 1240 * 600, 247, 5700)[247]
