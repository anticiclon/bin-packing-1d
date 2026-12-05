"""Tests of the lower bound (lower_bound.py): prices, admissibility, maximum pattern price, weights and validity."""
import random
from fractions import Fraction

import numpy as np

from bindim.data import BinType, Instance, SKU
from bindim.lengths import INF, LOWER, UPPER, BlockLengths
from bindim.lower_bound import PRICE_SAFETY, PriceData, lower_bound, max_pattern_price, optimize_weights
from bindim.milp1d import preprocess, solve_milp
from oracles import brute_1d, exact_prices, pattern_lp, patterns
from synthetic import X_dict, exact_X, synthetic
from test_milp1d import rand_instance


def sku_prices(pd, P):
    return {s.id: P[pd.key_of_sku[i]] for i, s in enumerate(pd.inst.skus)}


def test_prices_exact():
    """pi(alpha) per key equals the exact rational value up to rounding, for random weights."""
    rng = random.Random(21)
    for _ in range(150):
        inst, rows, _ = synthetic(rng)
        bl = BlockLengths(inst, rows)
        for which in (LOWER, UPPER):
            pd = PriceData(inst, bl, which)
            X = X_dict(inst, bl, which)
            alpha = [rng.choice([0.0, 1.0, rng.random()]) for _ in inst.bin_types]
            ex = exact_prices(inst, X, {t.id: a for t, a in zip(inst.bin_types, alpha)})
            got = sku_prices(pd, pd.prices(alpha))
            for sid, v in ex.items():
                assert abs(Fraction(got[sid]) - v) <= Fraction(1, 10 ** 14) * v


def test_admissible_after_safety():
    """Proposition 2: with the safety factor, the computed prices satisfy (1) for every pattern, in exact arithmetic."""
    rng = random.Random(22)
    for _ in range(150):
        inst, rows, _ = synthetic(rng, max_skus=6, max_d=6)
        bl = BlockLengths(inst, rows)
        pd = PriceData(inst, bl, LOWER)
        X = X_dict(inst, bl, LOWER)
        alpha = [rng.random() for _ in inst.bin_types]
        pr = {k: Fraction(v) for k, v in sku_prices(pd, pd.prices(alpha) * (1.0 - PRICE_SAFETY)).items()}
        for t in inst.bin_types:
            for p in patterns(inst, X, t):
                assert sum(pr[s] * q for s, q in p) <= t.V


def test_max_pattern_price():
    """Phi_t by the dynamic program (with both reductions and Lemma 1) equals the maximum over all patterns, also
    when many SKUs share an item type and bar n_s (multiplicities in Lemma 1)."""
    rng = random.Random(23)
    for it in range(250):
        inst, rows, _ = synthetic(rng, max_skus=9 if it % 2 else 4, max_d=6)
        if it % 3 == 0:                                       # many identical SKUs
            s0 = inst.skus[0]
            inst = Instance(skus=tuple(SKU(f"c{k}", s0.l, s0.w, s0.h, s0.d, s0.n, s0.rot) for k in range(7)) + inst.skus,
                            bin_types=inst.bin_types, m=inst.m)
        bl = BlockLengths(inst, rows)
        for which in (LOWER, UPPER):
            pd = PriceData(inst, bl, which)
            X = X_dict(inst, bl, which)
            P = np.array([rng.choice([1.0, 2.0, rng.random() * 10]) for _ in pd.pos])   # ties are frequent
            pr = sku_prices(pd, P)
            for k, t in enumerate(inst.bin_types):
                best = max((sum(pr[s] * q for s, q in p) for p in patterns(inst, X, t)), default=0.0)
                got = max_pattern_price(pd, k, P)
                assert abs(got - best) <= 1e-12 * max(1.0, best), (got, best)


def test_weights_and_bound():
    """The optimized weights are at least as good as any common weight on a grid; the bound is valid: it does not
    exceed the linear relaxation of the pattern formulation nor the optimum, computed with lambda* >= lambda^-."""
    rng = random.Random(24)
    for it in range(80):
        inst, rows, lam = synthetic(rng, max_skus=3, max_d=4, max_types=2)
        bl = BlockLengths(inst, rows)
        pd = PriceData(inst, bl, LOWER)
        alpha, _ = optimize_weights(pd)
        z = pd.total(pd.prices(alpha))
        nT = len(inst.bin_types)
        for a in np.linspace(0, 1, 21):
            assert z >= pd.total(pd.prices([a] * nT)) * (1 - 1e-5)      # golden section tolerance 1e-6 in alpha
        b = lower_bound(inst, bl)
        assert b.value >= b.unscaled > 0 and b.gamma <= 1 + 1e-12
        lp = pattern_lp(inst, X_dict(inst, bl, LOWER))
        assert b.value <= lp * (1 + 1e-9)
        assert b.value <= brute_1d(inst, exact_X(inst, lam))


def test_bound_with_blocks():
    """With block lengths from Algorithm 1 (and with smaller lower bounds), the bound does not exceed the optimum."""
    rng = random.Random(25)
    for _ in range(30):
        inst = rand_instance(rng, 8)
        blocks, X = preprocess(inst, solver="highs")
        opt = solve_milp(inst, X).cost
        exact = BlockLengths.from_results(inst, blocks)
        rows = [(it, sec, q, lst[q].lam if q == 1 or lst[q].lam == INF else max(1, lst[q].lam - rng.randint(0, 3)),
                 lst[q].lam) for it, res in blocks.items() for sec, lst in res.items() for q in range(1, len(lst))]
        for bl in (exact, BlockLengths(inst, rows)):
            b = lower_bound(inst, bl)
            assert 0 < b.value <= opt
            assert b.value <= pattern_lp(inst, X_dict(inst, bl, LOWER)) * (1 + 1e-9)


def test_scaling_example():
    """Hand example: one bin type of length 10 and volume 1000, m = 2; SKU a with X(1) = 6, d = 2 (one item per bin);
    SKU b with X(1) = 1, d = 1. Optimum: two bins (2000). With alpha = 1, pi_a = 600, pi_b = 100, so z^LB = 1300;
    the best pattern is {a, b} with price 700, gamma = 0.7, and the scaled bound is 1300 / 0.7 = 1857.14...
    The optimized weight maximizes the unscaled bound z = 1500 - 200 alpha, so alpha = 0, pi_a = pi_b = 500 and
    gamma = 1: the bound is 1500."""
    t = BinType("t", 10, 10, 10)
    a, b = SKU("a", 6, 1, 1, d=2, n=1, rot=False), SKU("b", 1, 1, 1, d=1, n=1, rot=False)
    inst = Instance(skus=(a, b), bin_types=(t,), m=2)
    bl = BlockLengths(inst, [(a.item_type, (10, 10), 1, 6, 6), (b.item_type, (10, 10), 1, 1, 1)])
    r = lower_bound(inst, bl, alpha=[1.0])
    # the safety factors lower the values by a relative 1e-9 at most
    assert abs(r.unscaled - 1300) < 1e-8 * 1300 and abs(r.gamma - 0.7) < 1e-10 and abs(r.value - 1300 / 0.7) < 1e-8 * 1300 / 0.7
    assert r.unscaled <= 1300 and r.value <= 1300 / 0.7
    r = lower_bound(inst, bl)
    assert r.alpha[0] < 1e-5 and abs(r.unscaled - 1500) < 1e-2 and abs(r.value - 1500) < 1e-2
