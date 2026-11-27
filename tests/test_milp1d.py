"""Tests of the one-dimensional problem, the MILP of Section 5 and the equivalence theorem."""
import random

from bindim.data import BinType, Instance, SKU, orientations
from bindim.milp1d import check_1d, preprocess, solve, solve_milp
from oracles import brute_1d, oracle_3d


def cubes(m, nB, types):
    A = SKU("A", 10, 10, 10, d=8, n=8, rot=True)
    B = SKU("B", 10, 10, 10, d=4, n=nB, rot=True)
    return Instance(skus=(A, B), bin_types=types, m=m)


T1, T2 = BinType("t1", 40, 20, 20), BinType("t2", 20, 20, 20)


def test_hand_solved():
    # cubes of side 10 in a 20 x 20 cross-section: lambda(q) = 10 ceil(q/4)
    assert solve(cubes(2, 2, (T1, T2)))[0] == 2 * T2.V     # two t2 bins, each with 4 A and 2 B
    assert solve(cubes(1, 2, (T1, T2)))[0] == 3 * T2.V     # m = 1: A alone, B split into two bins
    assert solve(cubes(2, 4, (T1, T2)))[0] == T1.V         # one t1 bin (tie with two t2 bins)
    assert solve(cubes(2, 4, (T1,)))[0] == T1.V


def rand_instance(rng, max_items):
    """Small random instance in which several SKUs usually share bins and the stacking constraint matters."""
    while True:
        skus = tuple(SKU(f"s{k}", rng.randint(2, 4), rng.randint(2, 4), rng.randint(1, 4), d=rng.randint(1, 3),
                         n=rng.randint(1, 2), rot=rng.random() < 0.6) for k in range(rng.randint(2, 3)))
        types = tuple(BinType(f"t{k}", rng.randint(4, 12), rng.randint(2, 6), rng.randint(2, 8))
                      for k in range(rng.randint(1, 2)))
        if len({(t.L, t.W, t.H) for t in types}) < len(types):
            continue
        I = Instance(skus=skus, bin_types=types, m=rng.randint(2, 3))
        fits = all(any(d[0] <= t.L and d[1] <= t.W and d[2] <= t.H for t in types for d in orientations(s.l, s.w, s.h, s.rot))
                   for s in skus)
        if fits and sum(s.d for s in skus) <= max_items:
            return I


def test_milp_against_dynamic_programming():
    rng = random.Random(11)
    for _ in range(80):
        I = rand_instance(rng, 8)
        blocks, X = preprocess(I, solver="highs")
        sol = solve_milp(I, X)
        check_1d(I, X, sol)
        assert sol.cost == brute_1d(I, X)
        J = {t.id: sum(s.d for s in I.skus) for t in I.bin_types}      # more candidate bins: same optimum
        assert solve_milp(I, X, J).cost == sol.cost


def test_equivalence_theorem():
    """Theorem 4.1: the direct three-dimensional model and the decomposition give the same optimal value."""
    rng = random.Random(12)
    for _ in range(80):
        I = rand_instance(rng, 6)
        assert solve(I, solver="highs")[0] == oracle_3d(I)
