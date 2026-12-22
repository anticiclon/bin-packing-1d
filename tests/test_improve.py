"""Improvement with the exact model (bindim/improve.py, Section 5 of the working document on the heuristics)."""
import random

import pytest

from bindim.heuristics import HEURISTICS, run
from bindim.improve import _Search, bound_prices, improve, part_cost, part_instance, part_size, upper_X
from bindim.lengths import LOWER, UPPER, BlockLengths, XView
from bindim.lower_bound import lower_bound
from bindim.milp1d import Solution1D, check_1d, num_candidate_bins, run_milp
from oracles import brute_1d
from synthetic import synthetic


def case(rng, **kw):
    inst, rows, _ = synthetic(rng, **kw)
    bl = BlockLengths(inst, rows)
    b = lower_bound(inst, bl, LOWER)
    sol = run(inst, bl, *rng.choice(HEURISTICS), alpha=b.alpha)
    return inst, bl, b, sol


def test_part_instance_and_replacement():
    """Proposition 3: the bins of B solve I(B), whose demands are the items in B, and an optimal solution of I(B)
    (from the model with |J_t| of (9) for z^UB = c(B), checked against an independent dynamic program) can replace
    them."""
    rng = random.Random(11)
    done = 0
    while done < 60:
        inst, bl, _, sol = case(rng, max_skus=4, max_d=4)
        bins = dict(enumerate(sol.bins))
        keys = sorted(rng.sample(sorted(bins), rng.randint(1, len(bins))))
        sub = part_instance(inst, bins, keys)
        Xs = upper_X(sub, bl)
        assert all((k in Xs) == (k in XView(sub, bl, UPPER)) for k in
                   [(s.id, q, t.id) for s in sub.skus for q in range(1, s.nbar + 2) for t in inst.bin_types])
        assert all(Xs[k] == XView(sub, bl, UPPER)[k] for k in Xs)
        for s in sub.skus:
            assert s.d == sum(q for k in keys for sid, q in bins[k][1] if sid == s.id) > 0
        assert {s.id for s in sub.skus} == {sid for k in keys for sid, _ in bins[k][1]}
        cB = part_cost(inst, bins, keys)
        startB = Solution1D(cB, [bins[k] for k in keys])
        check_1d(sub, Xs, startB)
        r = run_milp(sub, Xs, num_candidate_bins(sub, cB), start=startB)
        assert r.outcome == "optimal" and r.solution.cost == brute_1d(sub, Xs) <= cB
        new = Solution1D(sol.cost - cB + r.solution.cost, [bins[k] for k in bins if k not in keys] + r.solution.bins)
        check_1d(inst, XView(inst, bl, UPPER), new)
        done += 1


def test_prices_and_slacks():
    """The prices total z^LB; the slacks are nonnegative and add up to the cost minus z^LB."""
    rng = random.Random(12)
    for _ in range(200):
        inst, bl, b, sol = case(rng, max_skus=12, max_d=15)
        pi = bound_prices(inst, bl, b)
        assert sum(s.d * pi[s.id] for s in inst.skus) == pytest.approx(b.value, rel=1e-12)
        S = _Search(inst, sol, pi)
        vmax = max(t.V for t in inst.bin_types)
        assert min(S.slack.values()) >= -1e-9 * vmax
        assert sum(S.slack.values()) == pytest.approx(sol.cost - b.value, rel=1e-9, abs=1e-9 * vmax)
        assert [k for _, k in S.order] == sorted(S.bins, key=lambda k: (-S.slack[k], k))
        for k in rng.sample(sorted(S.bins), rng.randint(0, len(S.bins))):
            S.examine(k)
        S.reset()
        assert S.open_order == S.order and S.open_order is not S.order


def naive_grow(bins, slack, seed, fits):
    part = [seed]
    while True:
        skus = {sid for k in part for sid, _ in bins[k][1]}
        out = [k for k in bins if k not in part]
        near = [k for k in out if any(sid in skus for sid, _ in bins[k][1])]
        cand = near or out
        if not cand:
            return part
        j = min(cand, key=lambda k: (-slack[k], k))
        if not fits(part + [j]):
            return part
        part.append(j)


def test_growth_rule():
    """The parts coincide with a direct implementation of the growth rule, and the size of the model of I(B) does
    not decrease along the sequence of bins added."""
    rng = random.Random(13)
    for _ in range(150):
        inst, bl, b, sol = case(rng, max_skus=12, max_d=15)
        S = _Search(inst, sol, bound_prices(inst, bl, b))
        sizes = {}

        def size(keys):
            t = tuple(sorted(keys))
            if t not in sizes:
                sizes[t] = part_size(inst, bl, S.bins, list(t))
            return sizes[t]
        seed = rng.choice(sorted(S.bins))
        full = naive_grow(S.bins, S.slack, seed, lambda keys: True)
        seq = [size(full[:i]) for i in range(1, len(full) + 1)]
        assert seq == sorted(seq)
        nu = rng.choice(seq)
        fits = lambda keys: size(keys) <= nu                                  # noqa: E731
        assert S.grow(seed, fits) == naive_grow(S.bins, S.slack, seed, fits)


def test_improve_whole_instance():
    """With no size limit the first part holds every bin, so the search reaches the optimum, then examines every
    bin and stops after one round, the whole instance being within the limit; the costs recorded decrease."""
    rng = random.Random(14)
    for _ in range(25):
        inst, bl, b, sol = case(rng, max_skus=4, max_d=4)
        res = improve(inst, bl, sol, bound_prices(inst, bl, b), nu=10 ** 12, tau=60, T=600)
        assert res.stopped == "examined" and res.solution.cost == brute_1d(inst, upper_X(inst, bl))
        assert res.rounds == 1 and res.nu_final == 10 ** 12 and {p["round"] for p in res.parts} == {1}
        assert all(p["outcome"] == "optimal" and p["bins"] >= 1 for p in res.parts)
        costs = [c for _, c in res.history]
        assert costs[0] == sol.cost and all(x > y for x, y in zip(costs, costs[1:]))
        assert len(costs) - 1 == sum(p["improved"] for p in res.parts) <= 1


def test_improve_small_parts():
    """With a small fixed size limit (factor 1): every part is within the limit, a replacement lowers the cost, the
    final solution is valid and every bin ends examined after one round; with no time the solution is the starting
    one. With the limit doubled at each new round, the first round is the same, and the search ends either with the
    whole instance within the limit of its last round or when the time is used."""
    rng = random.Random(15)
    for _ in range(25):
        inst, bl, b, sol = case(rng, max_skus=8, max_d=8)
        pi = bound_prices(inst, bl, b)
        single = sorted(part_size(inst, bl, dict(enumerate(sol.bins)), [k]) for k in range(len(sol.bins)))
        nu = min(single[len(single) // 2] * 3, 1500)
        res = improve(inst, bl, sol, pi, nu=nu, tau=30, T=600, nu_factor=1)
        assert res.stopped == "examined" and res.solution.cost <= sol.cost and res.rounds == 1 and res.nu_final == nu
        check_1d(inst, XView(inst, bl, UPPER), res.solution)
        assert all(p["nonzeros"] <= nu and p["nu"] == nu and p["outcome"] == "optimal" for p in res.parts)
        assert all((p["found"] is not None and p["found"] < p["start_cost"]) == p["improved"] for p in res.parts)
        costs = [c for _, c in res.history]
        assert costs[-1] == res.solution.cost and all(x > y for x, y in zip(costs, costs[1:]))
        r0 = improve(inst, bl, sol, pi, nu=nu, tau=30, T=0)
        assert r0.stopped == "time" and not r0.parts and r0.solution.bins == [tuple(x) for x in sol.bins]
        assert r0.rounds == 1
        # the limit doubled at each new round
        r2 = improve(inst, bl, sol, pi, nu=nu, tau=30, T=600)
        check_1d(inst, XView(inst, bl, UPPER), r2.solution)
        first = [p for p in r2.parts if p["round"] == 1]
        key = ("bins", "skus", "nonzeros", "outcome", "start_cost", "found", "improved")
        assert [[p[k] for k in key] for p in first] == [[p[k] for k in key] for p in res.parts]
        assert r2.solution.cost <= res.solution.cost and r2.nu_final == nu * 2 ** (r2.rounds - 1)
        assert all(p["nu"] == nu * 2 ** (p["round"] - 1) and p["nonzeros"] <= p["nu"] for p in r2.parts)
        assert [p["round"] for p in r2.parts] == sorted(p["round"] for p in r2.parts)
        assert all(p["outcome"] == "optimal" for p in r2.parts)
        if r2.stopped == "examined":
            whole = dict(enumerate(r2.solution.bins))
            assert part_size(inst, bl, whole, sorted(whole)) <= r2.nu_final
            assert r2.parts[-1]["bins"] == len(r2.solution.bins) and not r2.parts[-1]["improved"]
        else:
            assert r2.stopped == "time"


def test_improve_doubling_reaches_the_whole_instance():
    """From a limit below the size of every seed, the first rounds only skip seeds and double the limit, until the
    parts grow; the search ends with the whole instance within the limit, its last part being the whole solution,
    solved to optimality, so the final cost is the optimum."""
    rng = random.Random(16)
    for _ in range(25):
        inst, bl, b, sol = case(rng, max_skus=4, max_d=4)
        res = improve(inst, bl, sol, bound_prices(inst, bl, b), nu=1, tau=60, T=600)
        assert res.stopped == "examined" and res.rounds > 1 and res.nu_final == 2 ** (res.rounds - 1)
        assert res.skipped >= len(sol.bins)                         # every seed of the first round is skipped
        last = res.parts[-1]
        assert last["bins"] == len(res.solution.bins) and last["outcome"] == "optimal" and not last["improved"]
        assert res.solution.cost == brute_1d(inst, upper_X(inst, bl))
        whole = dict(enumerate(res.solution.bins))
        assert part_size(inst, bl, whole, sorted(whole)) <= res.nu_final


def test_improve_cap_on_the_limit():
    """The limit is not raised above nu_cap: from 1 with the cap 5 the limits are 1, 2, 4 and 5, and the search stops
    with "cap" since every seed exceeds 5 nonzeros; with a cap above the whole instance the search is unchanged."""
    rng = random.Random(17)
    for _ in range(10):
        inst, bl, b, sol = case(rng, max_skus=4, max_d=4)
        pi = bound_prices(inst, bl, b)
        res = improve(inst, bl, sol, pi, nu=1, tau=60, T=600, nu_cap=5)
        assert res.stopped == "cap" and res.rounds == 4 and res.nu_final == 5 and not res.parts
        assert res.skipped == 4 * len(sol.bins) and res.solution.cost == sol.cost
        free = improve(inst, bl, sol, pi, nu=1, tau=60, T=600)
        big = improve(inst, bl, sol, pi, nu=1, tau=60, T=600, nu_cap=10 ** 12)
        assert (big.stopped, big.rounds, big.nu_final, big.solution.cost) == (free.stopped, free.rounds,
                                                                              free.nu_final, free.solution.cost)
