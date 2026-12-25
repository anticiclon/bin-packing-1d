"""The parallel variant of the improvement with the exact model (bindim/improve.py, Section 8 of the design of the
pilot): with one worker it solves the parts of the sequential search; with several, the parts in progress never share
a bin, every replacement is valid and the saved solutions are those of the record; a worker that cannot open its
environment stops the run at its start."""
import random

import pytest

from bindim.heuristics import HEURISTICS, run
from bindim.improve import _Workers, bound_prices, improve, part_size
from bindim.lengths import LOWER, UPPER, BlockLengths, XView
from bindim.lower_bound import lower_bound
from bindim.milp1d import check_1d
from synthetic import synthetic

KEY = ("round", "nu", "bins", "skus", "items", "nonzeros", "outcome", "start_cost", "found", "improved", "open")


def case(rng, **kw):
    inst, rows, _ = synthetic(rng, **kw)
    bl = BlockLengths(inst, rows)
    b = lower_bound(inst, bl, LOWER)
    sol = run(inst, bl, *rng.choice(HEURISTICS), alpha=b.alpha)
    single = sorted(part_size(inst, bl, dict(enumerate(sol.bins)), [k]) for k in range(len(sol.bins)))
    return inst, bl, b, sol, min(single[len(single) // 2] * 3, 1500)


def ticks():
    c = [0]

    def clock():
        c[0] += 1
        return c[0]
    return clock


def failing_startup():
    raise RuntimeError("no licence for this worker")


def test_one_worker_gives_the_sequential_search():
    rng = random.Random(31)
    done = 0
    while done < 6:
        inst, bl, b, sol, nu = case(rng, max_skus=10, max_d=10)
        if len(sol.bins) < 4:
            continue
        pi = bound_prices(inst, bl, b)
        seq = improve(inst, bl, sol, pi, nu=nu, tau=30, T=10 ** 9, clock=ticks())
        par = improve(inst, bl, sol, pi, nu=nu, tau=30, T=10 ** 9, clock=ticks(), workers=1)
        assert [[p[k] for k in KEY] for p in par.parts] == [[p[k] for k in KEY] for p in seq.parts]
        assert par.solution.bins == seq.solution.bins and par.stopped == seq.stopped and par.rounds == seq.rounds
        assert par.skipped == seq.skipped and [c for _, c in par.history] == [c for _, c in seq.history]
        assert all(p["worker"] == 0 for p in par.parts)
        done += 1


def test_several_workers():
    """Parts sent while another is in progress (by the order of the readings of the clock, one unit each) share no
    bin with it, at most k parts are in progress at once, the costs recorded decrease, every saved solution is valid
    and costs what the record gives at its time, and the final solution is valid."""
    rng = random.Random(32)
    overlaps = done = 0
    while done < 6:
        inst, bl, b, sol, nu = case(rng, max_skus=12, max_d=12)
        if len(sol.bins) < 6:
            continue
        pi = bound_prices(inst, bl, b)
        saved = {}
        cps = list(range(0, 4000, 13))
        res = improve(inst, bl, sol, pi, nu=nu, tau=30, T=10 ** 9, clock=ticks(), workers=3, checkpoints=cps,
                      on_checkpoint=lambda c, s: saved.setdefault(c, s))
        check_1d(inst, XView(inst, bl, UPPER), res.solution)
        assert res.stopped in ("examined", "cap") and res.solution.cost <= sol.cost
        ps = res.parts
        assert all(0 <= p["worker"] < 3 and p["started"] < p["seconds"] for p in ps)
        for p in ps:
            at_start = [q for q in ps if q["started"] <= p["started"] < q["seconds"]]
            assert p in at_start and len(at_start) <= 3 and len({q["worker"] for q in at_start}) == len(at_start)
            during = [q for q in ps if q is not p and q["started"] < p["seconds"] and p["started"] < q["seconds"]]
            for q in during:
                assert q["round"] == p["round"] and not set(p["keys"]) & set(q["keys"])
            overlaps += len(during)
        assert [p["seconds"] for p in ps] == sorted(p["seconds"] for p in ps)
        costs = [c for _, c in res.history]
        assert costs[0] == sol.cost and costs[-1] == res.solution.cost and all(x > y for x, y in zip(costs, costs[1:]))
        assert sum(p["improved"] for p in ps) == len(costs) - 1
        assert all((p["found"] is not None and p["found"] < p["start_cost"]) == p["improved"] for p in ps)
        for c in res.checkpoints:
            check_1d(inst, XView(inst, bl, UPPER), saved[c["at"]])
            assert saved[c["at"]].cost == c["cost"] == [z for t, z in res.history if t <= c["at"]][-1]
        if res.stopped == "examined":
            assert res.final_open == 0
        done += 1
    assert overlaps > 0


def test_time_limit_and_arguments():
    rng = random.Random(33)
    inst, bl, b, sol, nu = case(rng, max_skus=8, max_d=8)
    pi = bound_prices(inst, bl, b)
    r0 = improve(inst, bl, sol, pi, nu=nu, tau=30, T=0, workers=2)
    assert r0.stopped == "time" and not r0.parts and r0.solution.bins == [tuple(x) for x in sol.bins]
    for bad in (0, 1.5, -2):
        with pytest.raises(ValueError):
            improve(inst, bl, sol, pi, nu=nu, tau=30, T=10, workers=bad)


def test_a_worker_without_environment_stops_the_run():
    with pytest.raises(RuntimeError, match="could not start 2 workers.*no licence"):
        _Workers(2, 1, startup=failing_startup)
