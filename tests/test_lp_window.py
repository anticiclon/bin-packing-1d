import importlib.util
import os
import random

from bindim.block import INF, SolverIncomplete, algorithm1, lb_vol, section, sums
from bindim.data import catalog


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), "..", rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lw = _load("lp_window", "experiments/lp_bound/lp_window.py")
run = _load("run_algorithm1", "scripts/run_algorithm1.py")


def _windows_ok(items, LB, N):
    """Every window [a, b) with b - a < LB contains entirely at most N(b - a) items of the block."""
    starts = sorted({u.x for u in items})
    ends = sorted({u.x + u.dx for u in items})
    for a in starts:
        for b in ends:
            if a < b and b - a < LB:
                inside = sum(1 for u in items if u.x >= a and u.x + u.dx <= b)
                if inside > N(b - a):
                    return False
    return True


def test_window_cuts_are_valid():
    """With exact lambda(k), k < q: the optimal block satisfies every window cut, the strengthened relaxation never
    closes a case with lambda(q) <= bar X, and a closure always means lambda(q) = UB."""
    rng = random.Random(21)
    Lbar = max(t.L for t in catalog("DS-4"))
    tested = closed = 0
    while tested < 30:
        it = (rng.randint(1, 6), rng.randint(1, 6), rng.randint(1, 6), rng.random() < 0.6)
        W, H, qbar = rng.randint(4, 10), rng.randint(4, 10), rng.randint(3, 7)
        sec = section(*it, W, H)
        if sec is None:
            continue
        res = algorithm1(it, qbar, [(W, H)], Lbar, solver="gurobi")[(W, H)]
        q = rng.randint(2, qbar)
        lam = res[q].lam
        if lam == INF:
            continue
        lv = lb_vol(sec, it[0] * it[1] * it[2], qbar, Lbar)[q]
        LB = max(lv, res[q - 1].lam)
        if LB >= lam:
            continue                                   # a gap, as in the unfinished blocks
        S = [int(x) for x in sums(sec.DX, 3 * lam, q) if LB <= x]
        UB = lam if rng.random() < 0.5 else rng.choice([x for x in S if x > lam] or [lam])
        case = dict(dataset="DS-4", type=it, W=W, H=H, q=q, LB=LB, UB=UB,
                    lam_prev=[int(res[k].lam) for k in range(1, q)])
        N = lw.window_capacity(case["lam_prev"], LB)
        assert _windows_ok(res[q].items, LB, N)
        out = lw.run_case(case, threads=1, rounds=3, max_cuts=50, log=lambda s: None, quiet=True)
        if out["status_build"] != "built":
            assert out["status_build"] == "infeasible" and lam == UB
            continue
        fits = lam <= out["Xbar"]
        if fits:
            assert out["result"] != "closed"
            assert all(r["lp_dual_bound"] >= q - 1e-6 for r in out["rounds"] if "lp_dual_bound" in r)
        if out["result"] == "closed":
            assert lam == UB
            closed += 1
        tested += 1


def test_window_cuts_added():
    """A case where the relaxation solution violates window cuts: they are added, and the dual bound stays at least q
    because a block of q items fits in bar X (lambda(7) = 12 <= bar X = 20)."""
    it, W, H, q, LB = (4, 8, 6, True), 10, 14, 7, 10
    Lbar = max(t.L for t in catalog("DS-4"))
    res = algorithm1(it, q, [(W, H)], Lbar, solver="gurobi")[(W, H)]
    assert res[q].lam == 12
    case = dict(dataset="DS-4", type=it, W=W, H=H, q=q, LB=LB, UB=22, lam_prev=[res[k].lam for k in range(1, q)])
    out = lw.run_case(case, threads=1, rounds=3, max_cuts=50, log=lambda s: None, quiet=True)
    assert out["Xbar"] == 20 and out["result"] != "closed"
    assert out["rounds"][0]["violated_added"] > 0 and out["rounds"][-1]["cuts"] > 0
    assert all(r["lp_dual_bound"] >= q - 1e-6 for r in out["rounds"])


def test_unfinished_cases_from_run_files(tmp_path):
    """The cases are read back from the files written by run_algorithm1.py, with the exact lambda(k), k < q."""
    it, secs, Lbar, qbar = (3, 5, 5, False), [(8, 7), (11, 15), (4, 7)], 34, 6
    ref = algorithm1(it, qbar, secs, Lbar, solver="gurobi")
    e = SolverIncomplete("model too large: 1 nonzeros")
    e.partial = {(11, 15): ref[(11, 15)][1:], (8, 7): ref[(8, 7)][1:4]}
    e.case = dict(W=8, H=7, q=4, LB=9, UB=INF)
    run.record_unfinished(str(tmp_path), "DS-4_0000of0001", "DS-4", it, qbar, e)
    cases = lw.unfinished_cases(str(tmp_path))
    assert len(cases) == 1
    c = cases[0]
    assert (c["type"], c["W"], c["H"], c["q"], c["LB"], c["UB"]) == (it, 8, 7, 4, 9, INF)
    assert c["lam_prev"] == [ref[(8, 7)][k].lam for k in range(1, 4)]
