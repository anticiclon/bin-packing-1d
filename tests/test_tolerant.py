"""Tests of the tolerant and bounds-only modes of Algorithm 1, of the values of earlier runs (seeds), and of the
scripts run_algorithm1.py and combine.py with intervals."""
import csv
import importlib.util
import os
import random
import sys

import pytest

import bindim.block as blk
from bindim.block import INF, SolverIncomplete, algorithm1, sums
from bindim.data import SKU, load_instance
from bindim.heuristics import HEURISTICS, Prepared, construct, validate
from bindim.lengths import LOWER, UPPER, BlockLengths, read_rows
from bindim.lower_bound import lower_bound
from bindim.validate import validate_block

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_spec = importlib.util.spec_from_file_location("run_algorithm1", os.path.join(ROOT, "scripts", "run_algorithm1.py"))
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)
ORIGINAL = blk.decide_block


def rand_case(rng, qmax=8, Lmin=12):
    it = (rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9), rng.random() < 0.6)
    secs = list({(rng.randint(3, 16), rng.randint(3, 16)) for _ in range(3)})
    return it, rng.randint(2, qmax), secs, rng.randint(Lmin, 40)


def logged(monkeypatch, calls, fail=None, raised=None):
    """decide_block that records (W, H, q) in `calls` and raises SolverIncomplete at the call numbers
    fail[(W, H, q)] (counted per key); `raised` records whether each call raised."""
    count = {}

    def fake(*a, **k):
        key = (a[0].W, a[0].H, a[1])
        count[key] = count.get(key, 0) + 1
        calls.append(key)
        boom = fail is not None and count[key] == fail.get(key)
        if raised is not None:
            raised.append(boom)
        if boom:
            raise SolverIncomplete("test")
        return ORIGINAL(*a, **k)
    monkeypatch.setattr(blk, "decide_block", fake)


def contains(r, ref, t, q, W, H, qbar):
    """r is consistent with the exact value ref: exact and equal, or an interval [lo, lam] that contains it."""
    if r.lo is None:
        assert r.lam == ref
    else:
        assert r.lo < r.lam and r.lo <= ref <= r.lam and r.lo != INF
        assert r.lo in sums(sorted({d[0] for d in blk.section(*t, W, H).O}), r.lo, q)     # min Lambda (Lemma 4.2)
    if r.items is not None:
        assert validate_block(SKU("item", *t[:3], d=qbar, n=qbar, rot=t[3]), r.items, q, int(r.lam), W, H) == r.lam


@pytest.mark.parametrize("max_failures", [1, 2])
def test_tolerant_mode(monkeypatch, max_failures):
    """Blocks whose model fails get intervals that contain the exact value; exact values are unchanged; no model is
    solved in a cross-section after max_failures failures in it."""
    rng = random.Random(31 + max_failures)
    intervals = 0
    for _ in range(60):
        it, qbar, secs, Lbar = rand_case(rng)
        calls = []
        logged(monkeypatch, calls)
        ref = algorithm1(it, qbar, secs, Lbar, solver="gurobi")
        per = {}
        for key in calls:
            per[key] = per.get(key, 0) + 1
        if not per:
            continue
        fail = {key: rng.randint(1, n) for key, n in per.items() if rng.random() < 0.5}
        calls, raised = [], []
        logged(monkeypatch, calls, fail, raised)
        res = algorithm1(it, qbar, secs, Lbar, solver="gurobi", mode="tolerant", max_failures=max_failures)
        failed = {}
        for key, boom in zip(calls, raised):
            assert failed.get(key[:2], 0) < max_failures, "model solved after the allowed failures"
            failed[key[:2]] = failed.get(key[:2], 0) + boom
        for sec, lst in res.items():
            for q in range(1, qbar + 1):
                contains(lst[q], ref[sec][q].lam, it, q, *sec, qbar)
                intervals += lst[q].lo is not None
    monkeypatch.setattr(blk, "decide_block", ORIGINAL)
    assert intervals >= 10


def test_bounds_mode(monkeypatch):
    """Without models, every block gets an exact value or an interval that contains the exact value. (A block closed
    by the bounds in the exact run may get an interval here, since its lower bound uses intervals of other blocks.)"""
    rng = random.Random(33)
    intervals = exact = 0
    for _ in range(400):
        it, qbar, secs, Lbar = rand_case(rng, qmax=10, Lmin=8)     # also intervals without a known packing
        monkeypatch.setattr(blk, "decide_block", ORIGINAL)
        ref = algorithm1(it, qbar, secs, Lbar, solver="highs")
        monkeypatch.setattr(blk, "decide_block", lambda *a, **k: pytest.fail("model solved in the bounds mode"))
        res = algorithm1(it, qbar, secs, Lbar, mode="bounds")
        for sec, lst in res.items():
            for q in range(1, qbar + 1):
                contains(lst[q], ref[sec][q].lam, it, q, *sec, qbar)
                intervals += lst[q].lo is not None
                exact += lst[q].lo is None and lst[q].lam != INF
    monkeypatch.setattr(blk, "decide_block", ORIGINAL)
    assert intervals >= 10 and exact >= 10


def test_seeds_from_unfinished_run(monkeypatch, tmp_path):
    """An exact run that fails is recorded (record_unfinished); the tolerant rerun uses those values (load_seeds)
    without solving their models again, and its results contain the exact values."""
    rng = random.Random(34)
    tested = used = 0
    for k in range(40):
        it, qbar, secs, Lbar = rand_case(rng)
        calls = []
        logged(monkeypatch, calls)
        ref = algorithm1(it, qbar, secs, Lbar, solver="gurobi")
        if len(calls) < 2:
            continue
        target = calls[rng.randint(1, len(calls) - 1)]
        calls = []
        logged(monkeypatch, calls, {target: 1})
        with pytest.raises(SolverIncomplete) as ei:
            algorithm1(it, qbar, secs, Lbar, solver="gurobi")
        out, tag = str(tmp_path / f"c{k}"), "DS-X_0000of0001"
        os.makedirs(out)
        run.record_unfinished(out, tag, "DS-X", it, qbar, ei.value)
        seeds = run.load_seeds(out, tag)[it]
        calls = []
        logged(monkeypatch, calls)
        res = algorithm1(it, qbar, secs, Lbar, solver="gurobi", mode="tolerant", seeds=seeds)
        seeded = {(W, H, q) for (W, H), d in seeds.items() for q in d}
        assert target in seeded and not seeded & set(calls)
        if res[target[:2]][target[2]].lo is not None:                  # the seeded interval counts as a failure
            assert not [c for c in calls if c[:2] == target[:2]]
        for sec, lst in res.items():
            for q in range(1, qbar + 1):
                contains(lst[q], ref[sec][q].lam, it, q, *sec, qbar)
                if lst[q].method.startswith("seeded"):          # not used where LB > bar L or in equivalent sections
                    assert (*sec, q) in seeded
                    used += 1
        tested += 1
    monkeypatch.setattr(blk, "decide_block", ORIGINAL)
    assert tested >= 10 and used >= 20


def test_interval_of_unsolved_block():
    """Item 3 x 4 x 5 without rotation in a 10 x 10 cross-section: Delta^X = {3, 4}, Sigma_2 = {0, 3, 4, 6, 7, 8}."""
    sec = blk.section(3, 4, 5, False, 10, 10)
    assert sec.DX == (3, 4)
    r = blk._interval(sec, 2, 5, 8, 40, None, "x")
    assert (r.lo, r.lam) == (6, 8)                                  # Lambda = {6, 7}
    r = blk._interval(sec, 2, 5, 6, 40, None, "x")
    assert r.lo is None and r.lam == 6 and r.method == "x:empty"    # Lambda empty: lambda = UB
    r = blk._interval(sec, 2, 5, INF, 7, None, "x")
    assert (r.lo, r.lam) == (6, INF)                                # Lambda = {6, 7} with bar L = 7
    r = blk._interval(sec, 2, 9, INF, 40, None, "x")
    assert r.lo is None and r.lam == INF                            # no normal length above 8: lambda > bar L


def test_seed_consistency_checks():
    sec = blk.section(3, 4, 5, False, 10, 10)
    construct = lambda: None                                       # noqa: E731
    with pytest.raises(blk.Inconsistency):
        blk._seeded(sec, 2, 8, 12, 40, blk.BlockResult(6, None, "x"), construct)           # exact below LB
    with pytest.raises(blk.Inconsistency):
        blk._seeded(sec, 2, 3, 6, 40, blk.BlockResult(9, None, "x"), construct)            # exact above UB
    with pytest.raises(blk.Inconsistency):
        blk._seeded(sec, 2, 3, INF, 40, blk.BlockResult(7, None, "x", lo=8), construct)    # empty interval
    r = blk._seeded(sec, 2, 3, INF, 40, blk.BlockResult(6, None, "x", lo=6), construct)
    assert r.lo is None and r.lam == 6                             # [6, 6]: exact
    with pytest.raises(ValueError):
        algorithm1((3, 4, 5, False), 2, [(10, 10)], 40, mode="other")


# ------------------------------------------------------------------------------- scripts

SKUS = [("1", "17.5", "5", "16", 9, 5, "True"), ("2", "17", "22", "30", 6, 5, "True"),
        ("3", "20", "28", "6", 7, 5, "True"), ("4", "17.5", "5", "16", 4, 3, "True")]


def _write_skus(path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sku_id", "length", "width", "height", "total_items", "n_s", "rotatable"])
        w.writerows(SKUS)


def _combine(res_dir, data_dir):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import combine
    old = sys.argv
    sys.argv = ["combine.py", "--data", str(data_dir), "--dataset", "DS-3", "--res", str(res_dir)]
    try:
        combine.main()
    finally:
        sys.argv = old


def test_scripts_with_intervals(monkeypatch, tmp_path):
    """run_algorithm1.py: an exact run with a failing block leaves an unfinished item type; the tolerant rerun
    completes it with exact values and intervals; combine.py merges both; the heuristics and the bound run on them.
    The bounds mode completes a fresh run without models."""
    data = tmp_path / "data"
    data.mkdir()
    _write_skus(data / "DS-3_skus.csv")
    inst = load_instance(str(data / "DS-3_skus.csv"), "DS-3")
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    Lbar = max(t.L for t in inst.bin_types)
    types = run.item_types(inst)
    ref = {it: algorithm1(it, qb, secs, Lbar, solver="highs") for it, qb in types}
    calls = []
    logged(monkeypatch, calls)
    for it, qb in types:
        algorithm1(it, qb, secs, Lbar, solver="highs")
    assert calls
    fail = {calls[0]: 1, calls[-1]: 1}
    out = tmp_path / "res"
    args = ["--data", str(data), "--dataset", "DS-3", "--out", str(out), "--solver", "highs"]
    logged(monkeypatch, [], fail)
    run.main(args)
    with open(out / "unfinished_DS-3_0000of0001.csv") as f:
        assert len(list(csv.DictReader(f))) >= 1
    logged(monkeypatch, [], {k: 1 for k in calls})                 # every model fails in the tolerant rerun
    run.main(args + ["--mode", "tolerant"])
    with open(out / "unfinished_DS-3_0000of0001.csv") as f:
        assert list(csv.DictReader(f)) == []
    _combine(out, data)
    assert (out / "intervals_DS-3.csv").exists()
    files = [out / "lambda_DS-3.csv", out / "intervals_DS-3.csv"]
    bl = BlockLengths(inst, read_rows(files))
    for it, qb in types:
        for sec in secs:
            for q in range(1, qb + 1):
                lam = ref[it][sec][q].lam
                assert bl.lam(it, sec, q, LOWER) <= lam <= bl.lam(it, sec, q, UPPER)
    prep = Prepared(inst, bl, lower_bound(inst, bl, UPPER).alpha)
    for h in HEURISTICS:
        validate(inst, bl, construct(prep, *h))
    assert lower_bound(inst, bl).value > 0
    # bounds mode on a fresh directory
    monkeypatch.setattr(blk, "decide_block", lambda *a, **k: pytest.fail("model solved in the bounds mode"))
    out2 = tmp_path / "res2"
    run.main(["--data", str(data), "--dataset", "DS-3", "--out", str(out2), "--mode", "bounds"])
    _combine(out2, data)
    files2 = [out2 / "lambda_DS-3.csv"] + ([out2 / "intervals_DS-3.csv"] if (out2 / "intervals_DS-3.csv").exists() else [])
    bl2 = BlockLengths(inst, read_rows(files2))
    for it, qb in types:
        for sec in secs:
            for q in range(1, qb + 1):
                assert bl2.lam(it, sec, q, LOWER) <= ref[it][sec][q].lam <= bl2.lam(it, sec, q, UPPER)
    monkeypatch.setattr(blk, "decide_block", ORIGINAL)


def test_record_unfinished_keeps_only_exact(tmp_path):
    """Intervals computed before an exception (tolerant mode) are not recorded as exact values of an earlier run."""
    it, qbar, secs, Lbar = (3, 5, 5, False), 3, [(8, 7)], 34
    ref = algorithm1(it, qbar, secs, Lbar, solver="highs")
    e = SolverIncomplete("test")
    r2 = ref[(8, 7)][2]
    e.partial = {(8, 7): [ref[(8, 7)][1], blk.BlockResult(r2.lam + 1, None, "nomodel:layers", lo=r2.lam)]}
    e.case = dict(W=8, H=7, q=3, LB=r2.lam, UB=INF)
    out, tag = str(tmp_path), "DS-X_0000of0001"
    run.record_unfinished(out, tag, "DS-X", it, qbar, e)
    seeds = run.load_seeds(out, tag)[it][(8, 7)]
    assert set(seeds) == {1, 3} and seeds[1].lo is None and seeds[1].items is not None and seeds[3].lo == r2.lam


def test_resume_tolerant(monkeypatch, tmp_path):
    """A relaunch keeps complete item types, recomputes incomplete ones (rows missing or repeated) and gives the same
    files as an uninterrupted run."""
    data = tmp_path / "data"
    data.mkdir()
    _write_skus(data / "DS-3_skus.csv")
    out = tmp_path / "res"
    args = ["--data", str(data), "--dataset", "DS-3", "--out", str(out), "--mode", "bounds"]
    monkeypatch.setattr(blk, "decide_block", lambda *a, **k: pytest.fail("model solved in the bounds mode"))
    run.main(args)
    lam, ivl = out / "lambda_DS-3_0000of0001.csv", out / "intervals_DS-3_0000of0001.csv"

    def content():
        rows = []
        for p in (lam, ivl):
            with open(p) as f:
                rows += sorted(tuple((k, v) for k, v in r.items() if k != "seconds") for r in csv.DictReader(f))
        return sorted(rows)
    ref = content()
    with open(ivl) as f:
        lines = f.readlines()
    assert len(lines) > 2
    with open(ivl, "w") as f:                                      # one interval missing
        f.writelines(lines[:-1])
    run.main(args)
    assert content() == ref
    with open(lam, "a") as f:                                      # one exact value repeated
        with open(lam) as g:
            f.write(g.readlines()[1])
    run.main(args)
    assert content() == ref
    _combine(out, data)
    monkeypatch.setattr(blk, "decide_block", ORIGINAL)


def test_type_time_limit(monkeypatch):
    """With the time of the item type already used up, no model is solved and every block gets the value of the mode
    bounds, with method "budget:..." where the mode bounds writes "nomodel:..."; with an ample time limit, the result is
    that of the mode tolerant without it. The limit is accepted only in the mode tolerant."""
    rng = random.Random(37)
    budget = 0
    for _ in range(150):
        it, qbar, secs, Lbar = rand_case(rng, qmax=10, Lmin=8)
        monkeypatch.setattr(blk, "decide_block", lambda *a, **k: pytest.fail("model solved after the time limit"))
        res = algorithm1(it, qbar, secs, Lbar, mode="tolerant", type_time_limit=0)
        ref = algorithm1(it, qbar, secs, Lbar, mode="bounds")
        for sec, lst in res.items():
            for q in range(1, qbar + 1):
                r, b = lst[q], ref[sec][q]
                assert (r.lam, r.lo) == (b.lam, b.lo)
                assert r.method == b.method.replace("nomodel:", "budget:", 1)
                budget += r.method.startswith("budget:")
        monkeypatch.setattr(blk, "decide_block", ORIGINAL)
        free = algorithm1(it, qbar, secs, Lbar, solver="highs", mode="tolerant")
        ample = algorithm1(it, qbar, secs, Lbar, solver="highs", mode="tolerant", type_time_limit=1e9)
        for sec, lst in ample.items():
            for q in range(1, qbar + 1):
                assert (lst[q].lam, lst[q].lo, lst[q].method) == (free[sec][q].lam, free[sec][q].lo, free[sec][q].method)
    assert budget >= 10
    for mode in ("exact", "bounds"):
        with pytest.raises(ValueError):
            algorithm1((2, 3, 4, True), 2, [(5, 5)], 10, mode=mode, type_time_limit=10)
