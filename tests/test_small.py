"""Tests of the experiments on small instances: the model of Section 6 built with the matrix interface (size count,
starting solution, time limit, size limit, linear relaxation), scripts/make_small_instances.py,
scripts/run_small.py and scripts/aggregate_small.py."""
import csv
import json
import math
import os
import random
import subprocess
import sys

import numpy as np
import pytest

from bindim.block import SolverIncomplete, algorithm1
from bindim.data import load_instance
from bindim.heuristics import HEURISTICS, Prepared, construct
from bindim.lengths import UPPER, BlockLengths, read_rows
from bindim.lower_bound import lower_bound
from bindim.milp1d import (build_model, check_1d, check_vector, model_size, num_candidate_bins, preprocess,
                           round_bound, run_milp, solve_lp_relaxation, solve_milp)
from oracles import brute_1d
from synthetic import exact_X, synthetic
from test_milp1d import rand_instance

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_algorithm1 import FIELDS, item_types          # noqa: E402
from aggregate_small import solver_bound                # noqa: E402

# DS-3 catalog. Item types A = (10, 10, 10) and B = (12, 8, 6, not rotatable) have bounds for q >= 2: SKUs 1 and 2
# (bar n_s >= 2) are not eligible, SKUs 4 and 7 (bar n_s = 1) are.
SKUS = [("1", "10", "10", "10", 4, 2, "True"), ("2", "12", "8", "6", 3, 3, "False"),
        ("3", "20", "15", "10", 2, 2, "True"), ("4", "10", "10", "10", 3, 1, "True"),
        ("5", "25", "20", "20", 2, 2, "True"), ("6", "15", "15", "15", 3, 2, "True"),
        ("7", "12", "8", "6", 1, 5, "False")]
ELIGIBLE = ["3", "4", "5", "6", "7"]
BOUNDED = {(1000, 1000, 1000, True), (1200, 800, 600, False)}


def make_inputs(tmp_path):
    """Dataset file and merged result files (exact values and bounds) computed with Algorithm 1."""
    data = tmp_path / "data"
    data.mkdir()
    with open(data / "DS-3_skus.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sku_id", "length", "width", "height", "total_items", "n_s", "rotatable"])
        w.writerows(SKUS)
    inst = load_instance(str(data / "DS-3_skus.csv"), "DS-3")
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    Lbar = max(t.L for t in inst.bin_types)
    exact, bounds = [], []
    for it, qb in item_types(inst):
        res = algorithm1(it, qb, secs, Lbar, solver="highs")
        for (W, H), lst in res.items():
            for q in range(1, qb + 1):
                lam = -1 if lst[q].lam == float("inf") else int(lst[q].lam)
                base = dict(dataset="DS-3", l=it[0], w=it[1], h=it[2], rot=it[3], W=W, H=H, q=q)
                if it in BOUNDED and q >= 2:
                    bounds.append(dict(base, lo=lam, hi=lam, method="nomodel:layers", seconds=0, nvars=0))
                else:
                    exact.append(dict(base, lam=lam, method="bounds:layers", seconds=0, nvars=0))
    res_dir = tmp_path / "results" / "DS-3"
    res_dir.mkdir(parents=True)
    with open(res_dir / "lambda_DS-3.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(exact)
    with open(res_dir / "intervals_DS-3.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, ["dataset", "l", "w", "h", "rot", "W", "H", "q", "lo", "hi", "method", "seconds",
                                "nvars"])
        wr.writeheader()
        wr.writerows(bounds)
    return data, tmp_path / "results", exact


def make(data, results, out, *extra):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_small_instances.py"), "--data",
                           str(data), "--results", str(results), "--out", str(out), "--datasets", "DS-3", "--sizes",
                           "2", "3", "--replicates", "2", *extra], capture_output=True, text=True)


# ------------------------------------------------------------------------------------------ model of Section 6

def test_model_size_matches_built_model():
    rng = random.Random(3)
    for _ in range(40):
        inst, rows, lam = synthetic(rng, max_skus=5, max_d=5, max_types=3, intervals=False)
        X = exact_X(inst, lam)
        J = {t.id: rng.randint(0, 3) for t in inst.bin_types}
        size = model_size(inst, X, J)
        for relax in (False, True):
            m, x, gcd, _, _ = build_model(inst, X, J, relax)
            assert (m.NumVars, m.NumConstrs, m.NumNZs) == (size.variables, size.constraints, size.nonzeros)
            assert m.NumBinVars == (0 if relax else size.variables)
            assert size.bins == sum(J.values()) and size.variables == size.bins + size.beta + size.omega
            m.dispose()


def best_heuristic(inst, lengths):
    prep = Prepared(inst, lengths, lower_bound(inst, lengths, UPPER).alpha)
    best = None
    for h in HEURISTICS:
        sol = construct(prep, *h)
        if best is None or sol.cost < best.cost:
            best = sol
    return best


def test_run_milp_with_start_against_brute_force():
    """Optimal value with and without the starting solution (and with the initial |J_t|) equals dynamic
    programming; the linear relaxation is not above it."""
    rng = random.Random(21)
    for _ in range(40):
        I = rand_instance(rng, 8)
        blocks, X = preprocess(I, solver="highs")
        start = best_heuristic(I, BlockLengths.from_results(I, blocks))
        check_1d(I, X, start)
        J = num_candidate_bins(I, start.cost)
        opt = brute_1d(I, X)
        r1 = run_milp(I, X, J, start=start)
        r0 = run_milp(I, X, J)
        assert r1.outcome == r0.outcome == "optimal"
        assert r1.solution.cost == r0.solution.cost == opt == r1.bound == r0.bound
        assert solve_milp(I, X).cost == opt
        assert r1.start_cost == start.cost >= opt and r1.improvements >= (1 if start.cost > opt else 0)
        assert r1.time_best >= 0 and (start.cost > opt or r1.time_best == 0)
        assert r1.size == model_size(I, X, J)
        lp = solve_lp_relaxation(I, X, J)
        assert lp.status == "optimal" and lp.value <= opt * (1 + 1e-9)


def test_time_limit_and_too_large():
    rng = random.Random(5)
    inst, rows, lam = synthetic(rng, max_skus=5, max_d=4, max_types=2, intervals=False)
    X = exact_X(inst, lam)
    start = best_heuristic(inst, BlockLengths(inst, rows))
    J = num_candidate_bins(inst, start.cost)
    r = run_milp(inst, X, J, start=start, time_limit=0)
    assert r.outcome in ("time_limit", "optimal")
    assert r.solution is not None and r.solution.cost <= start.cost
    assert r.bound is None or r.bound <= r.solution.cost             # None: stopped before proving any bound
    check_1d(inst, X, r.solution)
    big = run_milp(inst, X, J, start=start, max_nnz=0)
    assert big.outcome == "too_large" and big.solution is None and big.size.nonzeros > 0
    assert solve_lp_relaxation(inst, X, J, max_nnz=0).status == "too_large"
    with pytest.raises(ValueError):                    # a starting solution with more bins than |J_t|
        run_milp(inst, X, {t.id: 0 for t in inst.bin_types}, start=start)
    with pytest.raises(SolverIncomplete):
        solve_milp(inst, X, {t.id: 0 for t in inst.bin_types})


# ------------------------------------------------------------------------------------------ scripts

def test_round_bound_and_check_vector():
    g = 10 ** 8
    # large objective (DS-1 units): a bound equal to the cost rounds to the cost (a relative margin of 1e-6 would
    # subtract 2.25 units), and the margin never exceeds 0.2 units
    assert round_bound(2253685.0 * g, g, 2253685 * g) == 2253685 * g
    assert round_bound(2253684.5 * g, g, 2253685 * g) == 2253685 * g
    assert round_bound(2253684.1 * g, g, 2253685 * g) == 2253684 * g
    assert round_bound(2253683.3 * g, g, 2253685 * g) == 2253684 * g
    # small objective: the relative margin protects a bound just above an integer
    assert round_bound(7.000001, 1, 10) == 7 and round_bound(7.1, 1, 10) == 8 and round_bound(6.9, 1, 10) == 7
    assert round_bound(12.0, 1, 10) == 10 and round_bound(None, 1, 10) is None
    # optimality with MIPGapAbs = 0.5: ObjVal less than 0.3 units from the cost C and ObjBound >= ObjVal - 0.5
    for C in (5, 3874, 2253685, 10 ** 7):
        for objval in (C - 0.29, C, C + 0.29):
            assert round_bound((objval - 0.5) * g, g, C * g) == C * g
    # vector of the solver: values within the integrality tolerance, objective value not an integer
    obj = np.array([23000.0, 1995.0, 0.0, 0.0])
    xv = np.array([1 - 5e-6, 1e-6, 1.0, 2e-6])
    viol, rounded = check_vector(xv, obj, float(obj @ xv), 1e-5)
    assert viol == pytest.approx(5e-6) and rounded == 23000.0 and float(obj @ xv) != rounded
    with pytest.raises(RuntimeError):
        check_vector(np.array([1.0, 0.4, 0.0, 0.0]), obj, float(obj @ xv), 1e-5)
    with pytest.raises(RuntimeError):
        check_vector(xv, obj, 23000.0 + 1.0, 1e-5)
    # aggregation: the bound is recomputed from the raw bound, never below the recorded one
    rec = dict(name="x", milp=dict(outcome="time_limit", cost=2253700 * g, bound=2253683 * g,
                                   bound_raw=2253685.0 * g))
    assert solver_bound(rec, g) == 2253685 * g
    rec["milp"].update(outcome="optimal", cost=2253685 * g, bound=2253685 * g)
    assert solver_bound(rec, g) == 2253685 * g
    rec["milp"].update(outcome="time_limit", cost=2253700 * g, bound=2253686 * g)
    with pytest.raises(ValueError):
        solver_bound(rec, g)
    rec["milp"].update(cost=None, bound=None, bound_raw=None)
    assert solver_bound(rec, g) is None


def test_make_small_instances(tmp_path):
    data, results, exact = make_inputs(tmp_path)
    out = tmp_path / "small"
    r = make(data, results, out)
    assert r.returncode == 0, r.stderr
    with open(out / "DS-3" / "manifest_DS-3.json") as f:
        man = json.load(f)
    assert man["eligible"] == len(ELIGIBLE) and man["skus"] == len(SKUS) and man["m"] == 4
    order = [s[0] for s in SKUS]
    assert [(e["n"], e["r"]) for e in man["instances"]] == [(2, 1), (3, 1), (2, 2), (3, 2)]
    for e in man["instances"]:
        perm = np.random.default_rng([3, e["r"]]).permutation(len(ELIGIBLE))
        assert e["skus"] == sorted((ELIGIBLE[int(p)] for p in perm[:e["n"]]), key=order.index)
        assert set(e["skus"]) <= set(ELIGIBLE) and e["seed"] == [3, e["r"]]
        if e["n"] == 3:
            small = next(x for x in man["instances"] if x["n"] == 2 and x["r"] == e["r"])
            assert set(small["skus"]) < set(e["skus"])
        sp, lp = (out / "DS-3" / e["files"][k]["path"] for k in ("skus", "lengths"))
        inst = load_instance(str(sp), "DS-3")
        assert [s.id for s in inst.skus] == e["skus"] and e["items"] == sum(s.d for s in inst.skus)
        bl = BlockLengths(inst, read_rows([str(lp)]))       # all entries present, nothing extra needed
        assert (bl.lo == bl.hi).all()
        with open(lp, newline="") as f:
            got = list(csv.DictReader(f))
        assert len(got) == bl.N * len(bl.secs)
        ref = {(x["l"], x["w"], x["h"], x["rot"], x["W"], x["H"], x["q"]): x["lam"] for x in exact}
        assert all(ref[(int(g["l"]), int(g["w"]), int(g["h"]), g["rot"] == "True", int(g["W"]), int(g["H"]),
                        int(g["q"]))] == int(g["lam"]) for g in got)
    # reproducible
    out2 = tmp_path / "small2"
    assert make(data, results, out2).returncode == 0
    with open(out2 / "DS-3" / "manifest_DS-3.json") as f:
        assert json.load(f)["instances"] == man["instances"]
    for e in man["instances"]:
        for k in ("skus", "lengths"):
            p = e["files"][k]["path"]
            assert (out / "DS-3" / p).read_bytes() == (out2 / "DS-3" / p).read_bytes()
    # existing instances are kept unless --force, and never rebuilt once runs exist
    assert make(data, results, out).returncode != 0
    assert make(data, results, out, "--force").returncode == 0
    (out / "DS-3" / "runs").mkdir()
    (out / "DS-3" / "runs" / "x.json").write_text("{}")
    assert make(data, results, out, "--force").returncode != 0


def test_run_small_and_aggregate(tmp_path):
    data, results, _ = make_inputs(tmp_path)
    out = tmp_path / "small"
    assert make(data, results, out).returncode == 0
    with open(out / "DS-3" / "manifest_DS-3.json") as f:
        man = json.load(f)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "run_small.py"), "--instances", str(out), "--dataset",
           "DS-3", "--threads", "1", "--time-limit", "60", "--lp-time-limit", "60", "--check3d", "5", "--solver",
           "highs"]
    for i in range(4):
        r = subprocess.run(cmd + ["--index", str(i)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    runs = out / "DS-3" / "runs"
    for e in man["instances"]:
        with open(runs / f"{e['name']}.json") as f:
            rec = json.load(f)
        inst = load_instance(str(out / "DS-3" / e["files"]["skus"]["path"]), "DS-3")
        bl = BlockLengths(inst, read_rows([str(out / "DS-3" / e["files"]["lengths"]["path"])]))
        X = {(s.id, q, t.id): bl.X(s, q, t, "upper") for s in inst.skus for t in inst.bin_types
             for q in range(1, s.nbar + 1) if bl.X(s, q, t, "upper") != float("inf")}
        m = rec["milp"]
        assert rec["skus"] == e["skus"] and len(rec["heuristics"]) == len(HEURISTICS) and rec["F"] == len(X)
        assert m["outcome"] == "optimal" and m["cost"] == m["bound"] == brute_1d(inst, X)
        assert rec["bound"]["value"] <= m["cost"] <= rec["z_H"] == min(h["cost"] for h in rec["heuristics"])
        assert rec["lp"]["status"] == "optimal" and rec["lp"]["value"] <= m["cost"] * (1 + 1e-9)
        assert m["start_cost"] == rec["z_H"] and m["binaries"] == m["candidate_bins"] + m["beta"] + m["omega"]
        assert m["gcd"] == math.gcd(*(t.V for t in inst.bin_types)) and 0 <= m["int_violation"] <= 1e-5
        assert abs(m["objval_raw"] - m["cost"]) <= 0.3 * m["gcd"]
        for k in ("milp", "best_heuristic"):
            c = rec["check3d"][k]
            with open(runs / f"{e['name']}_{k}.json") as f:
                bins = json.load(f)
            assert c["skipped"] == 0 and c["checked"] == min(5, len(bins))
        assert sum(t.V for t in inst.bin_types for tid, _ in bins if tid == t.id) == rec["z_H"]
    # a finished instance is skipped
    before = (runs / f"{man['instances'][0]['name']}.json").stat().st_mtime_ns
    r = subprocess.run(cmd + ["--index", "0"], capture_output=True, text=True)
    assert r.returncode == 0 and "already done" in r.stdout
    assert (runs / f"{man['instances'][0]['name']}.json").stat().st_mtime_ns == before
    # aggregation
    ana = tmp_path / "analysis"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "aggregate_small.py"), "--instances", str(out),
                        "--out", str(ana), "--datasets", "DS-3"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(ana / "instances_DS-3.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and all(row["outcome"] == "optimal" and float(row["b"]) >= 0 for row in rows)
    with open(ana / "heuristics_DS-3.csv") as f:
        hrows = list(csv.DictReader(f))
    assert len(hrows) == 4 * len(HEURISTICS)
    assert all(float(h["g"]) >= 0 and float(h["a"]) >= float(h["g"]) - 1e-12 for h in hrows)
    for row in rows:                                   # 1 + a = (1 + g)(1 + b) for the best heuristic
        a, g, b = float(row["a_best"]), float(row["g_best"]), float(row["b"])
        assert abs((1 + a) - (1 + g) * (1 + b)) < 1e-12
    with open(ana / "table_B.csv") as f:
        tb = list(csv.DictReader(f))
    assert [(int(x["n"]), int(x["optimal"]), int(x["missing"])) for x in tb] == [(2, 2, 0), (3, 2, 0)]
    for k in "ABCD":
        assert (ana / f"table_{k}.tex").exists() and (ana / f"table_{k}.csv").exists()
    # heuristics computed again (the same version here, so the same costs) and their comparison
    hcmd = [sys.executable, os.path.join(ROOT, "scripts", "heuristics_small.py"), "--instances", str(out),
            "--dataset", "DS-3", "--all", "--threads", "1", "--check3d", "3", "--solver", "highs"]
    r = subprocess.run(hcmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    hdir = out / "DS-3" / "heuristics"
    for e in man["instances"]:
        with open(runs / f"{e['name']}.json") as f:
            old = json.load(f)
        with open(hdir / f"{e['name']}.json") as f:
            new = json.load(f)
        with open(hdir / f"{e['name']}_best.json") as f:
            bins = json.load(f)
        assert [h["cost"] for h in new["heuristics"]] == [h["cost"] for h in old["heuristics"]]
        assert new["z_H"] == old["z_H"] and new["alpha"] == old["bound"]["alpha"]
        assert new["check3d"] == dict(checked=min(3, len(bins)), skipped=0)
    r = subprocess.run(hcmd, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.count("already done") == 4
    # a heuristic cheaper than a (forged) optimal cost is an inconsistency, and nothing is written
    name0 = man["instances"][0]["name"]
    with open(runs / f"{name0}.json") as f:
        saved = f.read()
    forged = json.loads(saved)
    forged["milp"].update(cost=forged["z_H"] + forged["milp"]["gcd"], bound=None, bound_raw=None)
    (runs / f"{name0}.json").write_text(json.dumps(forged))
    os.remove(hdir / f"{name0}.json")
    r = subprocess.run(hcmd[:6] + ["--index", "0", "--check3d", "0", "--solver", "highs"], capture_output=True,
                       text=True)
    assert r.returncode != 0 and "Inconsistency" in r.stderr and not (hdir / f"{name0}.json").exists()
    (runs / f"{name0}.json").write_text(saved)
    r = subprocess.run(hcmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    ana2 = tmp_path / "analysis_new"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "compare_small.py"), "--instances", str(out),
                        "--out", str(ana2), "--datasets", "DS-3"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(ana2 / "table_H.csv") as f:
        th = list(csv.DictReader(f))
    assert [(int(x["n"]), int(x["instances"]), int(x["optimal"])) for x in th] == [(2, 2, 2), (3, 2, 2)]
    assert all(float(x["improvement_median"]) == 0 and float(x["g_best_after_median"]) >= 0 for x in th)
    with open(ana2 / "heuristics_new_DS-3.csv") as f:
        hn = list(csv.DictReader(f))
    assert len(hn) == 4 * len(HEURISTICS) and all(float(h["g"]) == float(h["g_lo"]) == float(h["g_hi"]) >= 0
                                                  for h in hn)
    with open(ana2 / "table_C_new.csv") as f:
        assert len(list(csv.DictReader(f))) == len(HEURISTICS)
    assert (ana2 / "missing_new.txt").read_text() == ""
    # improvement with the exact model from the best heuristic solution: with no size limit the first part is the
    # whole instance, so the final cost is the optimal one
    icmd = [sys.executable, os.path.join(ROOT, "scripts", "improve_small.py"), "--instances", str(out), "--dataset",
            "DS-3", "--all", "--nu", "1000000000", "--part-time-limit", "60", "--time-limit", "300", "--threads", "1",
            "--check3d", "2", "--solver", "highs"]
    r = subprocess.run(icmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    idir = out / "DS-3" / "improve"
    for e in man["instances"]:
        with open(runs / f"{e['name']}.json") as f:
            old = json.load(f)
        with open(hdir / f"{e['name']}.json") as f:
            heur = json.load(f)
        with open(idir / f"{e['name']}.json") as f:
            imp = json.load(f)
        with open(idir / f"{e['name']}_solution.json") as f:
            bins = json.load(f)
        inst = load_instance(str(out / "DS-3" / e["files"]["skus"]["path"]), "DS-3")
        V = {t.id: t.V for t in inst.bin_types}
        assert imp["start_cost"] == heur["z_H"] and imp["cost"] == old["milp"]["cost"] == sum(V[t] for t, _ in bins)
        assert imp["stopped"] == "examined" and imp["parts_solved"] >= 1 and imp["parts_failure"] == 0
        with open(hdir / f"{e['name']}_best.json") as f:
            nstart = len(json.load(f))
        assert imp["parts_optimal"] == imp["parts_solved"] and imp["parts"][0]["bins"] == nstart
        assert imp["history"][0] == [0.0, heur["z_H"]] and imp["history"][-1][1] == imp["cost"]
        assert imp["rounds"] == 1 and imp["nu_final"] == 1000000000 and imp["settings"]["nu_factor"] == 2
        assert imp["check3d"] == dict(checked=min(2, len(bins)), skipped=0)
    r = subprocess.run(icmd, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.count("already done") == 4
    # a final cost below a (forged) optimal cost is an inconsistency, and nothing is written
    with open(runs / f"{name0}.json") as f:
        saved = f.read()
    forged = json.loads(saved)
    forged["milp"].update(cost=forged["milp"]["cost"] + forged["milp"]["gcd"], bound=None, bound_raw=None)
    (runs / f"{name0}.json").write_text(json.dumps(forged))
    os.remove(idir / f"{name0}.json")
    os.remove(idir / f"{name0}_solution.json")
    r = subprocess.run(icmd[:6] + ["--index", "0", "--check3d", "0", "--nu", "1000000000", "--threads", "1"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "Inconsistency" in r.stderr and not (idir / f"{name0}.json").exists()
    assert not (idir / f"{name0}_solution.json").exists()
    (runs / f"{name0}.json").write_text(saved)
    r = subprocess.run(icmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    ana3 = tmp_path / "analysis_improve"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "compare_improve.py"), "--instances", str(out),
                        "--out", str(ana3), "--datasets", "DS-3"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(ana3 / "table_I.csv") as f:
        ti = list(csv.DictReader(f))
    assert [(int(x["n"]), int(x["instances"]), int(x["optimal"]), int(x["equal_to_model"]),
             int(x["cheaper_than_model"])) for x in ti] == [(2, 2, 2, 2, 0), (3, 2, 2, 2, 0)]
    assert all(float(x["g_final_median"]) == 0 and float(x["parts_optimal_share"]) == 1 for x in ti)
    with open(ana3 / "improve_DS-3.csv") as f:
        assert len(list(csv.DictReader(f))) == 4
    assert (ana3 / "missing_improve.txt").read_text() == ""
    assert all(float(x["rounds_median"]) == 1 and int(x["stopped_by_time"]) == 0 for x in ti)
    # from a limit below the size of every seed: with a fixed limit nothing is solved; with the limit doubled at each
    # new round the search ends with the whole instance, and so at the optimum
    with open(runs / f"{name0}.json") as f:
        zopt = json.load(f)["milp"]["cost"]
    base = icmd[:6] + ["--index", "0", "--force", "--nu", "1", "--threads", "1", "--check3d", "1", "--solver", "highs"]
    r = subprocess.run(base + ["--nu-factor", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(idir / f"{name0}.json") as f:
        imp = json.load(f)
    assert imp["rounds"] == 1 and imp["parts_solved"] == 0 and imp["cost"] == imp["start_cost"]
    assert imp["seeds_skipped"] == imp["bins"] and imp["stopped"] == "examined"
    r = subprocess.run(base, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(idir / f"{name0}.json") as f:
        imp = json.load(f)
    assert imp["rounds"] > 1 and imp["nu_final"] == 2 ** (imp["rounds"] - 1) and imp["cost"] == zopt
    assert imp["stopped"] == "examined" and imp["parts"][-1]["bins"] == imp["bins"]
    assert imp["parts"][-1]["outcome"] == "optimal" and imp["parts_failure"] == 0
