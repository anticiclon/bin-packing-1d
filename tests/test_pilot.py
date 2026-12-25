"""The pilot on the complete datasets: scripts/improve_full.py, check3d_solutions.py and analyse_pilot.py on the tiny
dataset of test_run_heuristics, and the measurements and decision rules of analyse_pilot.py on a constructed record."""
import csv
import glob
import json
import math
import os
import shutil
import subprocess
import sys

import pytest

from bindim.data import load_instance
from bindim.heuristics import HEURISTICS, validate
from bindim.lengths import BlockLengths, read_rows
from bindim.milp1d import Solution1D
from test_run_heuristics import make_dataset

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from analyse_pilot import adoption, decisions, measures, nu_d          # noqa: E402

PY = sys.executable


def script(name):
    return os.path.join(ROOT, "scripts", name)


def load_solution(path, inst):
    V = {t.id: t.V for t in inst.bin_types}
    with open(path) as f:
        bins = [(tid, [(sid, int(q)) for sid, q in gs]) for tid, gs in json.load(f)]
    return Solution1D(sum(V[t] for t, _ in bins), bins)


def test_pilot_end_to_end(tmp_path):
    data = make_dataset(tmp_path)
    inst = load_instance(str(data / "DS-1_skus.csv"), "DS-1")
    lengths = BlockLengths(inst, read_rows([str(tmp_path / "lambda.csv"), str(tmp_path / "intervals.csv")]))
    files = ["--lengths", str(tmp_path / "lambda.csv"), "--intervals", str(tmp_path / "intervals.csv")]
    hdir = tmp_path / "heur"
    r = subprocess.run([PY, script("run_heuristics.py"), "--data", str(data), "--dataset", "DS-1", *files, "--out",
                        str(hdir), "--solver", "highs", "--check3d", "0", "--save-solutions"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(hdir / "heuristics_DS-1.csv") as f:
        rows = list(csv.DictReader(f))
    pos = {h: i for i, h in enumerate(HEURISTICS)}
    best = min(rows, key=lambda x: (int(x["cost"]), pos[(x["order"], x["rule"], x["opening"])]))
    with open(hdir / "bound_DS-1.csv") as f:
        zlb = [float(x["value"]) for x in csv.DictReader(f) if x["lengths"] == "lower"][0]

    pdir = tmp_path / "pilot"
    base = [PY, script("improve_full.py"), "--data", str(data), "--dataset", "DS-1", *files, "--threads", "1"]
    cmd = base + ["--heuristics-dir", str(hdir), "--out", str(pdir), "--time-limit", "60", "--checkpoints", "0",
                  "3600", "7200", "14400"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(pdir / "pilot_DS-1.json") as f:
        rec = json.load(f)
    assert rec["start"]["heuristic"] == ":".join((best["order"], best["rule"], best["opening"]))
    assert rec["start"]["cost"] == int(best["cost"]) and rec["start"]["bins"] == int(best["bins"])
    assert rec["bound"]["value"] == pytest.approx(zlb, rel=1e-9) and rec["bound"]["recorded"] == zlb
    res = rec["result"]
    assert zlb <= res["cost"] <= rec["start"]["cost"] and res["stopped"] in ("examined", "time")
    assert [c["at"] for c in rec["checkpoints"]] == [0, 3600, 7200, 14400]
    for c in rec["checkpoints"]:
        sol = load_solution(pdir / c["file"], inst)
        assert validate(inst, lengths, sol) == c["cost"] and len(sol.bins) == c["bins"]
    assert rec["checkpoints"][0]["cost"] == rec["start"]["cost"]
    assert all(c["cost"] == res["cost"] for c in rec["checkpoints"][1:])          # the run ended before 3600 s
    assert all({"build_seconds", "open", "open_slack", "round", "nu"} <= set(p) for p in rec["parts"])
    if res["stopped"] == "examined":
        assert res["final_open"] == 0 and rec["round_ends"]
    assert rec["peak_memory_gb"] > 0 and rec["history"][0] == [0.0, rec["start"]["cost"]]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "exists" in r.stderr                              # no overwrite without --force

    # a recorded bound that differs, or a solution file that does not match its row, stops the run
    bad = tmp_path / "heur_bad"
    shutil.copytree(hdir, bad)
    with open(bad / "bound_DS-1.csv") as f:
        brows = list(csv.DictReader(f))
    for x in brows:
        if x["lengths"] == "lower":
            x["value"] = f"{float(x['value']) * 1.001:.6f}"
    with open(bad / "bound_DS-1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(brows[0]))
        w.writeheader()
        w.writerows(brows)
    r = subprocess.run(base + ["--heuristics-dir", str(bad), "--out", str(tmp_path / "p2"), "--time-limit", "5"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "Inconsistency" in r.stderr
    shutil.rmtree(bad)
    shutil.copytree(hdir, bad)
    name = f"solution_DS-1_{best['order']}_{best['rule']}_{best['opening']}.json"
    with open(bad / name) as f:
        sbins = json.load(f)
    with open(bad / name, "w") as f:
        json.dump(sbins[:-1], f)
    r = subprocess.run(base + ["--heuristics-dir", str(bad), "--out", str(tmp_path / "p3"), "--time-limit", "5"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "recorded cost" in r.stderr

    shutil.rmtree(bad)
    shutil.copytree(hdir, bad)                             # a heuristic missing from the results
    with open(bad / "heuristics_DS-1.csv") as f:
        hrows = list(csv.DictReader(f))
    with open(bad / "heuristics_DS-1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(hrows[0]))
        w.writeheader()
        w.writerows([x for x in hrows if (x["order"], x["rule"], x["opening"]) != (best["order"], best["rule"],
                                                                                  best["opening"])])
    r = subprocess.run(base + ["--heuristics-dir", str(bad), "--out", str(tmp_path / "p4"), "--time-limit", "5"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "one row for each of the 36 heuristics" in r.stderr

    # three-dimensional check of the saved solutions: one task per file, a rerun adds nothing, then the summary
    pattern = str(pdir / "solution_DS-1_*.json")
    sols = sorted(glob.glob(pattern))
    assert len(sols) == 4
    d3 = tmp_path / "check3d"
    c3cmd = [PY, script("check3d_solutions.py"), "--data", str(data), "--dataset", "DS-1", *files, "--solutions",
             pattern, "--out-dir", str(d3), "--k", "2", "--solver", "highs", "--threads", "1"]
    for i in range(len(sols)):
        r = subprocess.run(c3cmd + ["--index", str(i)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    assert subprocess.run(c3cmd + ["--index", str(len(sols))], capture_output=True, text=True).returncode != 0
    before = {p.name: p.read_text() for p in d3.iterdir()}
    assert len(before) == len(sols)
    r = subprocess.run(c3cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert {p.name: p.read_text() for p in d3.iterdir()} == before
    for path in sols:
        with open(path) as f:
            nb = len(json.load(f))
        with open(d3 / f"check3d_{os.path.splitext(os.path.basename(path))[0]}.csv") as f:
            rows3 = list(csv.DictReader(f))
        assert len(rows3) == min(2, nb) == len({x["bin"] for x in rows3})
        assert all(x["status"] == "checked" and x["file"] == os.path.basename(path) for x in rows3)
    summ3 = tmp_path / "check3d_DS-1.csv"
    r = subprocess.run([PY, script("check3d_solutions.py"), "--summarize", "--solutions", pattern, "--out-dir",
                        str(d3), "--k", "2", "--out", str(summ3)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "every sampled bin checked" in r.stdout
    with open(summ3) as f:
        c3 = list(csv.DictReader(f))
    assert len(c3) == 4 and all(x["checked"] == x["sampled"] == x["rows"] and x["missing"] == "0" for x in c3)

    # analysis
    ana = tmp_path / "ana"
    r = subprocess.run([PY, script("analyse_pilot.py"), "--pilots", str(pdir / "pilot_DS-1.json"), "--out",
                        str(ana)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(ana / "pilot_summary.csv") as f:
        summ = list(csv.DictReader(f))
    assert len(summ) == 1 and summ[0]["first_round_done"] == str(res["stopped"] == "examined" or bool(
        rec["round_ends"]))
    lines = (ana / "pilot_decisions.txt").read_text().splitlines()
    assert [x.split(" (")[0] for x in lines if x.startswith("Rule")] == ["Rule 1", "Rule 2", "Rule 3", "Rule 4"]
    assert "Rule 2 (total time limit): T = 3600 s" in lines

    # the parallel variant with two workers of one thread, and its comparison with the sequential search
    ppar = tmp_path / "pilot_parallel"
    r = subprocess.run(base + ["--workers", "2", "--heuristics-dir", str(hdir), "--out", str(ppar), "--time-limit",
                               "60", "--checkpoints", "0", "3600"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(ppar / "pilot_DS-1.json") as f:
        par = json.load(f)
    assert par["settings"]["workers"] == 2 and par["settings"]["threads"] == 1
    assert par["start"] == rec["start"] and zlb <= par["result"]["cost"] <= rec["start"]["cost"]
    assert par["parts"] and all(p["worker"] in (0, 1) and p["started"] <= p["seconds"] and p["keys"]
                                for p in par["parts"])
    for c in par["checkpoints"]:
        sol = load_solution(ppar / c["file"], inst)
        assert validate(inst, lengths, sol) == c["cost"] and len(sol.bins) == c["bins"]
    assert par["peak_memory_workers_gb"] > 0
    ana2 = tmp_path / "ana2"
    r = subprocess.run([PY, script("analyse_pilot.py"), "--pilots", str(ppar / "pilot_DS-1.json"), "--compare",
                        str(pdir / "pilot_DS-1.json"), "--out", str(ana2)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = (ana2 / "pilot_decisions.txt").read_text().splitlines()
    assert lines[0].startswith("Adoption of the parallel variant") and lines[0].endswith("not adopted: the "
                                                                                          "sequential search is kept")
    assert [x.split(" (")[0] for x in lines if x.startswith("Rule")] == ["Rule 1", "Rule 2", "Rule 3", "Rule 4"]


def test_measures_and_rules():
    """A run that does not complete its first round: rho, the projected time of the round, the time limit, the
    recalibration of nu_0 and the share of the time outside the solver, as the design prescribes."""
    parts = []
    for i in range(10):                                    # parts of 1000, ..., 10000 nonzeros; the two largest fail
        parts.append(dict(seconds=1000.0 * (i + 1), round=1, nonzeros=1000 * (i + 1),
                          outcome="optimal" if i < 8 else "time_limit", solve_seconds=1000.0, build_seconds=1.0,
                          bins=5, open=60 - 3 * i, open_slack=10.0))
    rec = dict(dataset="X", bound=dict(value=100.0), start=dict(heuristic="h", cost=200, bins=60),
               settings=dict(time_limit=14400.0), history=[[0.0, 200], [100.0, 190], [5000.0, 180], [9000.0, 175]],
               round_ends=[], parts=parts, peak_memory_gb=1.0,
               checkpoints=[dict(at=3600.0, cost=190, bins=58), dict(at=7200.0, cost=180, bins=57),
                            dict(at=14400.0, cost=175, bins=55)],
               result=dict(cost=175, stopped="time", rounds=1, final_open=20, final_open_slack=7.6, seconds=14400.0))
    m = measures(rec)
    assert m["rho_Tp"] == pytest.approx(7.6 / 75) and not m["first_round_done"]
    # U(T_p - 1 h): the last part ending by 10 800 s is the tenth (10 000 s), with 33 bins open; 13 bins per hour
    assert m["first_round_projected_s"] == pytest.approx(14400 + 3600 * 20 / 13)
    assert m["R_3600_over_R_Tp"] == pytest.approx(0.4) and m["R_7200_over_R_Tp"] == pytest.approx(0.8)
    assert m["share_optimal_first"] == pytest.approx(0.8) and m["nu_D_first"] == 8000
    assert m["solver_share"] == pytest.approx(10000 / 14400)
    lines = decisions([m])
    assert lines[0] == "Rule 1 (the search suffices): X no" and "parallel variant on: X" in lines[1]
    assert lines[2] == "Rule 2 (total time limit): T = 14400 s"
    assert lines[3] == "Rule 3 (nu_0 and tau): fails on X (nu_D = 8000); nu_0 becomes 8000"
    assert lines[4].startswith("Rule 4 (implementation): accelerate")
    rec["result"]["final_open_slack"] = 7.5                # rho = 0.1: the search suffices
    assert decisions([measures(rec)])[0] == "Rule 1 (the search suffices): X yes"
    assert nu_d([dict(nonzeros=5, outcome="time_limit")]) is None
    assert nu_d([dict(nonzeros=5, outcome="optimal"), dict(nonzeros=5, outcome="time_limit")]) is None
    rec["parts"] = [dict(p, open=60) for p in parts]       # no progress in the last hour: no estimate
    rec["result"]["final_open"] = 60
    assert math.isinf(measures(rec)["first_round_projected_s"])
    # the parallel variant: the time of its workers, and its adoption against the sequential search
    rec["result"]["final_open_slack"] = 7.6                # rho > 0.1: the sequential search does not suffice
    par = dict(rec, settings=dict(time_limit=14400.0, workers=2))
    mp = measures(par)
    assert mp["workers"] == 2 and mp["solver_share"] == pytest.approx(10000 / (2 * 14400))
    seq = measures(rec)
    ok, line = adoption([dict(mp, cost_Tp=174)], [seq])
    assert ok and line.endswith("X 174 vs 175 lower -> adopted")
    ok, line = adoption([dict(mp, cost_Tp=175)], [seq])
    assert not ok and "X 175 vs 175 not lower" in line
    ok, line = adoption([dict(mp, dataset="Y")], [seq])
    assert not ok and "no run of the variant on X" in line
    assert decisions([mp], parallel=True)[1].startswith("  -> compare the separate jobs")
    rec["result"]["final_open_slack"] = 7.5                # the sequential search suffices: nothing to adopt
    ok, line = adoption([dict(mp, cost_Tp=174)], [measures(rec)])
    assert not ok and line.endswith("not adopted: the sequential search is kept")
