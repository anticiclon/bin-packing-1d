"""The separate jobs of the third pilot (bindim/jobs.py, scripts/improve_jobs.py, merge_jobs.py and
decide_candidates.py): the groups form a partition grown by the rule of the design, the history of the union is the sum
of the histories, and, end to end on the small dataset of test_run_heuristics, the four candidates run, their merged
solutions pass the independent check and cost what the records give, and the decision rule is applied."""
import csv
import json
import os
import random
import shutil
import subprocess
import sys

import pytest

from bindim.data import load_instance
from bindim.heuristics import validate
from bindim.jobs import check_groups, form_groups, group_sizes, num_jobs, read_groups, total_history, write_groups
from bindim.lengths import BlockLengths, read_rows
from bindim.milp1d import Solution1D
from test_run_heuristics import make_dataset

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from decide_candidates import decide                                   # noqa: E402

PY = sys.executable


def script(name):
    return os.path.join(ROOT, "scripts", name)


def reference_groups(bins, slack, N):
    n = len(bins)
    P = -(-n // N)
    a = -(-n // P)
    sizes = [a] * (P - 1) + [n - a * (P - 1)]
    left, out = set(range(n)), []
    for size in sizes:
        g, skus = [], set()
        while len(g) < size:
            near = [k for k in left if skus & {s for s, _ in bins[k][1]}]
            k = min(near or left, key=lambda k: (-slack[k], k))
            g.append(k)
            left.discard(k)
            skus |= {s for s, _ in bins[k][1]}
        out.append(sorted(g))
    return out


def test_groups():
    rng = random.Random(3)
    assert num_jobs(12317, 20000) == 1 and num_jobs(85331, 20000) == 5 and num_jobs(381218, 20000) == 20
    assert group_sizes(381218, 20) == [19061] * 19 + [19059] and group_sizes(85331, 5) == [17067] * 4 + [17063]
    for _ in range(200):
        n = rng.randint(1, 40)
        bins = [("t", [(f"s{rng.randrange(12)}", 1) for _ in range(rng.randint(1, 3))]) for _ in range(n)]
        bins = [(t, list(dict(gs).items())) for t, gs in bins]
        slack = [rng.choice([0.5, 1.0, 2.0, rng.random()]) for _ in range(n)]
        N = rng.randint(1, 15)
        g = form_groups(bins, slack, N)
        assert g == reference_groups(bins, slack, N)
        assert sorted(k for x in g for k in x) == list(range(n)) and len(g) == num_jobs(n, N)


def test_groups_file(tmp_path):
    start = dict(heuristic="h", cost=10, bins=5)
    g = [[0, 2, 4], [1, 3]]
    write_groups(tmp_path / "g.json", "D", start, 3, g, "test")
    assert read_groups(tmp_path / "g.json", "D", start, 3) == g
    for args in (("E", start, 3), ("D", dict(start, cost=11), 3), ("D", start, 2)):
        with pytest.raises(ValueError):
            read_groups(tmp_path / "g.json", *args)
    for bad in ([[0, 2, 4]], [[0, 2, 4], [1, 1]], [[0, 1], [2, 3, 4]] + [[]], [[4, 2, 0], [1, 3]]):
        with pytest.raises(ValueError):
            check_groups(bad, 5, 3)
    check_groups([[1, 3], [0, 2, 4]], 5, 3)


def test_total_history():
    h = total_history([[(0.0, 10), (2.0, 8), (5.0, 7)], [(0.0, 5), (2.0, 4), (3.0, 3)], [(0.0, 1)]])
    assert h == [(0.0, 16), (2.0, 13), (3.0, 12), (5.0, 11)]
    assert total_history([[(0.0, 9), (1.0, 8), (1.0, 6)], [(0.0, 1)]]) == [(0.0, 10), (1.0, 7)]   # same time
    assert total_history([[(0.0, 9), (0.0, 8)], [(0.0, 1), (0.0, 0)]]) == [(0.0, 10), (0.0, 8)]
    with pytest.raises(ValueError):
        total_history([[(1.0, 3)]])


def load_solution(path, inst):
    V = {t.id: t.V for t in inst.bin_types}
    with open(path) as f:
        bins = [(tid, [(sid, int(q)) for sid, q in gs]) for tid, gs in json.load(f)]
    return Solution1D(sum(V[t] for t, _ in bins), bins)


def test_candidates_end_to_end(tmp_path):
    data = make_dataset(tmp_path)
    inst = load_instance(str(data / "DS-1_skus.csv"), "DS-1")
    lengths = BlockLengths(inst, read_rows([str(tmp_path / "lambda.csv"), str(tmp_path / "intervals.csv")]))
    files = ["--lengths", str(tmp_path / "lambda.csv"), "--intervals", str(tmp_path / "intervals.csv")]
    hdir = tmp_path / "heur"
    r = subprocess.run([PY, script("run_heuristics.py"), "--data", str(data), "--dataset", "DS-1", *files, "--out",
                        str(hdir), "--solver", "highs", "--check3d", "0", "--save-solutions"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    root = tmp_path / "results"
    n_start = None
    configs = dict(V=(10 ** 9, False), A=(2, False), B=(10 ** 9, True), C=(2, True))
    gfile = root / "DS-1" / "third" / "groups_DS-1.json"
    r = subprocess.run([PY, script("write_groups.py"), "--data", str(data), "--dataset", "DS-1", *files,
                        "--heuristics-dir", str(hdir), "--bins-per-job", "2", "--out", str(gfile)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for x, (N, ls) in configs.items():
        jdir = root / "DS-1" / "third" / x
        base = [PY, script("improve_jobs.py"), "--data", str(data), "--dataset", "DS-1", *files, "--heuristics-dir",
                str(hdir), "--out", str(jdir), "--bins-per-job", str(N), "--workers", "2", "--threads", "1",
                "--time-limit", "20", "--checkpoints", "0", "5", "20"] + (["--local-search"] if ls else [])
        if x in "AC":
            r = subprocess.run(base + ["--index", "0"], capture_output=True, text=True)
            assert r.returncode != 0 and "--groups-file" in r.stderr          # several jobs need the groups file
            bad = tmp_path / "bad.json"
            r = subprocess.run([PY, script("write_groups.py"), "--data", str(data), "--dataset", "DS-1", *files,
                                "--heuristics-dir", str(hdir), "--bins-per-job", "3", "--out", str(bad), "--force"],
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            r = subprocess.run(base + ["--index", "0", "--groups-file", str(bad)], capture_output=True, text=True)
            assert r.returncode != 0 and "bins per job" in r.stderr            # made for another N
            base += ["--groups-file", str(gfile)]
        i = 0
        while True:
            r = subprocess.run(base + ["--index", str(i)], capture_output=True, text=True)
            if r.returncode != 0:
                assert "there are" in r.stderr and i > 0
                break
            i += 1
        with open(jdir / "job_DS-1_000.json") as f:
            j0 = json.load(f)
        P = j0["candidate"]["jobs"]
        n_start = j0["start"]["bins"]
        assert i == P and P == (1 if N > n_start else -(-n_start // N)) and (P > 1) == (x in "AC")
        for k in range(P):
            with open(jdir / f"job_DS-1_{k:03d}.json") as f:
                j = json.load(f)
            assert (j["local_search"] is not None) == ls and j["result"]["cost"] <= j["group"]["cost"]
            assert [c["at"] for c in j["checkpoints"]] == [0, 5, 20]
            assert j["checkpoints"][0]["cost"] == j["group"]["cost"]
            costs = [c for _, c in j["history"]]
            assert costs[0] == j["group"]["cost"] and all(a > b for a, b in zip(costs, costs[1:]))
            if ls:
                assert j["local_search"]["cost_start"] == j["group"]["cost"] and j["history"][0] == [0.0, costs[0]]
        if x in "AC":
            with open(gfile) as f:
                assert [j["group"]["indices"] for j in map(json.load, (open(jdir / f"job_DS-1_{k:03d}.json")
                                                                        for k in range(P)))] == json.load(f)["groups"]
            g2 = tmp_path / f"groups_{x}.json"
            r = subprocess.run([PY, script("write_groups.py"), "--dataset", "DS-1", "--from-jobs", str(jdir), "--out",
                                str(g2)], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            assert json.load(open(g2))["groups"] == json.load(open(gfile))["groups"]
        mdir = jdir / "merged"
        cmd = [PY, script("merge_jobs.py"), "--data", str(data), "--dataset", "DS-1", *files, "--heuristics-dir",
               str(hdir), "--jobs-dir", str(jdir), "--out-dir", str(mdir)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        with open(mdir / "candidate_DS-1.json") as f:
            cand = json.load(f)
        assert len(cand["jobs"]) == P and cand["checkpoints"][0]["cost"] == cand["start"]["cost"]
        for c in cand["checkpoints"]:
            sol = load_solution(mdir / c["file"], inst)
            assert validate(inst, lengths, sol) == c["cost"] and len(sol.bins) == c["bins"]
        assert cand["history"][0] == [0.0, cand["start"]["cost"]]
        assert cand["history"][-1][1] == cand["checkpoints"][-1]["cost"]
        if P > 1:                       # a job that formed its group itself (no groups file) merges with the others
            path = jdir / "job_DS-1_000.json"
            keep = path.read_text()
            j = json.loads(keep)
            del j["candidate"]["groups_file"]
            path.write_text(json.dumps(j))
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            path.write_text(keep)
        if P > 1:                                       # a missing job stops the merge
            shutil.move(str(jdir / "job_DS-1_001.json"), str(tmp_path / "away.json"))
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode != 0 and "missing [1]" in r.stderr
            shutil.move(str(tmp_path / "away.json"), str(jdir / "job_DS-1_001.json"))
    out = tmp_path / "decision"
    r = subprocess.run([PY, script("decide_candidates.py"), "--root", str(root), "--datasets", "DS-1", "--out",
                        str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = (out / "candidates_decision.txt").read_text().splitlines()
    assert lines[-1].startswith("Retained: ")
    with open(out / "candidates_summary.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["candidate"] for r in rows] == ["V", "A", "B", "C"]
    # A and C taken from V and B where the dataset has one job
    shutil.rmtree(root / "DS-1" / "third" / "A")
    shutil.rmtree(root / "DS-1" / "third" / "C")
    r = subprocess.run([PY, script("decide_candidates.py"), "--root", str(root), "--datasets", "DS-1", "--out",
                        str(out), "--bins-per-job", str(n_start)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = (out / "candidates_decision.txt").read_text().splitlines()
    assert "A on DS-1 is the run of V (one job)" in lines and "C on DS-1 is the run of B (one job)" in lines


def row(c0, cT, z=0):
    return dict(cost_T=cT, R_T_over_E0=(c0 - cT) / (c0 - z))


def test_decision_rule():
    t = {x: {"D1": row(100, v1), "D2": row(200, v2)} for x, (v1, v2) in
         dict(V=(90, 180), A=(80, 150), B=(85, 120), C=(70, 110)).items()}
    assert decide(t)[0] == "C" and "lowest cost at T on every dataset" in decide(t)[1]
    t["C"]["D2"] = row(200, 130)                      # no candidate dominates: the mean decides
    best, why = decide(t)
    m = {x: sum(t[x][d]["R_T_over_E0"] for d in t[x]) / 2 for x in t}
    assert best == max(m, key=m.get) and "no candidate" in why
    same = {x: {"D1": row(100, 90)} for x in ("V", "A", "B", "C")}
    assert decide(same)[0] == "V"                    # ties: the first in the order V, A, B, C
