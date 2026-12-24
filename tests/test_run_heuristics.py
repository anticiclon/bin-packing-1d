"""End-to-end test of scripts/run_heuristics.py on a tiny dataset with the bin types of DS-1."""
import csv
import json
import os
import subprocess
import sys

from bindim.block import algorithm1
from bindim.data import load_instance

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_algorithm1 import FIELDS, item_types          # noqa: E402

SKUS = [("1", "20", "20", "20", 7, 3, "True"), ("2", "30.5", "10", "10", 5, 2, "False"),
        ("3", "50", "40", "30", 2, 1, "True"), ("4", "20", "20", "20", 4, 2, "True")]


def make_dataset(tmp_path):
    """A tiny dataset DS-1 in tmp_path/data, with exact block lengths in tmp_path/lambda.csv and, for its first item
    type, bounds (upper bound enlarged) in tmp_path/intervals.csv."""
    data = tmp_path / "data"
    data.mkdir()
    with open(data / "DS-1_skus.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sku_id", "length", "width", "height", "total_items", "n_s", "rotatable"])
        w.writerows(SKUS)
    inst = load_instance(str(data / "DS-1_skus.csv"), "DS-1")
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    Lbar = max(t.L for t in inst.bin_types)
    exact, bounds = [], []
    for k, (it, qb) in enumerate(item_types(inst)):
        res = algorithm1(it, qb, secs, Lbar, solver="highs")
        for (W, H), lst in res.items():
            for q in range(1, qb + 1):
                lam = -1 if lst[q].lam == float("inf") else int(lst[q].lam)
                if k == 0:                     # this item type is given by bounds (upper bound enlarged)
                    hi = lam if q == 1 or lam == -1 else lam + 50
                    bounds.append(dict(l=it[0], w=it[1], h=it[2], rot=it[3], W=W, H=H, q=q, lo=lam, hi=hi))
                else:
                    exact.append(dict(dataset="DS-1", l=it[0], w=it[1], h=it[2], rot=it[3], W=W, H=H, q=q, lam=lam,
                                      method="", seconds=0, nvars=0))
    with open(tmp_path / "lambda.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(exact)
    with open(tmp_path / "intervals.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, ["l", "w", "h", "rot", "W", "H", "q", "lo", "hi"])
        wr.writeheader()
        wr.writerows(bounds)
    return data


def test_run_heuristics(tmp_path):
    data = make_dataset(tmp_path)
    inst = load_instance(str(data / "DS-1_skus.csv"), "DS-1")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_heuristics.py"), "--data", str(data),
                        "--dataset", "DS-1", "--lengths", str(tmp_path / "lambda.csv"), "--intervals",
                        str(tmp_path / "intervals.csv"), "--out", str(out), "--solver", "highs", "--check3d", "3",
                        "--save-solutions"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(out / "bound_DS-1.csv") as f:
        bound = {row["lengths"]: float(row["value"]) for row in csv.DictReader(f)}
    assert set(bound) == {"lower", "upper"} and bound["lower"] > 0 and bound["upper"] > 0
    with open(out / "heuristics_DS-1.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 36
    V = {t.id: t.V for t in inst.bin_types}
    for row in rows:
        cost = int(row["cost"])
        assert float(row["gap"]) >= 0 and cost >= bound["lower"]
        assert int(row["check3d_bins"]) + int(row["check3d_skipped"]) == min(3, int(row["bins"]))
        with open(out / f"solution_DS-1_{row['order']}_{row['rule']}_{row['opening']}.json") as f:
            bins = json.load(f)
        assert sum(V[t] for t, _ in bins) == cost and len(bins) == int(row["bins"])
        assert sum(len(gs) for _, gs in bins) == int(row["groups"])
        stored = {}
        for _, gs in bins:
            for sid, q in gs:
                stored[sid] = stored.get(sid, 0) + q
        assert stored == {s[0]: s[4] for s in SKUS}
