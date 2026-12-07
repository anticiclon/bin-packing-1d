"""Tests of scripts/drop_bound_intervals.py."""
import csv
import glob
import importlib.util
import os

import pytest

import bindim.block as blk
from bindim.block import algorithm1
from bindim.data import load_instance
from bindim.lengths import LOWER, UPPER, BlockLengths, read_rows
from test_tolerant import ORIGINAL, _combine, _write_skus, run

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_spec = importlib.util.spec_from_file_location("drop", os.path.join(ROOT, "scripts", "drop_bound_intervals.py"))
drop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(drop)
LAM = ["dataset", "l", "w", "h", "rot", "W", "H", "q", "lam", "method", "seconds", "nvars"]
INT = ["dataset", "l", "w", "h", "rot", "W", "H", "q", "lo", "hi", "method", "seconds", "nvars"]


def _write(path, fields, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fields)
        wr.writeheader()
        wr.writerows(rows)


def _row(fields, l, method, q=1, **kw):
    r = dict(dataset="DS-X", l=l, w=1, h=1, rot="False", W=5, H=5, q=q, method=method, seconds=0, nvars=0)
    r.update(kw)
    return {k: r[k] for k in fields}


def test_selection(tmp_path):
    """Item types: A with a failed interval, B with intervals without models only, C with a seeded exact value,
    D exact only, E with a failed exact value (Lambda empty after the failure); only B is removed."""
    _write(tmp_path / "lambda_DS-X_0000of0002.csv", LAM,
           [_row(LAM, 1, "bounds:layers", lam=3), _row(LAM, 2, "bounds:layers", lam=3),
            _row(LAM, 3, "seeded:model:no-lp:layers", lam=3), _row(LAM, 4, "model:fits/empty", lam=3)])
    _write(tmp_path / "lambda_DS-X_0001of0002.csv", LAM, [_row(LAM, 5, "failed:SolverIncomplete:layers:empty", lam=3)])
    _write(tmp_path / "intervals_DS-X_0000of0002.csv", INT,
           [_row(INT, 1, "failed:SolverIncomplete", q=2, lo=3, hi=6), _row(INT, 1, "nomodel:layers", q=3, lo=4, hi=7),
            _row(INT, 2, "nomodel:layers", q=2, lo=3, hi=6), _row(INT, 2, "equivalent", q=3, lo=4, hi=7),
            _row(INT, 3, "nomodel:concat", q=2, lo=3, hi=6)])
    _write(tmp_path / "intervals_DS-X_0001of0002.csv", INT, [_row(INT, 5, "nomodel:layers", q=2, lo=3, hi=6)])
    _write(tmp_path / "intervals_DS-X.csv", INT, [_row(INT, 2, "nomodel:layers", q=2, lo=3, hi=6)])   # combined file
    before = {p: open(p).read() for p in glob.glob(str(tmp_path / "*.csv"))}
    lst = tmp_path / "rerun.txt"
    drop.main(["--res", str(tmp_path), "--dataset", "DS-X", "--chunklist", str(lst), "--dry-run"])
    assert {p: open(p).read() for p in glob.glob(str(tmp_path / "*.csv"))} == before and not lst.exists()
    drop.main(["--res", str(tmp_path), "--dataset", "DS-X", "--chunklist", str(lst)])
    with open(tmp_path / "intervals_DS-X_0000of0002.csv") as f:
        assert sorted(r["l"] for r in csv.DictReader(f)) == ["1", "1", "3"]
    for name in ("intervals_DS-X_0001of0002.csv", "intervals_DS-X.csv", "lambda_DS-X_0000of0002.csv"):
        assert open(tmp_path / name).read() == before[str(tmp_path / name)]
    assert lst.read_text() == "0\n"
    (backup,) = glob.glob(str(tmp_path / "backup_intervals_*"))
    assert open(os.path.join(backup, "intervals_DS-X_0000of0002.csv")).read() == \
        before[str(tmp_path / "intervals_DS-X_0000of0002.csv")]


def test_rerun_after_drop(monkeypatch, tmp_path):
    """A run without models, then the removal and a tolerant run: the item types with intervals are computed again
    with models and the results are complete and contain the exact values."""
    data = tmp_path / "data"
    data.mkdir()
    _write_skus(data / "DS-3_skus.csv")
    inst = load_instance(str(data / "DS-3_skus.csv"), "DS-3")
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    Lbar = max(t.L for t in inst.bin_types)
    ref = {it: algorithm1(it, qb, secs, Lbar, solver="highs") for it, qb in run.item_types(inst)}
    out = tmp_path / "res"
    base = ["--data", str(data), "--dataset", "DS-3", "--out", str(out), "--nchunks", "2", "--solver", "highs"]
    monkeypatch.setattr(blk, "decide_block", lambda *a, **k: pytest.fail("model solved in the bounds mode"))
    for c in ("0", "1"):
        run.main(base + ["--chunk", c, "--mode", "bounds"])
    lst = tmp_path / "rerun.txt"
    drop.main(["--res", str(out), "--dataset", "DS-3", "--chunklist", str(lst)])
    chunks = lst.read_text().split()
    assert chunks
    calls = []
    monkeypatch.setattr(blk, "decide_block", lambda *a, **k: calls.append(1) or ORIGINAL(*a, **k))
    for c in chunks:
        run.main(base + ["--chunk", c, "--mode", "tolerant"])
    assert calls                                                   # models were solved
    _combine(out, data)
    files = [out / "lambda_DS-3.csv"] + ([out / "intervals_DS-3.csv"] if (out / "intervals_DS-3.csv").exists() else [])
    bl = BlockLengths(inst, read_rows(files))
    for it, qb in run.item_types(inst):
        for sec in secs:
            for q in range(1, qb + 1):
                lam = ref[it][sec][q].lam
                assert bl.lam(it, sec, q, LOWER) <= lam <= bl.lam(it, sec, q, UPPER)
                assert bl.lam(it, sec, q, LOWER) == bl.lam(it, sec, q, UPPER)   # all exact now: no model fails
    monkeypatch.setattr(blk, "decide_block", ORIGINAL)
