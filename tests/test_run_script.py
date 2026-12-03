import csv
import importlib.util
import json
import os

from bindim.block import INF, SolverIncomplete, algorithm1
from bindim.data import PlacedItem, SKU
from bindim.validate import validate_block

_spec = importlib.util.spec_from_file_location(
    "run_algorithm1", os.path.join(os.path.dirname(__file__), "..", "scripts", "run_algorithm1.py"))
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


def _failure(it, qbar, secs, Lbar, sec_fail, q_fail):
    """An exception as raised by algorithm1 when the block (sec_fail, q_fail) cannot be computed."""
    ref = algorithm1(it, qbar, secs, Lbar, solver="gurobi")
    order = sorted(set(secs), key=lambda s: (-s[0] * s[1], -s[0], -s[1]))
    e = SolverIncomplete("model too large: 123 nonzeros")
    e.partial = {s: ref[s][1:] for s in order[:order.index(sec_fail)]}
    e.partial[sec_fail] = ref[sec_fail][1:q_fail]
    e.case = dict(W=sec_fail[0], H=sec_fail[1], q=q_fail, LB=7, UB=INF)
    return ref, e


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_record_unfinished(tmp_path):
    out, tag = str(tmp_path), "DS-X_0000of0001"
    it1, it2 = (3, 5, 5, False), (2, 3, 4, True)
    secs = [(8, 7), (11, 15), (4, 7)]
    ref1, e1 = _failure(it1, 6, secs, 34, (8, 7), 4)
    _, e1b = _failure(it1, 6, secs, 34, (8, 7), 3)
    ref2, e2 = _failure(it2, 5, secs, 30, (11, 15), 2)
    run.record_unfinished(out, tag, "DS-X", it1, 6, e1)
    run.record_unfinished(out, tag, "DS-X", it2, 5, e2)
    run.record_unfinished(out, tag, "DS-X", it1, 6, e1b)         # relaunch of it1: its rows are replaced

    unf = _read(os.path.join(out, f"unfinished_{tag}.csv"))
    assert sorted(run._type_of(r) for r in unf) == sorted([it1, it2])
    r1 = next(r for r in unf if run._type_of(r) == it1)
    assert (r1["qbar"], r1["W"], r1["H"], r1["q"], r1["LB"], r1["UB"]) == ("6", "8", "7", "3", "7", "-1")
    assert r1["error"].startswith("SolverIncomplete: model too large")

    part = _read(os.path.join(out, f"partial_{tag}.csv"))
    for it, ref, e in ((it1, ref1, e1b), (it2, ref2, e2)):
        rows = [r for r in part if run._type_of(r) == it]
        assert len(rows) == sum(len(lst) for lst in e.partial.values())
        assert len({(r["W"], r["H"], r["q"]) for r in rows}) == len(rows)
        for r in rows:
            lam = ref[(int(r["W"]), int(r["H"]))][int(r["q"])].lam
            assert int(r["lam"]) == (-1 if lam == INF else lam)

    with open(os.path.join(out, f"partial_blocks_{tag}.jsonl")) as f:
        blocks = [json.loads(line) for line in f]
    for it, qbar, e in ((it1, 6, e1b), (it2, 5, e2)):
        bl = [b for b in blocks if tuple(b["type"]) == it]
        sec = (e.case["W"], e.case["H"])
        assert all((b["W"], b["H"]) == sec for b in bl)
        assert sorted(b["q"] for b in bl) == [q for q in range(1, e.case["q"]) if e.partial[sec][q - 1].lam != INF]
        t = SKU("item", *it[:3], d=qbar, n=qbar, rot=it[3])
        for b in bl:
            items = [PlacedItem("item", *u) for u in b["items"]]
            assert validate_block(t, items, b["q"], b["lam"], *sec) == b["lam"]


def test_remove_unfinished(tmp_path):
    """When an unfinished item type is completed, its rows disappear from the three files; others are kept."""
    out, tag = str(tmp_path), "DS-X_0000of0001"
    it1, it2 = (3, 5, 5, False), (2, 3, 4, True)
    secs = [(8, 7), (11, 15), (4, 7)]
    _, e1 = _failure(it1, 6, secs, 34, (8, 7), 4)
    _, e2 = _failure(it2, 5, secs, 30, (11, 15), 3)
    run.record_unfinished(out, tag, "DS-X", it1, 6, e1)
    run.record_unfinished(out, tag, "DS-X", it2, 5, e2)
    run.remove_unfinished(out, tag, it1)
    assert {run._type_of(r) for r in _read(os.path.join(out, f"unfinished_{tag}.csv"))} == {it2}
    assert {run._type_of(r) for r in _read(os.path.join(out, f"partial_{tag}.csv"))} == {it2}
    with open(os.path.join(out, f"partial_blocks_{tag}.jsonl")) as f:
        assert {tuple(json.loads(line)["type"]) for line in f} == {it2}
    run.remove_unfinished(str(tmp_path / "empty"), tag, it1)          # no files: nothing to do
