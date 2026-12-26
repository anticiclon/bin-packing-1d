#!/usr/bin/env python3
"""Merges the jobs of a candidate of the third pilot (design of the third pilot, Sections 2 and 4).

Reads the records job_<DS>_*.json of --jobs-dir (scripts/improve_jobs.py) and checks that they are the P jobs of one
candidate on one dataset: the same settings and starting solution, the indices 0..P-1, and groups that form a
partition of the bins of the starting solution, each with the cost of its bins (whether a job read its group from a
groups file or formed it itself does not matter once the groups form that partition). At each checkpoint the
solutions of the jobs are joined (Proposition 1), and the union must pass the independent check of Definition 4.4
for the whole dataset and cost the sum of the costs of the jobs.

Output in --out-dir:
  solution_<DS>_<c>s.json   the solution of the candidate at each checkpoint c
  candidate_<DS>.json       the candidate: settings, start, bound, the cost and bins at each checkpoint, the history
                            of the total cost, the node-hours, and for each job its size, the local search (moves,
                            cost before and after), rounds and their ends, parts and improving parts, the share of
                            the parts of the first round solved to optimality within tau, rho at the last checkpoint,
                            the share of the time of its workers outside the solver, and its peak memory

Usage: python scripts/merge_jobs.py --data data --dataset DS-2 --lengths results/DS-2/lambda_DS-2.csv \
           --intervals results/DS-2/intervals_DS-2.csv --heuristics-dir results/DS-2/heuristics \
           --jobs-dir results/DS-2/third/A --out-dir results/DS-2/third/A/merged
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bindim.data import load_instance                                          # noqa: E402
from bindim.heuristics import validate                                         # noqa: E402
from bindim.jobs import total_history                                          # noqa: E402
from bindim.lengths import BlockLengths, read_rows                             # noqa: E402
from bindim.milp1d import Solution1D                                           # noqa: E402
from improve_full import expand, read_start                                    # noqa: E402
from run_small import solution_json, write_json                                # noqa: E402

SAME = ("candidate", "start", "bound")
SETTINGS = ("nu", "nu_factor", "nu_cap", "part_time_limit", "time_limit", "checkpoints", "threads", "workers",
            "ls_time_limit", "ls_partners")


def read_solution(path):
    with open(path) as f:
        return [(tid, [(sid, int(q)) for sid, q in gs]) for tid, gs in json.load(f)]


def job_summary(r):
    parts = r["parts"]
    first = [p for p in parts if p["round"] == 1]
    last = r["checkpoints"][-1]
    rho = None
    if last.get("open_slack") is not None and last["cost"] > r["group"]["lb"]:
        rho = last["open_slack"] / (last["cost"] - r["group"]["lb"])
    ls = r["local_search"]
    improve_seconds = r["result"]["seconds"] - (ls["elapsed"] if ls else 0.0)
    k = int(r["settings"]["workers"] or 1)
    solver = sum(p["solve_seconds"] for p in parts)
    return dict(index=r["candidate"]["index"], bins=r["group"]["bins"], skus=r["group"]["skus"],
                cost_start=r["group"]["cost"], lb=r["group"]["lb"],
                cost_after_ls=ls["cost_end"] if ls else None, ls_seconds=ls["elapsed"] if ls else None,
                ls_stopped=ls["stopped"] if ls else None, ls_moves=ls["moves"] if ls else None,
                cost_end=last["cost"], stopped=r["result"]["stopped"], rounds=r["result"]["rounds"],
                round_ends=r["round_ends"], parts=len(parts), parts_improved=r["result"]["parts_improved"],
                share_optimal_first=(sum(p["outcome"] == "optimal" for p in first) / len(first)) if first else None,
                rho_last=rho, outside_solver=(1 - solver / (k * improve_seconds)) if improve_seconds > 0 else None,
                seconds=r["timing"]["total"], peak_memory_gb=r["peak_memory_gb"],
                peak_memory_workers_gb=r["peak_memory_workers_gb"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--lengths", nargs="+", required=True)
    ap.add_argument("--intervals", nargs="*", default=[])
    ap.add_argument("--heuristics-dir", required=True)
    ap.add_argument("--jobs-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    paths = sorted(glob.glob(os.path.join(a.jobs_dir, f"job_{a.dataset}_*.json")))
    if not paths:
        sys.exit(f"no job_{a.dataset}_*.json in {a.jobs_dir}")
    recs = [json.load(open(p)) for p in paths]
    r0 = recs[0]
    P = r0["candidate"]["jobs"]
    for r in recs:
        if r["dataset"] != a.dataset:
            sys.exit(f"a record of {r['dataset']} in the jobs of {a.dataset}")
        for key in SAME:
            x, y = dict(r[key]), dict(r0[key])
            for f in ("index", "seconds", "groups_file"):          # where the groups came from is checked below:
                x.pop(f, None), y.pop(f, None)                    # they must form a partition of the start
            if x != y:
                sys.exit(f"the jobs differ in {key}: {x} and {y}")
        if any(r["settings"][k] != r0["settings"][k] for k in SETTINGS):
            sys.exit("the jobs have different settings")
    idx = sorted(r["candidate"]["index"] for r in recs)
    if idx != list(range(P)):
        missing = sorted(set(range(P)) - set(idx))
        sys.exit(f"{len(recs)} jobs of {P}: missing {missing}" if missing else "repeated jobs")
    recs.sort(key=lambda r: r["candidate"]["index"])

    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset, m=a.m)
    lengths = BlockLengths(inst, read_rows(expand(a.lengths + a.intervals)))
    hname, start, _ = read_start(a.heuristics_dir, a.dataset, inst, lengths)
    if hname != r0["start"]["heuristic"] or start.cost != r0["start"]["cost"]:
        sys.exit("the jobs did not start from the cheapest heuristic solution of the heuristics folder")
    V = {t.id: t.V for t in inst.bin_types}
    cover = sorted(k for r in recs for k in r["group"]["indices"])
    if cover != list(range(len(start.bins))):
        sys.exit("the groups of the jobs do not form a partition of the bins of the starting solution")
    for r in recs:
        if sum(V[start.bins[k][0]] for k in r["group"]["indices"]) != r["group"]["cost"]:
            sys.exit(f"job {r['candidate']['index']}: its starting cost is not that of its bins")

    os.makedirs(a.out_dir, exist_ok=True)
    checkpoints = []
    for i, c in enumerate(r0["settings"]["checkpoints"]):
        bins, cost = [], 0
        for r in recs:
            cp = r["checkpoints"][i]
            if cp["at"] != c:
                sys.exit(f"job {r['candidate']['index']} has no checkpoint at {c} s")
            sol = read_solution(os.path.join(a.jobs_dir, cp["file"]))
            if sum(V[tid] for tid, _ in sol) != cp["cost"] or len(sol) != cp["bins"]:
                sys.exit(f"job {r['candidate']['index']}: the solution at {c} s is not the one recorded")
            bins += sol
            cost += cp["cost"]
        merged = Solution1D(cost, bins)
        if validate(inst, lengths, merged) != cost:
            raise RuntimeError("cost mismatch")
        name = f"solution_{a.dataset}_{int(round(c))}s.json"
        write_json(os.path.join(a.out_dir, name), solution_json(merged))
        checkpoints.append(dict(at=c, cost=cost, bins=len(bins), file=name))
        print(f"{a.dataset} at {c:.0f} s: cost {cost}, {len(bins)} bins (checked)", flush=True)
    jobs = [job_summary(r) for r in recs]
    cand = dict(r0["candidate"], index=None)
    cand["groups_file"] = sorted({str(r["candidate"].get("groups_file")) for r in recs})
    rec = dict(dataset=a.dataset, candidate=cand, start=r0["start"], bound=r0["bound"],
               settings={k: r0["settings"][k] for k in SETTINGS}, checkpoints=checkpoints,
               history=total_history([r["history"] for r in recs]),
               node_hours=round(sum(j["seconds"] for j in jobs) / 3600, 2), jobs=jobs)
    write_json(os.path.join(a.out_dir, f"candidate_{a.dataset}.json"), rec)
    z = r0["bound"]["value"]
    print(f"{a.dataset}: {P} jobs, cost {start.cost} -> {checkpoints[-1]['cost']} "
          f"(gap {100 * (checkpoints[-1]['cost'] - z) / z:.2f}%), {rec['node_hours']} node-hours", flush=True)


if __name__ == "__main__":
    main()
