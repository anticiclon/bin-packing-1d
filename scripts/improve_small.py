#!/usr/bin/env python3
"""Improvement with the exact model (Algorithm 3, Section 5 of the working document on the heuristics) on one small
instance, from the best solution of the heuristics computed by scripts/heuristics_small.py, and checks against the
result of scripts/run_small.py on that instance (z^LB, the bound of the solver z^B and, if known, z*).

Steps: read the instance, its block lengths and the result of run_small.py (as heuristics_small.py does, with the
lower bound recomputed and checked against the recorded z^LB); read the best heuristic solution; take the prices of
the bound; run Algorithm 3 with the initial size limit --nu, multiplied by --nu-factor at each new round (1: a
fixed limit) but never above --nu-cap, the time limit per part --part-time-limit and the total time limit
--time-limit; check that the final solution costs no less than z^LB, z^B and z*; and check the three-dimensional
arrangement of up to --check3d random bins of the final solution with blocks recomputed by Algorithm 1. A failed
check raises an exception and nothing is written.

Output in <instances>/<DS>/improve:
  <name>.json            start and final cost, the cost after every replacement with its time, one record per part
                         (round and its limit, bins, SKUs, items, nonzeros, outcome, time, costs) and their counts,
                         rounds, final limit, how the search stopped (examined, time, cap), settings, 3D check
  <name>_solution.json   the final solution: [[bin type id, [[sku id, q], ...]], ...]
An instance whose <name>.json exists is skipped unless --force is given.

Usage: python scripts/improve_small.py --instances results/small --dataset DS-2 --index 7
       [--nu 24107] [--nu-factor 2] [--nu-cap 5e7] [--part-time-limit 60] [--time-limit 3600] [--threads 8]
       [--check3d 5]
"""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bindim.block import Inconsistency                                                  # noqa: E402
from bindim.improve import bound_prices, improve                                        # noqa: E402
from bindim.milp1d import Solution1D                                                    # noqa: E402
from heuristics_small import load_case, model_bounds                                    # noqa: E402
from run_small import check3d_exact, environment, pick, solution_json, write_json       # noqa: E402


def process(a, folder, manifest, e):
    name = e["name"]
    outdir = os.path.join(folder, "improve")
    out = os.path.join(outdir, f"{name}.json")
    if os.path.exists(out) and not a.force:
        print(f"{name}: already done", flush=True)
        return
    started = time.time()
    old, inst, lengths, b, bsec = load_case(a.dataset, folder, manifest, e)
    with open(os.path.join(folder, "heuristics", f"{name}.json")) as f:
        heur = json.load(f)
    with open(os.path.join(folder, "heuristics", f"{name}_best.json")) as f:
        bins = [(t, [(sid, int(q)) for sid, q in gs]) for t, gs in json.load(f)]
    if heur["name"] != name or heur["skus"] != e["skus"]:
        raise ValueError(f"the heuristics of {name} do not match the manifest")
    V = {t.id: t.V for t in inst.bin_types}
    start = Solution1D(heur["z_H"], bins)
    if sum(V[t] for t, _ in bins) != start.cost:
        raise ValueError(f"{name}: the best heuristic solution does not cost z_H")
    prices = bound_prices(inst, lengths, b)

    res = improve(inst, lengths, start, prices, a.nu, a.part_time_limit, a.time_limit, threads=a.threads,
                  nu_factor=a.nu_factor, nu_cap=int(a.nu_cap))
    z = res.solution.cost
    zLB, zB, zstar = model_bounds(old, inst)
    if z < zLB or (zB is not None and z < zB) or (zstar is not None and z < zstar):
        raise Inconsistency(f"{name}: final cost {z} below z^LB = {zLB}, z^B = {zB} or z* = {zstar}")

    t0 = time.time()
    c3 = None
    if a.check3d > 0:
        rng = random.Random(f"{a.seed}:{name}:improve")
        chk, skp = check3d_exact(inst, lengths, res.solution, a.check3d, rng, a.solver, a.threads,
                                 a.check3d_time_limit, int(a.max_nnz), {})
        c3 = dict(checked=chk, skipped=skp)
    parts = res.parts
    rec = dict(dataset=a.dataset, name=name, n=e["n"], r=e["r"], skus=e["skus"], start_heuristic=heur["best_heuristic"],
               start_cost=start.cost, cost=z, history=res.history, stopped=res.stopped, seconds=res.seconds,
               parts_solved=len(parts), parts_improved=sum(p["improved"] for p in parts),
               parts_optimal=sum(p["outcome"] == "optimal" for p in parts),
               parts_failure=sum(p["outcome"] == "failure" for p in parts), seeds_skipped=res.skipped,
               rounds=res.rounds, nu_final=res.nu_final,
               bins=len(res.solution.bins), parts=parts, bound=dict(value=b.value, seconds=bsec), check3d=c3,
               check3d_seconds=round(time.time() - t0, 3),
               settings=dict(nu=a.nu, nu_factor=a.nu_factor, nu_cap=a.nu_cap, part_time_limit=a.part_time_limit,
                             time_limit=a.time_limit,
                             threads=a.threads, check3d=a.check3d, check3d_time_limit=a.check3d_time_limit,
                             solver_check3d=a.solver, seed=a.seed, max_nnz=a.max_nnz),
               environment=environment())
    os.makedirs(outdir, exist_ok=True)
    write_json(os.path.join(outdir, f"{name}_solution.json"), solution_json(res.solution))
    rec["environment"].update(seconds=round(time.time() - started, 1))
    write_json(out, rec)
    print(f"{name}: cost {start.cost} -> {z} ({res.stopped}, {res.rounds} rounds, {len(parts)} parts, "
          f"{rec['parts_improved']} improved, "
          f"{rec['parts_optimal']} optimal; MILP {old['milp']['outcome']} {old['milp']['cost']}), "
          f"{time.time() - started:.0f} s", flush=True)
    if rec["parts_failure"]:
        print(f"WARNING {name}: the model of {rec['parts_failure']} parts failed (see 'parts' in {out})", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True,
                    help="folder with <DS>/manifest_<DS>.json, <DS>/runs and <DS>/heuristics")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="every instance of the manifest")
    ap.add_argument("--nu", type=int, default=24107, help="initial limit on the nonzero coefficients of a part")
    ap.add_argument("--nu-factor", type=int, default=2, help="factor of the limit at each new round (1: fixed)")
    ap.add_argument("--nu-cap", type=float, default=5e7,
                    help="largest size limit (nonzeros), as the largest model of a whole instance in run_small.py")
    ap.add_argument("--part-time-limit", type=float, default=60.0, help="tau: seconds per part")
    ap.add_argument("--time-limit", type=float, default=3600.0, help="T: total seconds")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--check3d", type=int, default=5, help="random bins of the final solution checked in 3D")
    ap.add_argument("--check3d-time-limit", type=float, default=600, help="seconds per block model in the 3D check")
    ap.add_argument("--solver", default="gurobi", choices=["gurobi", "highs"],
                    help="solver of Algorithm 1 in the 3D check")
    ap.add_argument("--max-nnz", type=float, default=5e7, help="largest number of nonzeros of a block model")
    ap.add_argument("--seed", type=int, default=0, help="seed of the choice of the bins checked in three dimensions")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if (a.index is None) == (not a.all):
        sys.exit("give either --index or --all")
    folder = os.path.join(a.instances, a.dataset)
    with open(os.path.join(folder, f"manifest_{a.dataset}.json")) as f:
        manifest = json.load(f)
    if manifest["dataset"] != a.dataset:
        raise ValueError("the manifest belongs to another dataset")
    entries = manifest["instances"] if a.all else [pick(manifest, a.index)]
    for e in entries:
        process(a, folder, manifest, e)


if __name__ == "__main__":
    main()
