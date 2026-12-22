#!/usr/bin/env python3
"""Runs the constructive heuristics again on one small instance and checks them against the result of
scripts/run_small.py on that instance, which gives z^LB, the bound of the solver z^B and, if the instance was solved
to optimality, z*. It is used to evaluate a new version of the heuristics without solving the model again.

Steps: read the instance and its block lengths (checked against the manifest; all exact) and the result
<instances>/<DS>/runs/<name>.json; compute the lower bound with the settings recorded in the result, whose value
must equal the recorded z^LB within a relative 1e-9; run the thirty-six heuristics, the priced rule with the
weights of the bound, and validate their solutions; check that no solution costs less than z^LB, than z^B (computed
from the raw bound of the solver as in scripts/aggregate_small.py) or z*; and check the three-dimensional
arrangement of up to --check3d random bins of the best solution, with blocks recomputed by Algorithm 1, whose lengths
must equal the stored ones. A failed check raises an exception and nothing is written.

Output in <instances>/<DS>/heuristics:
  <name>.json        one record per heuristic (cost, bins, groups, volumetric utilization, seconds), the weights,
                     the best heuristic (ties by the order of bindim.heuristics.HEURISTICS) and the 3D check
  <name>_best.json   the best solution: [[bin type id, [[sku id, q], ...]], ...]
An instance whose <name>.json exists is skipped unless --force is given.

Usage: python scripts/heuristics_small.py --instances results/small --dataset DS-2 --index 7 [--check3d 5]
       (--index i as in run_small.py; --all processes every instance of the manifest in turn)
"""
import argparse
import json
import math
import os
import random
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bindim.block import Inconsistency                                                  # noqa: E402
from bindim.data import fits_some_bin, load_instance                                    # noqa: E402
from bindim.lengths import LOWER, BlockLengths, read_rows                               # noqa: E402
from bindim.lower_bound import lower_bound                                              # noqa: E402
from aggregate_small import solver_bound                                                # noqa: E402
from run_small import (check3d_exact, environment, exact_X, pick, run_all_heuristics, sha256,  # noqa: E402
                       solution_json, write_json)


def load_case(dataset, folder, manifest, e):
    """The result of run_small.py for the instance e of the manifest, the instance and its block lengths (checked
    against the manifest; all exact), and the lower bound recomputed with the settings of that result, which must
    give the recorded z^LB within a relative 1e-9. Returns (result, instance, lengths, bound, seconds of the bound)."""
    name = e["name"]
    with open(os.path.join(folder, "runs", f"{name}.json")) as f:
        old = json.load(f)
    if old["name"] != name or old["skus"] != e["skus"]:
        raise ValueError(f"the result of {name} does not match the manifest")
    sp, lp = (os.path.join(folder, e["files"][k]["path"]) for k in ("skus", "lengths"))
    for k, p in (("skus", sp), ("lengths", lp)):
        if sha256(p) != e["files"][k]["sha256"]:
            raise ValueError(f"{p} differs from the file recorded in the manifest")
    inst = load_instance(sp, dataset, m=manifest["m"])
    if [s.id for s in inst.skus] != e["skus"]:
        raise ValueError("the SKUs differ from those of the manifest")
    if fits_some_bin(inst):
        raise ValueError("some SKUs fit in no bin type")
    lengths = BlockLengths(inst, read_rows([lp]))
    exact_X(inst, lengths)                                       # all block lengths exact: lower = upper
    # lower bound, as in the result (lower = upper block lengths, so its weights are those of the upper ones)
    st = old["settings"]
    t0 = time.time()
    b = lower_bound(inst, lengths, LOWER, rtol=st["bound_rtol"], max_sweeps=st["bound_sweeps"])
    bsec = round(time.time() - t0, 3)
    zLB = old["bound"]["value"]
    if abs(b.value - zLB) > 1e-9 * abs(zLB):
        raise Inconsistency(f"{name}: z^LB = {b.value!r} differs from the recorded {zLB!r}")
    return old, inst, lengths, b, bsec


def model_bounds(old, inst):
    """(z^LB, z^B, z* or None) of a result of run_small.py; z^B as in scripts/aggregate_small.py."""
    gcd = math.gcd(*(t.V for t in inst.bin_types))
    m = old["milp"]
    return old["bound"]["value"], solver_bound(old, gcd), (m["cost"] if m["outcome"] == "optimal" else None)


def process(a, folder, manifest, e):
    name = e["name"]
    outdir = os.path.join(folder, "heuristics")
    out = os.path.join(outdir, f"{name}.json")
    if os.path.exists(out) and not a.force:
        print(f"{name}: already done", flush=True)
        return
    started = time.time()
    old, inst, lengths, b, bsec = load_case(a.dataset, folder, manifest, e)
    Vitems = sum(s.d * s.volume for s in inst.skus)

    # ---- heuristics and checks against z^LB, z^B and z*
    heur, best, prep_sec = run_all_heuristics(inst, lengths, b.alpha, Vitems)
    m = old["milp"]
    zLB, zB, zstar = model_bounds(old, inst)
    for h in heur:
        z, tag = h["cost"], f"{name} {h['order']}:{h['rule']}:{h['opening']}"
        if z < zLB:
            raise Inconsistency(f"{tag}: cost {z} below z^LB = {zLB}")
        if zB is not None and z < zB:
            raise Inconsistency(f"{tag}: cost {z} below the bound of the solver {zB}")
        if zstar is not None and z < zstar:
            raise Inconsistency(f"{tag}: cost {z} below the optimal cost {zstar}")

    # ---- three-dimensional check of the best solution
    t0 = time.time()
    c3 = None
    if a.check3d > 0:
        rng = random.Random(f"{a.seed}:{name}:heuristics")
        chk, skp = check3d_exact(inst, lengths, best[1], a.check3d, rng, a.solver, a.threads, a.check3d_time_limit,
                                 int(a.max_nnz), {})
        c3 = dict(checked=chk, skipped=skp)

    rec = dict(dataset=a.dataset, name=name, n=e["n"], r=e["r"], skus=e["skus"], alpha=list(b.alpha),
               bound=dict(value=b.value, seconds=bsec), prepare_seconds=prep_sec, heuristics=heur,
               best_heuristic=":".join(best[0]), z_H=best[1].cost, check3d=c3,
               check3d_seconds=round(time.time() - t0, 3),
               settings=dict(check3d=a.check3d, check3d_time_limit=a.check3d_time_limit, solver_check3d=a.solver,
                             threads=a.threads, seed=a.seed, max_nnz=a.max_nnz),
               environment=environment())
    os.makedirs(outdir, exist_ok=True)
    write_json(os.path.join(outdir, f"{name}_best.json"), solution_json(best[1]))
    rec["environment"].update(seconds=round(time.time() - started, 1))
    write_json(out, rec)
    old_best = old["z_H"]
    print(f"{name}: best {rec['best_heuristic']} cost {best[1].cost} (before {old_best}, MILP {m['outcome']} "
          f"{m['cost']}), {time.time() - started:.0f} s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True, help="folder with <DS>/manifest_<DS>.json and <DS>/runs")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="every instance of the manifest")
    ap.add_argument("--check3d", type=int, default=5, help="random bins of the best solution checked in 3D")
    ap.add_argument("--check3d-time-limit", type=float, default=600, help="seconds per block model in the 3D check")
    ap.add_argument("--solver", default="gurobi", choices=["gurobi", "highs"],
                    help="solver of Algorithm 1 in the 3D check")
    ap.add_argument("--threads", type=int, default=4)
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
