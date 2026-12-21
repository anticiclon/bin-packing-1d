#!/usr/bin/env python3
"""Runs one small instance of the experiments on small instances (design of the experiments, Sections 3 and 4).

Steps, in this order: read the instance and its block lengths (which must all be exact) and check them against the
manifest; compute the lower bound z^LB with the lower block lengths (equal to the upper ones here); run the
thirty-six constructive heuristics, the priced rule with the weights of the bound, and validate their solutions;
take the best heuristic solution (ties broken by the order of bindim.heuristics.HEURISTICS)
as starting solution and z^UB, and the candidate bins |J_t| by equation (9); count the size of model (10)-(16);
solve its linear relaxation and the model itself, from the starting solution; validate the final solution
(Definition 4.4, cost); check the three-dimensional arrangement of up to --check3d random bins of the final solution
and of the best heuristic solution, with blocks recomputed by Algorithm 1, whose lengths must equal the stored
ones; and check z^LB <= z^MILP, z^LP <= z^MILP (if the relaxation was solved to optimality) and z^MILP <= z^h for
every heuristic h. A failed check raises an exception and no result is written.

Output in <instances>/<DS>/runs:
  <name>.json                   all the quantities recorded for the instance (Table 3 of the design)
  <name>_milp.json              final solution of the model: [[bin type id, [[sku id, q], ...]], ...]
  <name>_best_heuristic.json    starting solution, in the same format
  <name>_milp.log, <name>_lp.log  logs of Gurobi
An instance whose <name>.json exists is skipped unless --force is given. Costs and bounds are total bin volumes in
(0.01 cm)^3; times are wall-clock seconds.

Usage: python scripts/run_small.py --instances results/small --dataset DS-2 --index 7 [--threads 8]
       (--index i selects the size number i // replicates and the replicate i % replicates + 1 of the manifest;
        --n and --r select an instance directly)
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import socket
import subprocess
import sys
import time
from fractions import Fraction

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bindim.block import Inconsistency, SolverIncomplete, algorithm1                    # noqa: E402
from bindim.data import Instance, PackedBin, PlacedItem, SKU, fits_some_bin, load_instance  # noqa: E402
from bindim.heuristics import HEURISTICS, OPENINGS, Prepared, construct, validate         # noqa: E402
from bindim.lengths import INF, LOWER, UPPER, BlockLengths, read_rows                    # noqa: E402
from bindim.lower_bound import lower_bound                                               # noqa: E402
from bindim.milp1d import check_1d, model_size, num_candidate_bins, run_milp, solve_lp_relaxation  # noqa: E402
from bindim.validate import validate_solution                                            # noqa: E402

try:
    from gurobipy import GurobiError
except ImportError:                                  # HiGHS only
    class GurobiError(Exception):
        pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick(manifest, index=None, n=None, r=None):
    """Entry of the manifest selected by its index (size number index // R, replicate index % R + 1) or by (n, r)."""
    if index is not None:
        R, sizes = manifest["replicates"], manifest["sizes"]
        if not 0 <= index < R * len(sizes):
            raise ValueError(f"index {index} outside 0..{R * len(sizes) - 1}")
        n, r = sizes[index // R], index % R + 1
    found = [e for e in manifest["instances"] if e["n"] == n and e["r"] == r]
    if len(found) != 1:
        raise ValueError(f"no single instance with n = {n} and r = {r} in the manifest")
    return found[0]


def exact_X(inst, lengths):
    """{(sku id, q, bin type id): X*} for the finite values, from lengths in which lower = upper everywhere."""
    if (lengths.lo != lengths.hi).any():
        raise ValueError("the block lengths of a small instance must all be exact")
    X = {}
    for s in inst.skus:
        for t in inst.bin_types:
            for q in range(1, s.nbar + 1):
                v = lengths.X(s, q, t, UPPER)
                if v != INF:
                    X[(s.id, q, t.id)] = int(v)
    return X


def check3d_exact(inst, lengths, sol, k, rng, solver, threads, time_limit, max_nnz, cache):
    """Rebuilds k random bins of `sol` with blocks recomputed by Algorithm 1 for the cross-section of each bin and
    checks them with the validator; each recomputed block length must equal the stored exact one. A bin with a block
    that Algorithm 1 cannot compute within the limits is skipped. Returns (checked, skipped)."""
    skus = {s.id: s for s in inst.skus}
    types = {t.id: t for t in inst.bin_types}
    Lbar = max(t.L for t in inst.bin_types)
    picked = rng.sample(range(len(sol.bins)), min(k, len(sol.bins)))
    bins, count, skipped = [], {}, 0
    for j in sorted(picked):
        tid, groups = sol.bins[j]
        t = types[tid]
        items, x0 = [], 0
        try:
            for sid, q in groups:
                s = skus[sid]
                key = (s.item_type, (t.W, t.H), q)
                if key not in cache:
                    cache[key] = algorithm1(s.item_type, q, [(t.W, t.H)], Lbar, solver=solver, threads=threads,
                                            time_limit=time_limit, max_nnz=max_nnz)[(t.W, t.H)][q]
                r = cache[key]
                if r.lam != lengths.lam(s.item_type, (t.W, t.H), q, LOWER):
                    raise Inconsistency(f"recomputed block length {r.lam} of ({sid}, {q}) in {tid} differs from "
                                        f"the stored one {lengths.lam(s.item_type, (t.W, t.H), q, LOWER)}")
                items += [PlacedItem(sid, u.x + x0, u.y, u.z, u.dx, u.dy, u.dz) for u in r.items]
                x0 += r.lam
        except (SolverIncomplete, MemoryError, GurobiError):  # limits of the solver: the bin is not checked
            skipped += 1
            continue
        bins.append(PackedBin(tid, items))
        for sid, q in groups:
            count[sid] = count.get(sid, 0) + q
    if bins:
        sub = Instance(skus=tuple(SKU(sid, skus[sid].l, skus[sid].w, skus[sid].h, d=c, n=skus[sid].n,
                                      rot=skus[sid].rot) for sid, c in sorted(count.items())),
                       bin_types=inst.bin_types, m=inst.m)
        validate_solution(sub, bins)
    return len(bins), skipped


def run_all_heuristics(inst, lengths, alpha, Vitems):
    """The thirty-six heuristics, each solution validated. Returns (one record per heuristic, (heuristic, solution)
    of the cheapest solution with ties by the order of HEURISTICS, seconds to prepare the shared data)."""
    t0 = time.time()
    prep = Prepared(inst, lengths, alpha)
    for rule in OPENINGS:
        prep.opening_table(rule)
    prep_sec = round(time.time() - t0, 3)
    heur, best = [], None
    for h in HEURISTICS:
        t0 = time.time()
        sol = construct(prep, *h)
        sec = time.time() - t0
        if validate(inst, lengths, sol) != sol.cost:
            raise RuntimeError(f"{':'.join(h)}: cost mismatch")
        heur.append(dict(order=h[0], rule=h[1], opening=h[2], cost=sol.cost, bins=len(sol.bins),
                         groups=sum(len(gs) for _, gs in sol.bins), eta=float(Fraction(Vitems, sol.cost)),
                         seconds=round(sec, 3)))
        if best is None or sol.cost < best[1].cost:
            best = (h, sol)
    return heur, best, prep_sec


def solution_json(sol):
    return [[tid, [[sid, q] for sid, q in groups]] for tid, groups in sol.bins]


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def environment():
    try:
        import gurobipy
        grb = ".".join(map(str, gurobipy.gurobi.version()))
    except ImportError:
        grb = None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    return dict(python=platform.python_version(), numpy=np.__version__, gurobi=grb, commit=commit,
                host=socket.gethostname())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True, help="folder with <DS>/manifest_<DS>.json")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--r", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=3600, help="seconds for the integer model")
    ap.add_argument("--lp-time-limit", type=float, default=3600, help="seconds for the linear relaxation")
    ap.add_argument("--max-nnz", type=float, default=5e7, help="largest number of nonzeros of a model that is built")
    ap.add_argument("--check3d", type=int, default=20, help="random bins checked in three dimensions per solution")
    ap.add_argument("--check3d-time-limit", type=float, default=600, help="seconds per block model in the 3D check")
    ap.add_argument("--solver", default="gurobi", choices=["gurobi", "highs"], help="solver of Algorithm 1 in the 3D check")
    ap.add_argument("--seed", type=int, default=0, help="seed of the choice of the bins checked in three dimensions")
    ap.add_argument("--bound-rtol", type=float, default=1e-6)
    ap.add_argument("--bound-sweeps", type=int, default=50)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if (a.index is None) == (a.n is None or a.r is None):
        sys.exit("give either --index or both --n and --r")

    folder = os.path.join(a.instances, a.dataset)
    with open(os.path.join(folder, f"manifest_{a.dataset}.json")) as f:
        manifest = json.load(f)
    if manifest["dataset"] != a.dataset:
        raise ValueError("the manifest belongs to another dataset")
    e = pick(manifest, a.index, a.n, a.r)
    name = e["name"]
    runs = os.path.join(folder, "runs")
    os.makedirs(runs, exist_ok=True)
    out = os.path.join(runs, f"{name}.json")
    if os.path.exists(out) and not a.force:
        print(f"{name}: already done", flush=True)
        return
    started = time.time()
    sp, lp = (os.path.join(folder, e["files"][k]["path"]) for k in ("skus", "lengths"))
    for k, p in (("skus", sp), ("lengths", lp)):
        if sha256(p) != e["files"][k]["sha256"]:
            raise ValueError(f"{p} differs from the file recorded in the manifest")

    # ---- instance and block lengths
    inst = load_instance(sp, a.dataset, m=manifest["m"])
    if [s.id for s in inst.skus] != e["skus"]:
        raise ValueError("the SKUs differ from those of the manifest")
    if fits_some_bin(inst):
        raise ValueError("some SKUs fit in no bin type")
    lengths = BlockLengths(inst, read_rows([lp]))
    X = exact_X(inst, lengths)
    Vitems = sum(s.d * s.volume for s in inst.skus)
    rec = dict(dataset=a.dataset, name=name, n=e["n"], r=e["r"], seed=e["seed"], skus=e["skus"],
               items=sum(s.d for s in inst.skus), item_types=len(lengths.types), F=len(X), volume_items=Vitems,
               settings=dict(threads=a.threads, time_limit=a.time_limit, lp_time_limit=a.lp_time_limit,
                             max_nnz=a.max_nnz, check3d=a.check3d, check3d_time_limit=a.check3d_time_limit,
                             solver_check3d=a.solver, seed=a.seed, bound_rtol=a.bound_rtol,
                             bound_sweeps=a.bound_sweeps, m=inst.m),
               environment=environment())
    print(f"{name}: {len(inst.skus)} SKUs, {rec['items']} items, {rec['item_types']} item types, |F| = {len(X)}",
          flush=True)

    # ---- lower bound (lower = upper block lengths here, so its weights are those of the bound with the upper ones)
    t0 = time.time()
    b = lower_bound(inst, lengths, LOWER, rtol=a.bound_rtol, max_sweeps=a.bound_sweeps)
    rec["bound"] = dict(value=b.value, unscaled=b.unscaled, gamma=b.gamma, alpha=list(b.alpha), sweeps=b.sweeps,
                        seconds=round(time.time() - t0, 3))

    # ---- heuristics
    rec["heuristics"], best, rec["prepare_seconds"] = run_all_heuristics(inst, lengths, b.alpha, Vitems)
    rec["best_heuristic"] = ":".join(best[0])
    zH = best[1].cost
    rec["z_H"] = zH
    print(f"{name}: best heuristic {rec['best_heuristic']} cost {zH}, z^LB = {b.value:.6e}", flush=True)

    # ---- model (10)-(16): size, linear relaxation and integer model from the best heuristic solution
    J = num_candidate_bins(inst, zH)
    size = model_size(inst, X, J)
    lpr = solve_lp_relaxation(inst, X, J, threads=a.threads, time_limit=a.lp_time_limit, max_nnz=a.max_nnz,
                              log_file=os.path.join(runs, f"{name}_lp.log"))
    rec["lp"] = dict(status=lpr.status, value=lpr.value, message=lpr.message, build_seconds=round(lpr.build_seconds, 3),
                     seconds=round(lpr.solve_seconds, 3))
    res = run_milp(inst, X, J, start=best[1], threads=a.threads, time_limit=a.time_limit, max_nnz=a.max_nnz,
                   log_file=os.path.join(runs, f"{name}_milp.log"))
    zM = None if res.solution is None else res.solution.cost
    rec["milp"] = dict(outcome=res.outcome, status=res.status, message=res.message, J=size.J,
                       candidate_bins=size.bins, binaries=size.variables,
                       beta=size.beta, omega=size.omega, constraints=size.constraints, nonzeros=size.nonzeros,
                       start_cost=res.start_cost, cost=zM, bound=res.bound, bound_raw=res.bound_raw,
                       gcd=math.gcd(*(t.V for t in inst.bin_types)), objval_raw=res.objval_raw,
                       int_violation=res.int_violation,
                       build_seconds=round(res.build_seconds, 3), seconds=round(res.solve_seconds, 3),
                       nodes=res.nodes, time_best=res.time_best, improvements=res.improvements,
                       bins=None if res.solution is None else len(res.solution.bins),
                       eta=None if zM is None else float(Fraction(Vitems, zM)))
    print(f"{name}: MILP {res.outcome}, cost {zM}, bound {res.bound}, {res.solve_seconds:.1f} s; "
          f"LP {lpr.status} {lpr.value}", flush=True)

    # ---- checks of the values
    if not b.value <= zH:
        raise Inconsistency(f"z^LB = {b.value} above the best heuristic cost {zH}")
    if zM is not None:
        check_1d(inst, X, res.solution)
        if not b.value <= zM:
            raise Inconsistency(f"z^LB = {b.value} above z^MILP = {zM}")
        if lpr.status == "optimal" and not lpr.value <= zM * (1 + 1e-9):
            raise Inconsistency(f"z^LP = {lpr.value} above z^MILP = {zM}")
        if any(zM > h["cost"] for h in rec["heuristics"]):
            raise Inconsistency("z^MILP above the cost of a heuristic")
        if (res.bound is not None and res.bound > zM) or (res.outcome == "optimal" and res.bound != zM):
            raise Inconsistency(f"bound {res.bound} inconsistent with z^MILP = {zM}")
    if lpr.status == "optimal" and not lpr.value <= zH * (1 + 1e-9):
        raise Inconsistency(f"z^LP = {lpr.value} above the best heuristic cost {zH}")

    # ---- three-dimensional check of a sample of bins
    rng, cache = random.Random(f"{a.seed}:{name}"), {}
    t0 = time.time()
    c3 = {}
    if a.check3d > 0:
        if res.solution is not None:
            c3["milp"] = check3d_exact(inst, lengths, res.solution, a.check3d, rng, a.solver, a.threads,
                                       a.check3d_time_limit, int(a.max_nnz), cache)
        c3["best_heuristic"] = check3d_exact(inst, lengths, best[1], a.check3d, rng, a.solver, a.threads,
                                             a.check3d_time_limit, int(a.max_nnz), cache)
    rec["check3d"] = {k: dict(checked=v[0], skipped=v[1]) for k, v in c3.items()}
    rec["check3d_seconds"] = round(time.time() - t0, 3)

    # ---- output
    if res.solution is not None:
        write_json(os.path.join(runs, f"{name}_milp.json"), solution_json(res.solution))
    write_json(os.path.join(runs, f"{name}_best_heuristic.json"), solution_json(best[1]))
    rec["environment"].update(started=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
                              finished=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds=round(time.time() - started, 1))
    write_json(out, rec)
    print(f"{name}: done in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
