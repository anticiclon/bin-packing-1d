#!/usr/bin/env python3
"""Improvement with the exact model (Algorithm 3 of the working document on the heuristics) on a complete dataset,
from the cheapest solution of the thirty-six heuristics written by scripts/run_heuristics.py: the pilot run of the
document "The improvement with the exact model on the complete datasets: design of a pilot run".

Steps: read the dataset and its block lengths (exact values and bounds, as run_heuristics.py does); read the results
of run_heuristics.py (bound_<DS>.csv, heuristics_<DS>.csv, which must have one row for each of the thirty-six
heuristics, and the solutions solution_<DS>_<heuristic>.json) and take the cheapest solution, with ties broken by
the order of the heuristics in the code, after checking that its file has the recorded cost and number of bins and
that it passes the independent check; compute the valid lower bound
again and check it against the recorded value; run Algorithm 3 with the prices of that bound, the initial size limit
--nu, multiplied by --nu-factor at each new round up to --nu-cap, the time limit per part --part-time-limit and the
total time limit --time-limit, with the parts solved one at a time with --threads threads or, with --workers k,
by the parallel variant of Section 8 of the design (k parts at a time, each by a worker with --threads threads); save
the solution at each time of --checkpoints (the solution as it was at that time,
checked by the independent routine before it is written); and check that the final cost is not below the bound.
A failed check raises an exception.

Output in --out:
  pilot_<DS>.json             starting solution, bound, settings, result (cost, bins, how the search stopped, rounds,
                              final limit), the cost after every replacement with its time, the end of every round,
                              the checkpoints, one record per part (round and limit, bins, SKUs, items, nonzeros,
                              outcome, solver and build times, costs, bins not examined and their slack after it,
                              and, with --workers, its worker, the time it was sent and the keys of its bins), the
                              bins not examined at the end, peak memory (of the workers too) and environment
  solution_<DS>_<t>s.json     the solution saved at t seconds: [[bin type id, [[sku id, q], ...]], ...]
An existing pilot_<DS>.json is not overwritten unless --force is given.

Usage: python scripts/improve_full.py --data data --dataset DS-1 --lengths results/DS-1/lambda_DS-1.csv \
           --intervals results/DS-1/intervals_DS-1.csv --heuristics-dir results/DS-1/heuristics \
           --out results/DS-1/pilot [--nu 24107] [--nu-factor 2] [--nu-cap 5e7] [--part-time-limit 60] \
           [--time-limit 14400] [--checkpoints 3600 7200 14400] [--threads 8] [--workers 8 --threads 1]
"""
import argparse
import csv
import glob
import json
import os
import resource
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bindim.block import Inconsistency                                         # noqa: E402
from bindim.data import fits_some_bin, load_instance                           # noqa: E402
from bindim.heuristics import HEURISTICS, validate                             # noqa: E402
from bindim.improve import bound_prices, improve                               # noqa: E402
from bindim.lengths import LOWER, BlockLengths, read_rows                      # noqa: E402
from bindim.lower_bound import lower_bound                                     # noqa: E402
from bindim.milp1d import Solution1D                                           # noqa: E402
from run_small import environment, solution_json, write_json                   # noqa: E402


def expand(patterns):
    files = []
    for pat in patterns:
        found = sorted(glob.glob(pat))
        if not found:
            sys.exit(f"no file matches {pat}")
        files += found
    return files


def read_start(hdir, dataset, inst, lengths):
    """The cheapest heuristic solution recorded in hdir, ties broken by the order of HEURISTICS; its file must have
    the recorded cost and number of bins and pass the independent check."""
    with open(os.path.join(hdir, f"heuristics_{dataset}.csv")) as f:
        rows = list(csv.DictReader(f))
    names = [(r["order"], r["rule"], r["opening"]) for r in rows]
    if len(names) != len(HEURISTICS) or set(names) != set(HEURISTICS):
        raise ValueError(f"heuristics_{dataset}.csv must have one row for each of the {len(HEURISTICS)} heuristics")
    pos = {h: i for i, h in enumerate(HEURISTICS)}
    best = min(rows, key=lambda r: (int(r["cost"]), pos[(r["order"], r["rule"], r["opening"])]))
    h = (best["order"], best["rule"], best["opening"])
    with open(os.path.join(hdir, f"solution_{dataset}_{'_'.join(h)}.json")) as f:
        bins = [(tid, [(sid, int(q)) for sid, q in gs]) for tid, gs in json.load(f)]
    V = {t.id: t.V for t in inst.bin_types}
    cost = sum(V[tid] for tid, _ in bins)
    if cost != int(best["cost"]) or len(bins) != int(best["bins"]):
        raise ValueError(f"the solution of {':'.join(h)} does not have the recorded cost and number of bins")
    sol = Solution1D(cost, bins)
    if validate(inst, lengths, sol) != cost:
        raise RuntimeError("cost mismatch")
    return ":".join(h), sol, len(rows)


def recorded_bound(hdir, dataset):
    with open(os.path.join(hdir, f"bound_{dataset}.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["lengths"] == LOWER]
    if len(rows) != 1:
        raise ValueError(f"bound_{dataset}.csv must have exactly one row with the lower block lengths")
    return float(rows[0]["value"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--lengths", nargs="+", required=True, help="CSV files (or patterns) with exact block lengths")
    ap.add_argument("--intervals", nargs="*", default=[], help="CSV files (or patterns) with columns lo and hi")
    ap.add_argument("--heuristics-dir", required=True, help="output folder of run_heuristics.py (with solutions)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nu", type=int, default=24107, help="initial limit on the nonzero coefficients of a part")
    ap.add_argument("--nu-factor", type=int, default=2, help="factor of the limit at each new round (1: fixed)")
    ap.add_argument("--nu-cap", type=float, default=5e7, help="largest size limit (nonzeros)")
    ap.add_argument("--part-time-limit", type=float, default=60.0, help="tau: seconds per part")
    ap.add_argument("--time-limit", type=float, default=14400.0, help="T_p: total seconds")
    ap.add_argument("--checkpoints", type=float, nargs="*", default=[3600.0, 7200.0, 14400.0],
                    help="seconds at which the solution is saved")
    ap.add_argument("--threads", type=int, default=8, help="threads of each part (of each worker with --workers)")
    ap.add_argument("--workers", type=int, default=None, help="parallel variant with this number of workers")
    ap.add_argument("--bound-rtol", type=float, default=1e-6, help="as in run_heuristics.py")
    ap.add_argument("--bound-sweeps", type=int, default=50, help="as in run_heuristics.py")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"pilot_{a.dataset}.json")
    if os.path.exists(out) and not a.force:
        sys.exit(f"{out} exists; use --force to run again")
    started = time.time()
    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset, m=a.m)
    if fits_some_bin(inst):
        sys.exit("some SKUs fit in no bin type")
    t0 = time.time()
    lengths = BlockLengths(inst, read_rows(expand(a.lengths + a.intervals)))
    read_seconds = time.time() - t0
    print(f"block lengths read in {read_seconds:.0f} s", flush=True)
    t0 = time.time()
    hname, start, nheur = read_start(a.heuristics_dir, a.dataset, inst, lengths)
    start_seconds = time.time() - t0
    print(f"starting solution: {hname}, cost {start.cost}, {len(start.bins)} bins ({nheur} heuristics read)",
          flush=True)
    t0 = time.time()
    b = lower_bound(inst, lengths, LOWER, rtol=a.bound_rtol, max_sweeps=a.bound_sweeps)
    bound_seconds = time.time() - t0
    zrec = recorded_bound(a.heuristics_dir, a.dataset)
    if abs(b.value - zrec) > 1e-9 * abs(zrec):
        raise Inconsistency(f"bound {b.value!r} differs from the recorded value {zrec!r}")
    prices = bound_prices(inst, lengths, b)
    print(f"bound {b.value:.6e} recomputed in {bound_seconds:.0f} s", flush=True)

    files = {}

    def on_checkpoint(c, sol):
        name = f"solution_{a.dataset}_{int(round(c))}s.json"
        write_json(os.path.join(a.out, name), solution_json(sol))
        files[c] = name
        print(f"checkpoint {c:.0f} s: cost {sol.cost}, {len(sol.bins)} bins", flush=True)

    res = improve(inst, lengths, start, prices, a.nu, a.part_time_limit, a.time_limit, threads=a.threads,
                  nu_factor=a.nu_factor, nu_cap=int(a.nu_cap), checkpoints=a.checkpoints, on_checkpoint=on_checkpoint,
                  workers=a.workers)
    z = res.solution.cost
    if z < b.value:
        raise Inconsistency(f"final cost {z} below the lower bound {b.value}")
    for c in res.checkpoints:
        c["file"] = files[c["at"]]
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_children_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss      # the largest worker, once ended
    rec = dict(dataset=a.dataset, start=dict(heuristic=hname, cost=start.cost, bins=len(start.bins)),
               bound=dict(value=b.value, recorded=zrec, seconds=round(bound_seconds, 1)),
               result=dict(cost=z, bins=len(res.solution.bins), stopped=res.stopped, rounds=res.rounds,
                           nu_final=res.nu_final, seconds=res.seconds, seeds_skipped=res.skipped,
                           parts=len(res.parts), parts_improved=sum(p["improved"] for p in res.parts),
                           final_open=res.final_open, final_open_slack=res.final_open_slack),
               history=res.history, round_ends=res.round_ends, checkpoints=res.checkpoints, parts=res.parts,
               settings=dict(nu=a.nu, nu_factor=a.nu_factor, nu_cap=a.nu_cap, part_time_limit=a.part_time_limit,
                             time_limit=a.time_limit, checkpoints=a.checkpoints, threads=a.threads,
                             workers=a.workers,
                             bound_rtol=a.bound_rtol, bound_sweeps=a.bound_sweeps, lengths=a.lengths,
                             intervals=a.intervals, heuristics_dir=a.heuristics_dir),
               timing=dict(read_lengths=round(read_seconds, 1), read_start=round(start_seconds, 1),
                           total=round(time.time() - started, 1)),
               peak_memory_gb=round(peak_kb / 2 ** 20, 3), peak_memory_workers_gb=round(peak_children_kb / 2 ** 20, 3),
               environment=environment())
    write_json(out, rec)
    who = a.dataset if a.workers is None else f"{a.dataset} ({a.workers} workers)"
    print(f"{who}: cost {start.cost} -> {z} ({res.stopped}, {res.rounds} rounds, {len(res.parts)} parts, "
          f"{rec['result']['parts_improved']} improved), bins not examined at the end {res.final_open}, "
          f"{rec['timing']['total']:.0f} s, peak memory {rec['peak_memory_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
