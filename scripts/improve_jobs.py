#!/usr/bin/env python3
"""One job of a candidate of the third pilot (design of the third pilot, Sections 2 to 4).

The starting solution is the cheapest of the thirty-six heuristic solutions (as in improve_full.py). Its bins are
divided into P = ceil(n / --bins-per-job) groups (bindim/jobs.py; P = 1 when --bins-per-job >= n); when P > 1 they are
read from --groups-file, written once by scripts/write_groups.py, so that every job uses the same groups (computed in
each job, they could differ with the rounding of the prices on different nodes). Job --index
improves the instance I(G_i) of its group: with --local-search, first the local search of bindim/localsearch.py (at
most --ls-time-limit seconds and --ls-partners partners per bin), then the parallel variant of the improvement with
--workers workers of --threads threads, for the time left until --time-limit. The time of the job is measured from the
start of the search (after the data are read and the bound is computed again), and its solution is saved at each time
of --checkpoints.

Output in --out:
  solution_<DS>_job<III>_<c>s.json   the solution of the job at each checkpoint c
  job_<DS>_<III>.json                the record of the job: candidate settings, the indices of the bins of its group
                                     (in the starting solution), its starting cost and the bound of its items
                                     (sum of d_s pi_s), the local search (moves, passes, history), the record of the
                                     improvement as in improve_full.py with every time measured from the start of the
                                     job, the history of the job (local search, then improvement), peak memory and
                                     environment

Candidates (euler/improve_jobs.pbs): V (one job, no local search), A (jobs of 20,000 bins), B (one job, local
search), C (jobs of 20,000 bins, local search).

Usage: python scripts/improve_jobs.py --data data --dataset DS-2 --lengths results/DS-2/lambda_DS-2.csv \
           --intervals results/DS-2/intervals_DS-2.csv --heuristics-dir results/DS-2/heuristics \
           --out results/DS-2/third/A --bins-per-job 20000 --index 0 [--local-search]
"""
import argparse
import os
import resource
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bindim.block import Inconsistency                                         # noqa: E402
from bindim.data import fits_some_bin, load_instance                           # noqa: E402
from bindim.improve import bound_prices, improve, part_instance                # noqa: E402
from bindim.jobs import num_jobs, read_groups                                  # noqa: E402
from bindim.lengths import LOWER, UPPER, BlockLengths, XView, read_rows        # noqa: E402
from bindim.localsearch import LocalSearch                                     # noqa: E402
from bindim.lower_bound import lower_bound                                     # noqa: E402
from bindim.milp1d import Solution1D, check_1d                                 # noqa: E402
from improve_full import expand, read_start, recorded_bound                    # noqa: E402
from run_small import environment, solution_json, write_json                   # noqa: E402


def slacks(inst, bins, prices):
    V = {t.id: t.V for t in inst.bin_types}
    return [V[tid] - sum(prices[sid] * q for sid, q in groups) for tid, groups in bins]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--lengths", nargs="+", required=True)
    ap.add_argument("--intervals", nargs="*", default=[])
    ap.add_argument("--heuristics-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bins-per-job", type=int, default=20000, help="N: P = ceil(n / N) jobs")
    ap.add_argument("--index", type=int, required=True, help="the job, 0..P-1")
    ap.add_argument("--groups-file", help="the groups (scripts/write_groups.py); required when P > 1")
    ap.add_argument("--local-search", action="store_true")
    ap.add_argument("--ls-time-limit", type=float, default=3600.0)
    ap.add_argument("--ls-partners", type=int, default=50)
    ap.add_argument("--nu", type=int, default=21246)
    ap.add_argument("--nu-factor", type=int, default=2)
    ap.add_argument("--nu-cap", type=float, default=5e7)
    ap.add_argument("--part-time-limit", type=float, default=60.0)
    ap.add_argument("--time-limit", type=float, default=14400.0, help="T: seconds of the job")
    ap.add_argument("--checkpoints", type=float, nargs="*", default=[3600.0, 7200.0, 14400.0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--bound-rtol", type=float, default=1e-6)
    ap.add_argument("--bound-sweeps", type=int, default=50)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    tag = f"{a.dataset}_{a.index:03d}"
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"job_{tag}.json")
    if os.path.exists(out) and not a.force:
        sys.exit(f"{out} exists; use --force to run again")
    started = time.time()
    inst = load_instance(os.path.join(a.data, f"{a.dataset}_skus.csv"), a.dataset, m=a.m)
    if fits_some_bin(inst):
        sys.exit("some SKUs fit in no bin type")
    t0 = time.time()
    lengths = BlockLengths(inst, read_rows(expand(a.lengths + a.intervals)))
    read_seconds = time.time() - t0
    t0 = time.time()
    hname, start, _ = read_start(a.heuristics_dir, a.dataset, inst, lengths)
    start_seconds = time.time() - t0
    t0 = time.time()
    b = lower_bound(inst, lengths, LOWER, rtol=a.bound_rtol, max_sweeps=a.bound_sweeps)
    bound_seconds = time.time() - t0
    zrec = recorded_bound(a.heuristics_dir, a.dataset)
    if abs(b.value - zrec) > 1e-9 * abs(zrec):
        raise Inconsistency(f"bound {b.value!r} differs from the recorded value {zrec!r}")
    prices = bound_prices(inst, lengths, b)
    ident = dict(heuristic=hname, cost=start.cost, bins=len(start.bins))
    if num_jobs(len(start.bins), a.bins_per_job) == 1:
        groups = [list(range(len(start.bins)))]
    elif a.groups_file:                    # the same groups for every job, whatever the rounding of its prices
        groups = read_groups(a.groups_file, a.dataset, ident, a.bins_per_job)
    else:
        sys.exit("several jobs: give the groups with --groups-file (scripts/write_groups.py)")
    P = len(groups)
    if not 0 <= a.index < P:
        sys.exit(f"--index {a.index}: there are {P} jobs")
    G = groups[a.index]
    sub = part_instance(inst, dict(enumerate(start.bins)), G)
    V = {t.id: t.V for t in inst.bin_types}
    s0 = Solution1D(sum(V[start.bins[k][0]] for k in G), [start.bins[k] for k in G])
    Xs = XView(sub, lengths, UPPER)
    check_1d(sub, Xs, s0)                                           # Proposition 3: the group solves I(G_i)
    lb = sum(prices[s.id] * s.d for s in sub.skus)
    print(f"{a.dataset}: starting solution {hname}, {len(start.bins)} bins; job {a.index} of {P}: {len(G)} bins, "
          f"{len(sub.skus)} SKUs, cost {s0.cost}", flush=True)

    files, cps = {}, sorted(a.checkpoints)

    def save(c, sol):
        name = f"solution_{a.dataset}_job{a.index:03d}_{int(round(c))}s.json"
        write_json(os.path.join(a.out, name), solution_json(sol))
        files[c] = name
        print(f"checkpoint {c:.0f} s: cost {sol.cost}, {len(sol.bins)} bins", flush=True)

    clock0 = time.monotonic()
    ls_rec, s1, t_ls = None, s0, 0.0
    if a.local_search:
        ls = LocalSearch(sub, lengths, s0)
        ls_rec = ls.run(time_limit=min(a.ls_time_limit, a.time_limit), partners=a.ls_partners)
        s1 = Solution1D(ls.cost, ls.bins())
        check_1d(sub, Xs, s1)
        t_ls = time.monotonic() - clock0
        ls_rec.update(cost_start=s0.cost, cost_end=s1.cost, bins_end=len(s1.bins), elapsed=round(t_ls, 3))
        print(f"local search: {ls_rec['stopped']}, {ls_rec['passes']} passes, moves {ls_rec['moves']}, cost "
              f"{s0.cost} -> {s1.cost}, {t_ls:.0f} s", flush=True)
    early = [c for c in cps if c <= t_ls]
    for c in early:                     # reached during the local search: the start at 0, else its final solution
        save(c, s0 if c <= 0 else s1)
    late = {c - t_ls: c for c in cps if c > t_ls}
    res = improve(sub, lengths, s1, prices, a.nu, a.part_time_limit, max(a.time_limit - t_ls, 0.0),
                  threads=a.threads, nu_factor=a.nu_factor, nu_cap=int(a.nu_cap), checkpoints=sorted(late),
                  on_checkpoint=lambda c, sol: save(late[c], sol), workers=a.workers)
    z = res.solution.cost
    if z < lb * (1 - 1e-9):
        raise Inconsistency(f"final cost {z} below the bound of the job {lb}")
    off = round(t_ls, 3)
    for p in res.parts:
        p["seconds"] = round(p["seconds"] + off, 3)
        if "started" in p:
            p["started"] = round(p["started"] + off, 3)
    checkpoints = [dict(at=c, seconds=c if c <= 0 else off, cost=(s0 if c <= 0 else s1).cost,
                        bins=len((s0 if c <= 0 else s1).bins), open=None, open_slack=None, round=0,
                        save_seconds=None, file=files[c]) for c in early]
    for c in res.checkpoints:
        c = dict(c)
        c["at"] = late[c["at"]]
        c["seconds"] = round(c["seconds"] + off, 3)
        c["file"] = files[c["at"]]
        checkpoints.append(c)
    history = (list(ls_rec["history"]) if ls_rec else [(0.0, s0.cost)])
    history += [(round(t + off, 3), c) for t, c in res.history if c != history[-1][1] or t > 0]
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_children_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    rec = dict(dataset=a.dataset,
               candidate=dict(bins_per_job=a.bins_per_job, jobs=P, index=a.index, local_search=a.local_search,
                              groups_file=a.groups_file),
               start=dict(heuristic=hname, cost=start.cost, bins=len(start.bins)),
               bound=dict(value=b.value, recorded=zrec, seconds=round(bound_seconds, 1)),
               group=dict(indices=G, bins=len(G), skus=len(sub.skus), items=sum(s.d for s in sub.skus),
                          cost=s0.cost, lb=lb),
               local_search=ls_rec,
               result=dict(cost=z, bins=len(res.solution.bins), stopped=res.stopped, rounds=res.rounds,
                           nu_final=res.nu_final, seconds=round(off + res.seconds, 3), seeds_skipped=res.skipped,
                           parts=len(res.parts), parts_improved=sum(p["improved"] for p in res.parts),
                           final_open=res.final_open, final_open_slack=res.final_open_slack),
               history=history, round_ends=[(round(t + off, 3), r) for t, r in res.round_ends],
               checkpoints=checkpoints, parts=res.parts,
               settings=dict(nu=a.nu, nu_factor=a.nu_factor, nu_cap=a.nu_cap, part_time_limit=a.part_time_limit,
                             time_limit=a.time_limit, checkpoints=cps, threads=a.threads, workers=a.workers,
                             ls_time_limit=a.ls_time_limit, ls_partners=a.ls_partners, bound_rtol=a.bound_rtol,
                             bound_sweeps=a.bound_sweeps, lengths=a.lengths, intervals=a.intervals,
                             heuristics_dir=a.heuristics_dir),
               timing=dict(read_lengths=round(read_seconds, 1), read_start=round(start_seconds, 1),
                           total=round(time.time() - started, 1)),
               peak_memory_gb=round(peak_kb / 2 ** 20, 3), peak_memory_workers_gb=round(peak_children_kb / 2 ** 20, 3),
               environment=environment())
    write_json(out, rec)
    print(f"{a.dataset} job {a.index} of {P}: cost {s0.cost} -> {s1.cost} (local search) -> {z} ({res.stopped}, "
          f"{res.rounds} rounds, {len(res.parts)} parts, {rec['result']['parts_improved']} improved), "
          f"{rec['timing']['total']:.0f} s, peak memory {rec['peak_memory_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
