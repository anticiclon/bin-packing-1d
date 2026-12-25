"""Improvement with the exact model (Section 5 of the working document on the heuristics).

A part B of a solution is a set of its bins; its instance I(B) has the SKUs with items in B, each with d^B_s items
(those in B) and its quantity limit n_s, and the bin types and SKU limit of the original instance (Proposition 3: the
bins of B form a solution of I(B), and any solution of I(B) can replace them). I(B) is solved with model (10)-(16)
written with the upper block lengths, from the bins of B, with |J_t| of equation (9) for z^UB = c(B), and the types
of the bins found are reduced to the cheapest ones that hold their groups.

Parts are chosen with the slack sigma_j = V_{t_j} - sum_{(s,q) in G_j} pi_s q of every bin j, for the prices pi of
the lower bound scaled so that sum_s d_s pi_s = z^LB (they are admissible, so sigma_j >= 0 up to rounding, and the
slacks add up to the cost minus z^LB). A part starts from a seed and grows one bin at a time: while some bin outside
it holds a group of one of its SKUs, the one of largest slack among them is added; otherwise the bin of largest slack
outside it. Ties go to the bin that comes first in the solution (the bins of the starting solution in their order,
those of each replacement after all others). The part stops before the first bin that would give its model more
than nu nonzero coefficients.

Algorithm 3: the seed is the bin not examined with the largest slack; a seed whose own model exceeds nu is marked as
examined; if the solution found for the part is cheaper, it replaces the part and its bins are not examined;
otherwise the bins of the part are marked as examined. When every bin is examined (the end of a round), the limit nu
is doubled and every bin is marked as not examined, unless the model of the whole instance is within the limit, the
limit has reached its cap or the time is used. Every part gets the time limit tau, or the time left if shorter.

Parallel variant (Section 8 of the design of the pilot; improve with workers=k): up to k parts are solved at the
same time, each by a worker process with its own Gurobi environment. The bins of a part in progress are held: a seed
is the bin not examined and not held with the largest slack, and a part grows only through bins not held. A part is
treated when its worker returns, as in the sequential search; its replacement takes effect then (Proposition 3: its
bins are still in the solution and its instance is unchanged, since no other part holds or replaces them). A round
ends when every bin is examined and no part is in progress. With one worker the parts are those of the sequential
search.
"""
import bisect
import dataclasses
import multiprocessing
import queue
import time
import traceback
from dataclasses import dataclass, field
from fractions import Fraction

from .data import Instance
from .lengths import LOWER, UPPER, XView
from .lower_bound import PRICE_SAFETY, PriceData
from .milp1d import Solution1D, check_1d, model_size, num_candidate_bins, run_milp


def bound_prices(inst, lengths, bound):
    """Prices pi_s of the SKUs (by id) for the weights of `bound` (lower block lengths), scaled so that
    sum_s d_s pi_s = bound.value. They are at most pi(alpha) / gamma(pi(alpha)), hence admissible."""
    pd = PriceData(inst, lengths, LOWER)
    P = pd.prices(list(bound.alpha)) * (1.0 - PRICE_SAFETY)
    z = float(pd.D @ P)
    if not z > 0:
        raise AssertionError("the prices must have a positive total")
    scale = bound.value / z
    if not scale * bound.gamma <= 1.0 + 1e-12:
        raise AssertionError("scaled prices above pi / gamma")
    return {s.id: float(P[pd.key_of_sku[k]]) * scale for k, s in enumerate(inst.skus)}


def sku_positions(inst):
    """{sku id: position in inst.skus}."""
    return {s.id: i for i, s in enumerate(inst.skus)}


def part_instance(inst, bins, keys, pos=None):
    """I(B) for the bins `keys` of `bins` ({key: (bin type id, [(sku id, q), ...])}): the SKUs with items in B, in
    the order of inst.skus, each with d^B_s items. pos (sku_positions(inst)) avoids a pass over all the SKUs."""
    dB = {}
    for k in keys:
        for sid, q in bins[k][1]:
            dB[sid] = dB.get(sid, 0) + q
    if pos is None:
        pos = sku_positions(inst)
    skus = tuple(dataclasses.replace(inst.skus[pos[sid]], d=dB[sid]) for sid in sorted(dB, key=pos.__getitem__))
    return Instance(skus=skus, bin_types=inst.bin_types, m=inst.m)


def upper_X(inst, lengths):
    """{(sku id, q, bin type id): X^+_{s,q,t}} for 1 <= q <= bar n_s and X^+ <= L_t (the finite values; X^+ is
    nondecreasing in q), as model (10)-(16) and check_1d take it."""
    X = {}
    for s in inst.skus:
        o = int(lengths.off[lengths.tindex[s.item_type]])
        for t in inst.bin_types:
            for q, v in enumerate(lengths.hi[lengths.sec_of[t.id], o:o + s.nbar].tolist(), 1):
                if v > t.L:
                    break
                X[(s.id, q, t.id)] = v
    return X


def part_cost(inst, bins, keys):
    V = {t.id: t.V for t in inst.bin_types}
    return sum(V[bins[k][0]] for k in keys)


def part_size(inst, lengths, bins, keys, pos=None):
    """Nonzero coefficients of model (10)-(16) of I(B) with |J_t| of (9) for z^UB = c(B)."""
    sub = part_instance(inst, bins, keys, pos)
    return model_size(sub, upper_X(sub, lengths), num_candidate_bins(sub, part_cost(inst, bins, keys))).nonzeros


def reduce_types(inst, X, groups_list):
    """The cheapest type (ties by index) that holds each list of groups; X: {(sku id, q, type id): X^+}."""
    out = []
    order = sorted(range(len(inst.bin_types)), key=lambda k: (inst.bin_types[k].V, k))
    for groups in groups_list:
        for k in order:
            t = inst.bin_types[k]
            if all((sid, q, t.id) in X for sid, q in groups) and sum(X[(sid, q, t.id)] for sid, q in groups) <= t.L:
                out.append((t.id, list(groups)))
                break
        else:
            raise AssertionError("a bin of the solution fits in no type")
    return out


@dataclass
class ImproveResult:
    solution: Solution1D
    start_cost: int
    history: list = field(default_factory=list)      # [(seconds, cost)] at the start and after every replacement
    parts: list = field(default_factory=list)        # one dict per part solved
    skipped: int = 0                                 # seeds whose own model exceeds the limit of their round
    stopped: str = ""                                # "examined", "time" or "cap" (see improve)
    seconds: float = 0.0
    rounds: int = 1                                  # rounds started (the limit is multiplied at each new one)
    nu_final: int = 0                                # size limit of the last round
    round_ends: list = field(default_factory=list)   # [(seconds, round)] when every bin of a round is examined
    checkpoints: list = field(default_factory=list)  # one dict per checkpoint (see improve)
    final_open: int = 0                              # bins not examined in the current round at the end
    final_open_slack: float = 0.0                    # and their total slack


class _Search:
    """State of Algorithm 3: the bins by key, their slacks, the SKUs' bins, and the bins in slack order. The total
    slack of all the bins and of the bins not examined are kept exactly (as Fractions of the float slacks), updated at
    every change."""

    def __init__(self, inst, start, prices):
        self.inst, self.prices = inst, prices
        self.V = {t.id: t.V for t in inst.bin_types}
        self.bins, self.slack, self.sku_bins = {}, {}, {}
        self.order, self.open_order = [], []        # sorted (-slack, key): all bins; bins not examined
        self.next_key = 0
        self.total_slack, self.open_slack = Fraction(0), Fraction(0)
        self._cost = 0
        for tid, groups in start.bins:                              # sorted once at the end: O(n log n)
            self.add(tid, groups, insort=False)
        self.order.sort()
        self.open_order = list(self.order)

    def add(self, tid, groups, insort=True):
        k = self.next_key
        self.next_key += 1
        self.bins[k] = (tid, list(groups))
        self.slack[k] = self.V[tid] - sum(self.prices[sid] * q for sid, q in groups)
        for sid, _ in groups:
            self.sku_bins.setdefault(sid, set()).add(k)
        e = (-self.slack[k], k)
        if insort:
            bisect.insort(self.order, e)
            bisect.insort(self.open_order, e)
        else:
            self.order.append(e)
        self._cost += self.V[tid]
        self.total_slack += Fraction(self.slack[k])
        self.open_slack += Fraction(self.slack[k])
        return k

    def _drop(self, lst, k):
        e = (-self.slack[k], k)
        i = bisect.bisect_left(lst, e)
        if i < len(lst) and lst[i] == e:
            del lst[i]
            return True
        return False

    def examine(self, k):
        if self._drop(self.open_order, k):
            self.open_slack -= Fraction(self.slack[k])

    def reset(self):
        """Mark every bin as not examined."""
        self.open_order = list(self.order)
        self.open_slack = self.total_slack

    def remove(self, k):
        self._drop(self.order, k)
        if self._drop(self.open_order, k):
            self.open_slack -= Fraction(self.slack[k])
        self.total_slack -= Fraction(self.slack[k])
        self._cost -= self.V[self.bins[k][0]]
        for sid, _ in self.bins[k][1]:
            self.sku_bins[sid].discard(k)
            if not self.sku_bins[sid]:
                del self.sku_bins[sid]
        del self.bins[k], self.slack[k]

    def cost(self):
        """The cost of the current solution, kept at every change."""
        return self._cost

    def full_cost(self):
        """The cost of the current solution computed from its bins."""
        return sum(self.V[tid] for tid, _ in self.bins.values())

    def solution(self):
        return Solution1D(self.cost(), [self.bins[k] for k in sorted(self.bins)])

    def grow(self, seed, fits, blocked=frozenset()):
        """The part of `seed` by the growth rule; fits(keys) says whether the model of I(keys) is within nu. The bins
        of `blocked` (held by other parts) are never added."""
        part, inside = [seed], {seed}
        near = set()
        for sid, _ in self.bins[seed][1]:
            near |= self.sku_bins[sid]
        near -= inside
        near -= blocked
        while True:
            if near:
                j = min(near, key=lambda k: (-self.slack[k], k))
            else:
                j = next((k for _, k in self.order if k not in inside and k not in blocked), None)
            if j is None or not fits(part + [j]):
                return part
            part.append(j)
            inside.add(j)
            near.discard(j)
            for sid, _ in self.bins[j][1]:
                near |= self.sku_bins[sid] - inside - blocked


def _open_gurobi():
    """Opens the default Gurobi environment of the process, which is kept until the process ends."""
    import gurobipy as gp
    gp.Model().dispose()


def _worker_main(w, tasks, results, threads, startup):
    """A worker: opens its environment, reports ("ready", w, None) or ("error", w, message), then solves the parts
    it receives, (task id, (instance, X, J, start, time limit)), and returns ("result", w, (task id, MILPResult)); it
    ends on None or after an error."""
    try:
        startup()
    except BaseException as e:                                          # noqa: BLE001 (reported to the coordinator)
        results.put(("error", w, f"{type(e).__name__}: {e}"))
        return
    results.put(("ready", w, None))
    while True:
        item = tasks.get()
        if item is None:
            return
        tid, (sub, Xs, J, startB, limit) = item
        try:
            r = run_milp(sub, Xs, J, start=startB, threads=threads, time_limit=limit)
        except BaseException:                                           # noqa: BLE001
            results.put(("error", w, traceback.format_exc()))
            return
        results.put(("result", w, (tid, r)))


class _Workers:
    """k worker processes (spawned, so that they share no Gurobi state with the coordinator), each with its own
    Gurobi environment and `threads` threads. Raises RuntimeError if some worker cannot open its environment within
    `timeout` seconds."""

    def __init__(self, k, threads, startup=_open_gurobi, timeout=600.0):
        ctx = multiprocessing.get_context("spawn")
        self.results = ctx.Queue()
        self.tasks = [ctx.Queue() for _ in range(k)]
        self.procs = [ctx.Process(target=_worker_main, args=(w, self.tasks[w], self.results, threads, startup),
                                  daemon=True) for w in range(k)]
        for pr in self.procs:
            pr.start()
        ready, errors = set(), []
        deadline = time.monotonic() + timeout
        while len(ready) + len(errors) < k:
            try:
                kind, w, payload = self.results.get(timeout=max(deadline - time.monotonic(), 0.01))
            except queue.Empty:
                errors.append(f"{k - len(ready)} workers not ready after {timeout:.0f} s")
                break
            if kind == "ready":
                ready.add(w)
            else:
                errors.append(f"worker {w}: {payload}")
        if errors:
            self.close()
            raise RuntimeError(f"could not start {k} workers with their Gurobi environments: " + "; ".join(errors))

    def submit(self, w, tid, args):
        self.tasks[w].put((tid, args))

    def get(self, busy):
        """The next result (w, task id, MILPResult). Raises RuntimeError if a worker reports an error or a worker
        in `busy` dies."""
        while True:
            try:
                kind, w, payload = self.results.get(timeout=30.0)
            except queue.Empty:
                dead = [w for w in busy if not self.procs[w].is_alive()]
                if dead:
                    raise RuntimeError(f"workers {dead} ended while solving a part") from None
                continue
            if kind != "result":
                raise RuntimeError(f"worker {w} failed: {payload}")
            return (w, *payload)

    def close(self):
        for q in self.tasks:
            try:
                q.put(None)
            except (OSError, ValueError):
                pass
        for pr in self.procs:
            pr.join(timeout=30.0)
            if pr.is_alive():
                pr.terminate()
                pr.join()


def _prepare(inst, lengths, S, part, pos):
    """I(B) of a part, its X^+, cost, |J_t| and starting solution (the bins of the part, checked: Proposition 3)."""
    sub = part_instance(inst, S.bins, part, pos)
    Xs = upper_X(sub, lengths)
    cB = part_cost(inst, S.bins, part)
    J = num_candidate_bins(sub, cB)
    startB = Solution1D(cB, [S.bins[k] for k in part])
    check_1d(sub, Xs, startB)
    return sub, Xs, cB, J, startB


def _treat(S, sub, Xs, part, cB, r, info, res, tend):
    """Treats the result r of a part as Algorithm 3 does: the reduced solution, if cheaper, replaces the part (its
    bins are not examined); otherwise the bins of the part are marked as examined."""
    if r.solution is not None:
        new = reduce_types(sub, Xs, [g for _, g in r.solution.bins])
        cnew = sum(S.V[tid] for tid, _ in new)
        check_1d(sub, Xs, Solution1D(cnew, new))
        if cnew > r.solution.cost:
            raise AssertionError("the reduction of the types increased the cost")
        info["found"] = cnew
        if cnew < cB:
            for k in part:
                S.remove(k)
            for tid, groups in new:
                S.add(tid, groups)
            info["improved"] = True
            res.history.append((round(tend, 3), S.cost()))
    if not info["improved"]:
        for k in part:
            S.examine(k)
    info["open"], info["open_slack"] = len(S.open_order), float(S.open_slack)
    res.parts.append(info)


def improve(inst, lengths, start, prices, nu, tau, T, threads=1, clock=time.monotonic, nu_factor=2, nu_cap=None,
            checkpoints=(), on_checkpoint=None, workers=None, startup=_open_gurobi):
    """Algorithm 3 from the solution `start` (Solution1D, valid with the upper block lengths) with the prices of
    bound_prices, the initial size limit nu (nonzero coefficients), the time limit tau per part and the total time
    limit T (seconds). When every bin is examined, time remains and the model of the original instance with
    z^UB = c(S) has more than the current limit of nonzeros, the limit is multiplied by nu_factor and every bin is
    marked as not examined (a new round); otherwise the search stops. nu_factor = 1 keeps the limit fixed and stops
    at the end of the first round. The limit is never raised above nu_cap (None: no cap), so that no model larger
    than nu_cap is built. Stops: "examined" (every bin examined, with a fixed limit or with the whole instance within
    the limit), "time" (T used) or "cap" (every bin examined, the whole instance above the limit and the limit at
    nu_cap). Returns an ImproveResult; the final solution is checked against Definition 4.4.

    checkpoints: increasing times (seconds from the start); for each one, the solution as it was at that time (before
    the replacement of a part that ended after it) is checked and passed to on_checkpoint(time, solution), if given,
    and recorded in res.checkpoints with its cost; a checkpoint not reached when the search stops gets the final
    solution, which no longer changes. Every part record holds, besides its size and outcome, the time spent building
    the part and its instance (build_seconds) and the number and total slack of the bins not examined in the current
    round after it (open, open_slack).

    workers=k (an integer >= 1) runs the parallel variant with k worker processes of `threads` threads each; every
    part record then also holds its worker, the time at which it was sent to it (started) and the keys of its bins
    (keys: the bins of the starting solution are 0, 1, ..., those of each replacement are numbered after all others).
    startup is the function that each worker runs first (it opens the Gurobi environment)."""
    if workers is not None and (int(workers) != workers or workers < 1):
        raise ValueError("workers must be a positive integer")
    if nu_factor < 1 or int(nu_factor) != nu_factor:
        raise ValueError("nu_factor must be a positive integer")
    cps = [float(c) for c in checkpoints]
    if any(c < 0 for c in cps) or cps != sorted(set(cps)):
        raise ValueError("checkpoints must be distinct, nonnegative and increasing")
    t0 = clock()
    Xfull = XView(inst, lengths, UPPER)
    check_1d(inst, Xfull, start)
    S = _Search(inst, start, prices)
    pos = sku_positions(inst)
    if S.cost() != start.cost or S.full_cost() != start.cost:
        raise AssertionError("the cost of the starting solution differs from its bins")
    res = ImproveResult(solution=None, start_cost=start.cost, history=[(0.0, start.cost)], nu_final=nu)
    lim = [nu]                                                      # size limit of the current round
    pending = list(cps)

    def fits(keys):
        return part_size(inst, lengths, S.bins, keys, pos) <= lim[0]

    def save_due(now, final=False, before=False):
        """Checkpoints at or before `now` (strictly before if `before`; all of them if final) get the current
        solution."""
        while pending and (final or pending[0] < now or (pending[0] == now and not before)):
            c = pending.pop(0)
            t1 = clock()
            snap = S.solution()
            check_1d(inst, Xfull, snap)
            if on_checkpoint is not None:
                on_checkpoint(c, snap)
            res.checkpoints.append(dict(at=c, seconds=round(now, 3), cost=snap.cost, bins=len(snap.bins),
                                        open=len(S.open_order), open_slack=float(S.open_slack), round=res.rounds,
                                        save_seconds=round(clock() - t1, 3)))

    def round_end():
        """Every bin is examined: records the end of the round and either stops the search (returns True, with
        res.stopped set) or starts a new round with a larger limit."""
        if not res.round_ends or res.round_ends[-1][1] != res.rounds:
            res.round_ends.append((round(clock() - t0, 3), res.rounds))
        if nu_factor == 1:
            res.stopped = "examined"
            return True
        if T - (clock() - t0) <= 0:
            res.stopped = "time"
            return True
        if part_size(inst, lengths, S.bins, list(S.bins), pos) <= lim[0]:
            res.stopped = "examined"
            return True
        if nu_cap is not None and lim[0] >= nu_cap:
            res.stopped = "cap"
            return True
        lim[0] *= int(nu_factor)
        if nu_cap is not None:
            lim[0] = min(lim[0], int(nu_cap))
        S.reset()
        res.rounds += 1
        res.nu_final = lim[0]
        return False

    def parallel():
        """The parallel variant: dispatch parts to the free workers, then treat the next result."""
        pool = _Workers(int(workers), threads, startup)
        held, busy, free, tid = set(), {}, list(range(int(workers))), 0
        try:
            while True:
                save_due(clock() - t0)
                while free and T - (clock() - t0) > 0:
                    seed = next((k for _, k in S.open_order if k not in held), None)
                    if seed is None:
                        break
                    tb = clock()
                    if not fits([seed]):
                        S.examine(seed)
                        res.skipped += 1
                        continue
                    part = S.grow(seed, fits, held)
                    if not held.isdisjoint(part):
                        raise AssertionError("a part holds a bin of another part in progress")
                    sub, Xs, cB, J, startB = _prepare(inst, lengths, S, part, pos)
                    build = clock() - tb
                    started = clock() - t0
                    w = free.pop(0)
                    held.update(part)
                    busy[w] = dict(tid=tid, part=part, sub=sub, Xs=Xs, cB=cB, build=build, started=started,
                                   round=res.rounds, nu=lim[0])
                    pool.submit(w, tid, (sub, Xs, J, startB, max(min(tau, T - started), 0.0)))
                    tid += 1
                if not busy:
                    if not S.open_order:
                        if round_end():
                            return
                        continue
                    res.stopped = "time"                            # bins not examined, no time to send them
                    return
                w, rtid, r = pool.get(list(busy))
                job = busy.pop(w)
                if rtid != job["tid"]:
                    raise AssertionError(f"worker {w} returned part {rtid} instead of {job['tid']}")
                free.append(w)
                tend = clock() - t0
                save_due(tend, before=True)                         # the state before its replacement
                held.difference_update(job["part"])
                part = job["part"]
                info = dict(seconds=round(tend, 3), round=job["round"], nu=job["nu"], bins=len(part),
                            skus=len(job["sub"].skus), items=sum(x.d for x in job["sub"].skus),
                            nonzeros=r.size.nonzeros, outcome=r.outcome, solve_seconds=round(r.solve_seconds or 0.0, 3),
                            start_cost=job["cB"], found=None, improved=False,
                            message=r.message if r.outcome in ("failure", "too_large", "unproven") else None,
                            build_seconds=round(job["build"], 3), worker=w, started=round(job["started"], 3),
                            keys=list(part))
                _treat(S, job["sub"], job["Xs"], part, job["cB"], r, info, res, tend)
        finally:
            pool.close()

    if workers is not None:
        parallel()
    while workers is None:
        save_due(clock() - t0)
        if not S.open_order:                                        # end of a round
            if round_end():
                break
            continue
        left = T - (clock() - t0)
        if left <= 0:
            res.stopped = "time"
            break
        seed = S.open_order[0][1]
        tb = clock()
        if not fits([seed]):
            S.examine(seed)
            res.skipped += 1
            continue
        part = S.grow(seed, fits)
        sub, Xs, cB, J, startB = _prepare(inst, lengths, S, part, pos)
        build = clock() - tb
        left = T - (clock() - t0)
        r = run_milp(sub, Xs, J, start=startB, threads=threads, time_limit=max(min(tau, left), 0.0))
        tend = clock() - t0                                         # the time of this part's replacement, if any
        save_due(tend, before=True)                                 # the state before it
        info = dict(seconds=round(tend, 3), round=res.rounds, nu=lim[0], bins=len(part), skus=len(sub.skus),
                    items=sum(s.d for s in sub.skus), nonzeros=r.size.nonzeros, outcome=r.outcome,
                    solve_seconds=round(r.solve_seconds or 0.0, 3), start_cost=cB, found=None, improved=False,
                    message=r.message if r.outcome in ("failure", "too_large", "unproven") else None,
                    build_seconds=round(build, 3))
        _treat(S, sub, Xs, part, cB, r, info, res, tend)
    save_due(clock() - t0, final=True)
    res.final_open, res.final_open_slack = len(S.open_order), float(S.open_slack)
    sol = S.solution()
    check_1d(inst, Xfull, sol)
    if sol.cost > start.cost or sol.cost != res.history[-1][1]:
        raise AssertionError("inconsistent cost after the improvement")
    res.solution, res.seconds = sol, round(clock() - t0, 3)
    return res
