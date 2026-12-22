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
otherwise the bins of the part are marked as examined. The search stops when every bin is examined or the total
time limit T is reached; every part gets the time limit tau, or the time left if shorter.
"""
import bisect
import dataclasses
import time
from dataclasses import dataclass, field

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


def part_instance(inst, bins, keys):
    """I(B) for the bins `keys` of `bins` ({key: (bin type id, [(sku id, q), ...])}): the SKUs with items in B, in
    the order of inst.skus, each with d^B_s items."""
    dB = {}
    for k in keys:
        for sid, q in bins[k][1]:
            dB[sid] = dB.get(sid, 0) + q
    skus = tuple(dataclasses.replace(s, d=dB[s.id]) for s in inst.skus if s.id in dB)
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


def part_size(inst, lengths, bins, keys):
    """Nonzero coefficients of model (10)-(16) of I(B) with |J_t| of (9) for z^UB = c(B)."""
    sub = part_instance(inst, bins, keys)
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


class _Search:
    """State of Algorithm 3: the bins by key, their slacks, the SKUs' bins, and the bins in slack order."""

    def __init__(self, inst, start, prices):
        self.inst, self.prices = inst, prices
        self.V = {t.id: t.V for t in inst.bin_types}
        self.bins, self.slack, self.sku_bins = {}, {}, {}
        self.order, self.open_order = [], []        # sorted (-slack, key): all bins; bins not examined
        self.next_key = 0
        for tid, groups in start.bins:
            self.add(tid, groups)

    def add(self, tid, groups):
        k = self.next_key
        self.next_key += 1
        self.bins[k] = (tid, list(groups))
        self.slack[k] = self.V[tid] - sum(self.prices[sid] * q for sid, q in groups)
        for sid, _ in groups:
            self.sku_bins.setdefault(sid, set()).add(k)
        e = (-self.slack[k], k)
        bisect.insort(self.order, e)
        bisect.insort(self.open_order, e)
        return k

    def _drop(self, lst, k):
        e = (-self.slack[k], k)
        i = bisect.bisect_left(lst, e)
        if i < len(lst) and lst[i] == e:
            del lst[i]
            return True
        return False

    def examine(self, k):
        self._drop(self.open_order, k)

    def reset(self):
        """Mark every bin as not examined."""
        self.open_order = list(self.order)

    def remove(self, k):
        self._drop(self.order, k)
        self._drop(self.open_order, k)
        for sid, _ in self.bins[k][1]:
            self.sku_bins[sid].discard(k)
            if not self.sku_bins[sid]:
                del self.sku_bins[sid]
        del self.bins[k], self.slack[k]

    def cost(self):
        return sum(self.V[tid] for tid, _ in self.bins.values())

    def solution(self):
        return Solution1D(self.cost(), [self.bins[k] for k in sorted(self.bins)])

    def grow(self, seed, fits):
        """The part of `seed` by the growth rule; fits(keys) says whether the model of I(keys) is within nu."""
        part, inside = [seed], {seed}
        near = set()
        for sid, _ in self.bins[seed][1]:
            near |= self.sku_bins[sid]
        near -= inside
        while True:
            if near:
                j = min(near, key=lambda k: (-self.slack[k], k))
            else:
                j = next((k for _, k in self.order if k not in inside), None)
            if j is None or not fits(part + [j]):
                return part
            part.append(j)
            inside.add(j)
            near.discard(j)
            for sid, _ in self.bins[j][1]:
                near |= self.sku_bins[sid] - inside


def improve(inst, lengths, start, prices, nu, tau, T, threads=1, clock=time.monotonic, nu_factor=2, nu_cap=None):
    """Algorithm 3 from the solution `start` (Solution1D, valid with the upper block lengths) with the prices of
    bound_prices, the initial size limit nu (nonzero coefficients), the time limit tau per part and the total time
    limit T (seconds). When every bin is examined, time remains and the model of the original instance with
    z^UB = c(S) has more than the current limit of nonzeros, the limit is multiplied by nu_factor and every bin is
    marked as not examined (a new round); otherwise the search stops. nu_factor = 1 keeps the limit fixed and stops
    at the end of the first round. The limit is never raised above nu_cap (None: no cap), so that no model larger
    than nu_cap is built. Stops: "examined" (every bin examined, with a fixed limit or with the whole instance within
    the limit), "time" (T used) or "cap" (every bin examined, the whole instance above the limit and the limit at
    nu_cap). Returns an ImproveResult; the final solution is checked against Definition 4.4."""
    if nu_factor < 1 or int(nu_factor) != nu_factor:
        raise ValueError("nu_factor must be a positive integer")
    t0 = clock()
    Xfull = XView(inst, lengths, UPPER)
    check_1d(inst, Xfull, start)
    S = _Search(inst, start, prices)
    if S.cost() != start.cost:
        raise AssertionError("the cost of the starting solution differs from its bins")
    res = ImproveResult(solution=None, start_cost=start.cost, history=[(0.0, start.cost)], nu_final=nu)
    lim = [nu]                                                      # size limit of the current round

    def fits(keys):
        return part_size(inst, lengths, S.bins, keys) <= lim[0]

    while True:
        if not S.open_order:                                        # end of a round
            if nu_factor == 1:
                res.stopped = "examined"
                break
            if T - (clock() - t0) <= 0:
                res.stopped = "time"
                break
            if part_size(inst, lengths, S.bins, list(S.bins)) <= lim[0]:
                res.stopped = "examined"
                break
            if nu_cap is not None and lim[0] >= nu_cap:
                res.stopped = "cap"
                break
            lim[0] *= int(nu_factor)
            if nu_cap is not None:
                lim[0] = min(lim[0], int(nu_cap))
            S.reset()
            res.rounds += 1
            res.nu_final = lim[0]
            continue
        left = T - (clock() - t0)
        if left <= 0:
            res.stopped = "time"
            break
        seed = S.open_order[0][1]
        if not fits([seed]):
            S.examine(seed)
            res.skipped += 1
            continue
        part = S.grow(seed, fits)
        sub = part_instance(inst, S.bins, part)
        Xs = upper_X(sub, lengths)
        cB = part_cost(inst, S.bins, part)
        J = num_candidate_bins(sub, cB)
        startB = Solution1D(cB, [S.bins[k] for k in part])
        check_1d(sub, Xs, startB)                                   # Proposition 3: the part solves I(B)
        left = T - (clock() - t0)
        r = run_milp(sub, Xs, J, start=startB, threads=threads, time_limit=max(min(tau, left), 0.0))
        info = dict(seconds=round(clock() - t0, 3), round=res.rounds, nu=lim[0], bins=len(part), skus=len(sub.skus),
                    items=sum(s.d for s in sub.skus), nonzeros=r.size.nonzeros, outcome=r.outcome,
                    solve_seconds=round(r.solve_seconds or 0.0, 3), start_cost=cB, found=None, improved=False,
                    message=r.message if r.outcome in ("failure", "too_large") else None)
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
                res.history.append((round(clock() - t0, 3), S.cost()))
        if not info["improved"]:
            for k in part:
                S.examine(k)
        res.parts.append(info)
    sol = S.solution()
    check_1d(inst, Xfull, sol)
    if sol.cost > start.cost or sol.cost != res.history[-1][1]:
        raise AssertionError("inconsistent cost after the improvement")
    res.solution, res.seconds = sol, round(clock() - t0, 3)
    return res
