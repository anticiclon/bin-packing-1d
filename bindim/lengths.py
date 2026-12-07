"""Lower and upper block lengths (Section 2 of the working document on the heuristics).

For every item type, cross-section (W, H) of the bin types (depth W, D in the paper) and q = 1..qmax, where qmax
is the largest bar n_s among the SKUs of that item type, bounds
lambda^-_s(q, W, H) <= lambda_s(q, W, H) <= lambda^+_s(q, W, H) are stored; both are equal to lambda_s(q, W, H) when
it is known. Replacing lambda_s by these bounds in (3) of the draft gives the lower and upper block lengths
X^-_{s,q,t} and X^+_{s,q,t}: the bound if it does not exceed L_t, INF otherwise. Both bounds are made nondecreasing
in q (X^+ by the smallest value over q' >= q, X^- by the largest value over q' <= q), and the data are checked for
consistency: lower <= upper everywhere, positive values, and exact values for q = 1.
"""
import csv
import math

import numpy as np

from .block import Inconsistency

INF = math.inf
BIG = np.int64(2 ** 62)          # internal code of INF in the arrays
LOWER, UPPER = "lower", "upper"


def _code(v):
    return BIG if v == INF else np.int64(v)


class BlockLengths:
    """Bounds lambda^-_s and lambda^+_s for the item types of an instance.

    Arrays: `lo` and `hi` have one row per cross-section (in `secs`) and one column per pair (item type, q);
    the column of q for the item type with index i is off[i] + q - 1. INF is coded as BIG."""

    def __init__(self, inst, rows):
        """`rows` is an iterable of (item_type, (W, H), q, lower, upper) with integers or INF; item_type is
        (l, w, h, rot) as in data.SKU.item_type. Rows of other item types, of q > qmax or of cross-sections of no
        bin type are ignored. Every required entry must be present; repeated entries must be identical."""
        qmax = {}
        for s in inst.skus:
            qmax[s.item_type] = max(qmax.get(s.item_type, 0), s.nbar)
        self.types = sorted(qmax)
        self.tindex = {it: i for i, it in enumerate(self.types)}
        self.qmax = np.array([qmax[it] for it in self.types], dtype=np.int64)
        self.off = np.zeros(len(self.types), dtype=np.int64)
        if len(self.types) > 1:
            self.off[1:] = np.cumsum(self.qmax)[:-1]
        self.N = int(self.qmax.sum())
        self.secs = sorted({(t.W, t.H) for t in inst.bin_types})
        self.sindex = {sec: k for k, sec in enumerate(self.secs)}
        self.sec_of = {t.id: self.sindex[(t.W, t.H)] for t in inst.bin_types}
        self.L = {t.id: t.L for t in inst.bin_types}
        lo = np.full((len(self.secs), self.N), -1, dtype=np.int64)
        hi = np.full((len(self.secs), self.N), -1, dtype=np.int64)
        for it, sec, q, a, b in rows:
            i, k = self.tindex.get(it), self.sindex.get(sec)
            if i is None or k is None or not 1 <= q <= self.qmax[i]:
                continue
            a, b = _code(a), _code(b)
            p = self.off[i] + q - 1
            if lo[k, p] != -1 and (lo[k, p] != a or hi[k, p] != b):
                raise ValueError(f"conflicting entries for item type {it}, cross-section {sec}, q = {q}")
            lo[k, p], hi[k, p] = a, b
        miss = np.argwhere(lo == -1)
        if len(miss):
            k, p = miss[0]
            i = int(np.searchsorted(self.off, p, side="right")) - 1
            raise ValueError(f"{len(miss)} block lengths missing, e.g. item type {self.types[i]}, "
                             f"cross-section {self.secs[k]}, q = {p - self.off[i] + 1}")
        if (lo <= 0).any() or (hi <= 0).any():
            raise ValueError("block lengths must be positive")
        # nondecreasing in q: lower by prefix maxima, upper by suffix minima within each item type
        for q in range(2, int(self.qmax.max(initial=0)) + 1):
            P = self.off[self.qmax >= q] + q - 1
            lo[:, P] = np.maximum(lo[:, P], lo[:, P - 1])
        for q in range(int(self.qmax.max(initial=0)) - 1, 0, -1):
            P = self.off[self.qmax > q] + q - 1
            hi[:, P] = np.minimum(hi[:, P], hi[:, P + 1])
        if (lo > hi).any():
            k, p = np.argwhere(lo > hi)[0]
            i = int(np.searchsorted(self.off, p, side="right")) - 1
            raise Inconsistency(f"lower bound above upper bound: item type {self.types[i]}, cross-section "
                                f"{self.secs[k]}, q = {p - self.off[i] + 1}")
        if (lo[:, self.off] != hi[:, self.off]).any():
            raise ValueError("the block length of a single item must be known exactly")
        self.lo, self.hi = lo, hi

    def lam(self, it, sec, q, which):
        """lambda^-_s(q, W, H) or lambda^+_s(q, W, H) (which = LOWER or UPPER) as an integer or INF."""
        arr = self.lo if which == LOWER else self.hi
        i = self.tindex[it]
        if not 1 <= q <= self.qmax[i]:
            raise ValueError(f"q = {q} outside 1..{self.qmax[i]} for item type {it}")
        v = arr[self.sindex[sec], self.off[i] + q - 1]
        return INF if v == BIG else int(v)

    def X(self, s, q, t, which):
        """X^-_{s,q,t} or X^+_{s,q,t} for a SKU s, 1 <= q <= qmax of its item type, and a bin type t."""
        v = self.lam(s.item_type, (t.W, t.H), q, which)
        return v if v <= t.L else INF

    def column(self, t, which):
        """X^-_{.,.,t} or X^+_{.,.,t} for all pairs (item type, q), with BIG for INF."""
        arr = (self.lo if which == LOWER else self.hi)[self.sec_of[t.id]]
        return np.where(arr <= t.L, arr, BIG)

    @classmethod
    def from_results(cls, inst, results):
        """Exact block lengths from the output of Algorithm 1: {item type: {(W, H): [None, BlockResult, ...]}}."""
        def rows():
            for it, res in results.items():
                for sec, lst in res.items():
                    for q in range(1, len(lst)):
                        yield it, sec, q, lst[q].lam, lst[q].lam
        return cls(inst, rows())


def read_rows(paths):
    """Rows (item_type, (W, H), q, lower, upper) from CSV files with columns l, w, h, rot, W, H, q and either
    `lam` (exact value, as written by scripts/run_algorithm1.py) or `lo` and `hi` (bounds); -1 stands for INF."""
    def val(x):
        v = int(x)
        if v == -1:
            return INF
        if v <= 0:
            raise ValueError(f"invalid block length {x}")
        return v
    for path in paths:
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            exact = "lam" in rd.fieldnames
            if not exact and not {"lo", "hi"} <= set(rd.fieldnames):
                raise ValueError(f"{path}: needs a column lam or the columns lo and hi")
            for r in rd:
                if r["rot"] not in ("True", "False"):
                    raise ValueError(f"{path}: rot must be True or False")
                it = (int(r["l"]), int(r["w"]), int(r["h"]), r["rot"] == "True")
                a, b = (val(r["lam"]),) * 2 if exact else (val(r["lo"]), val(r["hi"]))
                yield it, (int(r["W"]), int(r["H"])), int(r["q"]), a, b


class XView:
    """Read-only mapping {(sku id, q, bin type id): X} restricted to the finite values of X^- or X^+, with the
    interface used by milp1d.check_1d (membership and lookup)."""

    def __init__(self, inst, lengths, which):
        self.skus = {s.id: s for s in inst.skus}
        self.types = {t.id: t for t in inst.bin_types}
        self.lengths, self.which = lengths, which

    def _value(self, key):
        try:
            sid, q, tid = key
            s, t = self.skus[sid], self.types[tid]
        except (KeyError, TypeError, ValueError):
            return INF
        if not isinstance(q, (int, np.integer)) or not 1 <= q <= s.nbar:
            return INF
        return self.lengths.X(s, int(q), t, self.which)

    def __contains__(self, key):
        return self._value(key) != INF

    def __getitem__(self, key):
        v = self._value(key)
        if v == INF:
            raise KeyError(key)
        return v
