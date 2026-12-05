"""Lower bound on the optimal cost (Section 4 of the working document on the heuristics).

Prices from two resources: for weights alpha_t in [0, 1],
    chi_{s,q,t} = V_t (alpha_t X^-_{s,q,t} / L_t + (1 - alpha_t) / m),
    pi_s(alpha) = min{chi_{s,q,t} / q : 1 <= q <= bar n_s, t in T^-_{s,q}}        (Proposition 2: admissible),
and z^LB(pi) = sum_s d_s pi_s. The weights are chosen by golden section searches, first on a common weight for all
types and then one weight at a time (coordinate ascent; every alpha gives a valid bound). The prices are then scaled
by 1 / gamma(pi), gamma(pi) = max_t Phi_t(pi) / V_t, where Phi_t(pi) is the largest total price of a pattern of
type t, computed exactly by dynamic programming after the two reductions of Section 4.2 (Lemma 1).

The prices depend on a SKU only through its item type and bar n_s; they are computed once per such pair ("key").

Rigour of the floating-point computation. Every computed charge has relative error at most 6u (u = 2^-53), so the
prices are multiplied by 1 - PRICE_SAFETY before use, which makes them not larger than the exact prices pi(alpha)
for the (exactly representable) weights used; smaller prices are still admissible. The total price is summed with
math.fsum, and the dynamic program adds at most m rounded terms, so the final quotient is multiplied by
1 - BOUND_SAFETY, which exceeds the accumulated relative error (at most (m + 6)u) for any m below 10^6. The returned
values are therefore valid lower bounds, not approximations of them.
"""
import math
from dataclasses import dataclass

import numpy as np

from .lengths import BIG, LOWER

PRICE_SAFETY = 1e-12
BOUND_SAFETY = 1e-9
_INVPHI = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass
class Bound:
    value: float          # z^LB(pi / gamma(pi)) = z^LB(pi) / gamma(pi), rounded down as explained above
    unscaled: float       # z^LB(pi(alpha)), rounded down
    gamma: float          # gamma(pi) as computed
    alpha: tuple          # weights, in the order of inst.bin_types
    phi: tuple            # Phi_t(pi), in the order of inst.bin_types
    sweeps: int           # sweeps of the coordinate ascent


class PriceData:
    """Prices per key (item type, bar n_s) for given weights, with the lower (or upper) block lengths."""

    def __init__(self, inst, lengths, which=LOWER):
        self.inst, self.lengths, self.which = inst, lengths, which
        self.m = inst.m
        key_of, it, nb, D, mult = {}, [], [], [], []
        self.key_of_sku = []
        for s in inst.skus:
            key = (lengths.tindex[s.item_type], s.nbar)
            if key not in key_of:
                key_of[key] = len(it)
                it.append(key[0]), nb.append(key[1]), D.append(0), mult.append(0)
            k = key_of[key]
            D[k] += s.d
            mult[k] += 1
            self.key_of_sku.append(k)
        self.key_it = np.array(it, dtype=np.int64)
        self.key_nbar = np.array(nb, dtype=np.int64)
        if sum(D) >= 2 ** 53 or any(t.V >= 2 ** 53 for t in inst.bin_types):
            raise ValueError("demands and volumes must be below 2^53 for the error analysis")
        self.D = np.array(D, dtype=np.float64)               # exact: integers below 2^53
        self.mult = np.array(mult, dtype=np.int64)
        self.pos = lengths.off[self.key_it] + self.key_nbar - 1
        qmax = lengths.qmax
        q = np.arange(lengths.N, dtype=np.int64) - np.repeat(lengths.off, qmax) + 1
        self.levels = [lengths.off[qmax >= k] + k - 1 for k in range(2, int(qmax.max(initial=0)) + 1)]
        self.fin, self.a, self.b, self.usable = [], [], [], []
        for t in inst.bin_types:
            X = lengths.column(t, which)
            fin = X != BIG
            # V_t X / (L_t q) = W_t H_t X / q, with W_t H_t X <= V_t < 2^53 exact in floating point; and V_t / (m q)
            self.fin.append(fin)
            self.a.append((t.W * t.H * X[fin]).astype(np.float64) / q[fin])
            self.b.append(float(t.V) / (self.m * q[fin]).astype(np.float64))
            self.usable.append(bool(fin.any()))

    def type_prices(self, k, alpha):
        """min{chi_{s,q,t} / q : q <= bar n_s, t = type k} for every key (inf if no q is compatible)."""
        f = np.full(self.lengths.N, np.inf)
        f[self.fin[k]] = alpha * self.a[k] + (1.0 - alpha) * self.b[k]
        for P in self.levels:                                  # prefix minima over q within each item type
            f[P] = np.minimum(f[P], f[P - 1])
        return f[self.pos]

    def prices(self, alpha):
        """pi(alpha) per key."""
        P = np.full(len(self.pos), np.inf)
        for k in range(len(alpha)):
            if self.usable[k]:
                P = np.minimum(P, self.type_prices(k, alpha[k]))
        if not np.isfinite(P).all():
            raise AssertionError("a key has no compatible bin type for q = 1")
        return P

    def total(self, P):
        return float(self.D @ P)


def _golden(f, tol):
    """Maximizes a concave function on [0, 1] by golden section; returns (value, argument) of the best point
    evaluated, endpoints included."""
    a, b = 0.0, 1.0
    best = max((f(0.0), 0.0), (f(1.0), 1.0))
    c, d = b - _INVPHI * (b - a), a + _INVPHI * (b - a)
    fc, fd = f(c), f(d)
    best = max(best, (fc, c), (fd, d))
    while b - a > tol:
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - _INVPHI * (b - a)
            fc = f(c)
            best = max(best, (fc, c))
        else:
            a, c, fc = c, d, fd
            d = a + _INVPHI * (b - a)
            fd = f(d)
            best = max(best, (fd, d))
    return best


def optimize_weights(pd, tol=1e-6, rtol=1e-6, max_sweeps=50):
    """Weights alpha by golden section on a common weight, then coordinate ascent until a sweep improves the bound
    by a relative rtol or less (at most max_sweeps sweeps); `tol` is the length of the final interval of each golden
    section search. Returns (alpha, sweeps)."""
    nT = len(pd.inst.bin_types)
    _, a0 = _golden(lambda a: pd.total(pd.prices([a] * nT)), tol)
    alpha = [a0] * nT
    C = np.full((len(pd.pos), nT), np.inf)
    for k in range(nT):
        if pd.usable[k]:
            C[:, k] = pd.type_prices(k, alpha[k])
    z = pd.total(C.min(axis=1))
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        z_old = z
        for k in range(nT):
            if not pd.usable[k]:
                continue
            others = np.delete(C, k, axis=1).min(axis=1) if nT > 1 else np.full(len(pd.pos), np.inf)
            val, a = _golden(lambda x: float(pd.D @ np.minimum(others, pd.type_prices(k, x))), tol)
            if val > z:
                alpha[k], z = a, val
                C[:, k] = pd.type_prices(k, a)
        if z - z_old <= rtol * abs(z):
            break
    return alpha, sweeps


def max_pattern_price(pd, k, P):
    """Phi_t(pi) for the type with index k and prices P per key, by the dynamic program of Section 4.2."""
    inst, lengths, m = pd.inst, pd.lengths, pd.m
    t = inst.bin_types[k]
    X = lengths.column(t, pd.which)
    nb, K = pd.key_nbar, len(pd.pos)
    kid = np.repeat(np.arange(K, dtype=np.int64), nb)
    starts = np.cumsum(nb) - nb
    qq = np.arange(int(nb.sum()), dtype=np.int64) - np.repeat(starts, nb) + 1
    p = lengths.off[pd.key_it[kid]] + qq - 1
    x = X[p]
    last = qq == nb[kid]
    nxt = X[np.where(last, p, p + 1)]                    # X at q + 1 (same item type, since q < bar n_s <= qmax)
    keep = (x != BIG) & (last | (nxt != x))              # per key and length, the largest q (first reduction)
    okey, oq, olen = kid[keep], qq[keep], x[keep]
    if len(okey) == 0:
        return 0.0
    oval = P[okey] * oq
    omult = pd.mult[okey]
    # Lemma 1: per length, the m objects of largest value, counting the SKUs that share a key
    o = np.lexsort((-oval, olen))
    okey, oq, olen, oval, omult = okey[o], oq[o], olen[o], oval[o], omult[o]
    _, gstart = np.unique(olen, return_index=True)
    cum = np.cumsum(omult) - omult
    gcum = np.repeat(cum[gstart], np.diff(np.append(gstart, len(olen))))
    copies = np.clip(m - (cum - gcum), 0, omult)
    sel = copies > 0
    okey, olen, oval, copies = okey[sel], olen[sel], oval[sel], copies[sel]
    # SKU of each kept object: copy i of key okey (the kept copies of a key are its first SKUs at every length)
    rep = np.repeat(np.arange(len(okey)), copies)
    cidx = np.arange(int(copies.sum())) - np.repeat(np.cumsum(copies) - copies, copies)
    dkey, dcopy, dlen, dval = okey[rep], cidx, olen[rep], oval[rep]
    g = math.gcd(int(t.L), *[int(v) for v in np.unique(dlen)])
    Lg = t.L // g
    dlen = dlen // g
    o = np.lexsort((dcopy, dkey))
    dkey, dcopy, dlen, dval = dkey[o], dcopy[o], dlen[o], dval[o]
    sku = dkey * (m + 1) + dcopy
    bounds = np.flatnonzero(np.diff(sku)) + 1
    psi = np.full((m + 1, Lg + 1), -np.inf)
    psi[0, 0] = 0.0
    done = 0
    for lens, vals in zip(np.split(dlen, bounds), np.split(dval, bounds)):
        objs = list(zip(lens.tolist(), vals.tolist()))
        for kk in range(min(m, done + 1), 0, -1):         # row kk - 1 is still the old one: one object per SKU
            row, prev = psi[kk], psi[kk - 1]
            for ell, v in objs:
                np.maximum(row[ell:], prev[:Lg + 1 - ell] + v, out=row[ell:])
        done += 1
    return float(psi.max())


def lower_bound(inst, lengths, which=LOWER, alpha=None, tol=1e-6, rtol=1e-6, max_sweeps=50):
    """Lower bound of Section 4 with the lower block lengths (which = LOWER, a valid bound) or with the upper ones
    (which = UPPER, for comparison only). If `alpha` is given, the weights are not optimized."""
    pd = PriceData(inst, lengths, which)
    sweeps = 0
    if alpha is None:
        alpha, sweeps = optimize_weights(pd, tol, rtol, max_sweeps)
    alpha = [min(1.0, max(0.0, float(a))) for a in alpha]
    P = pd.prices(alpha) * (1.0 - PRICE_SAFETY)
    z = math.fsum((pd.D * P).tolist())
    phi = [max_pattern_price(pd, k, P) for k in range(len(inst.bin_types))]
    gamma = max(f / t.V for f, t in zip(phi, inst.bin_types))
    if not gamma > 0:
        raise AssertionError("gamma must be positive")
    unscaled = z * (1.0 - BOUND_SAFETY)
    value = max(unscaled, z / gamma * (1.0 - BOUND_SAFETY))
    return Bound(value, unscaled, gamma, tuple(alpha), tuple(phi), sweeps)
