"""Random instances of the one-dimensional problem with synthetic block lengths, for the tests of the heuristics and
the lower bound. The block lengths do not come from a packing: lambda* is a random nondecreasing sequence in q for
every item type and cross-section (INF from some q on, or never), and the bounds satisfy
lower <= lambda* <= upper pointwise, are not necessarily monotone (the closure of lengths.BlockLengths makes them so)
and are exact for q = 1."""
import random

from bindim.data import BinType, Instance, SKU
from bindim.lengths import INF

SECTIONS = [(4, 5), (6, 5), (4, 7)]
LENGTHS = [20, 24, 30, 36, 40]


def synthetic(rng: random.Random, max_skus=12, max_d=15, max_types=4, intervals=True, ties=True):
    """Returns (instance, rows for BlockLengths, lambda* as {(item type, (W, H), q): value})."""
    while True:
        nT = rng.randint(1, max_types)
        types = []
        for k in range(nT):
            if ties and types and rng.random() < 0.25:
                L, W, H = types[rng.randrange(len(types))][1:]          # same dimensions: ties broken by index
            else:
                L, (W, H) = rng.choice(LENGTHS), rng.choice(SECTIONS)
            types.append((f"t{k}", L, W, H))
        bin_types = tuple(BinType(i, L, W, H) for i, L, W, H in types)
        pool = [(k + 2, k + 1, 1, rng.random() < 0.5) for k in range(rng.randint(1, 4))]
        skus = tuple(SKU(f"s{k}", *pool[rng.randrange(len(pool))][:3], d=rng.randint(1, max_d), n=rng.randint(1, 5),
                         rot=False) for k in range(rng.randint(1, max_skus)))
        # rotatability is part of the item type; take it from the pool
        skus = tuple(SKU(s.id, s.l, s.w, s.h, s.d, s.n, rot=next(p[3] for p in pool if p[:3] == (s.l, s.w, s.h)))
                     for s in skus)
        inst = Instance(skus=skus, bin_types=bin_types, m=rng.randint(1, 4))
        qmax = {}
        for s in skus:
            qmax[s.item_type] = max(qmax.get(s.item_type, 0), s.nbar)
        secs = sorted({(t.W, t.H) for t in bin_types})
        Lmax = max(t.L for t in bin_types)
        lam, rows = {}, []
        for it, qm in qmax.items():
            for sec in secs:
                v = rng.randint(1, Lmax)
                for q in range(1, qm + 1):
                    if q > 1 and v != INF:
                        v = INF if rng.random() < 0.04 else v + rng.choice([0, 0, 0, 1, 2, 3, 5, 8, 13])
                    lam[(it, sec, q)] = v
                    if q == 1 or not intervals:
                        lo = hi = v
                    else:
                        lo = v if v == INF and rng.random() < 0.5 else max(1, (Lmax if v == INF else v) - rng.choice([0, 0, 1, 3, 7]))
                        hi = INF if rng.random() < 0.05 else (v if v == INF else v + rng.choice([0, 0, 0, 1, 4, 9]))
                    rows.append((it, sec, q, lo, hi))
        if all(any(lam[(s.item_type, (t.W, t.H), 1)] <= t.L for t in bin_types) for s in skus):
            return inst, rows, lam


def exact_X(inst, lam):
    """{(sku id, q, bin type id): X*} for the finite values of X* given by lambda*."""
    X = {}
    for s in inst.skus:
        for t in inst.bin_types:
            for q in range(1, s.nbar + 1):
                v = lam[(s.item_type, (t.W, t.H), q)]
                if v <= t.L:
                    X[(s.id, q, t.id)] = v
    return X


def X_dict(inst, lengths, which):
    """{(sku id, q, bin type id): X^- or X^+} for the finite values."""
    X = {}
    for s in inst.skus:
        for t in inst.bin_types:
            for q in range(1, s.nbar + 1):
                v = lengths.X(s, q, t, which)
                if v != INF:
                    X[(s.id, q, t.id)] = v
    return X
