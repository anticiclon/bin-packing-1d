"""Independent validator of three-dimensional solutions and blocks.

It is written directly from the definitions of Section 3 and deliberately shares no code with the
solution methods (in particular, it does not use `data.orientations`). Every solution or block produced
by the methods is checked here before it is accepted. A bin is the box [0,L] x [0,W] x [0,H], where W is
its depth (D in the paper).
"""
from .data import Instance, PackedBin, PlacedItem, SKU


class InvalidSolution(Exception):
    def __init__(self, code: str, msg: str):
        super().__init__(f"[{code}] {msg}")
        self.code = code


def _admissible(s: SKU, it: PlacedItem) -> bool:
    if s.rot:
        return sorted((it.dx, it.dy, it.dz)) == sorted((s.l, s.w, s.h))
    return it.dz == s.h and ((it.dx, it.dy) == (s.l, s.w) or (it.dx, it.dy) == (s.w, s.l))


def _check_items(items, skus: dict, L: int, W: int, H: int, where: str):
    """Integrality, known SKU, admissible orientation and containment in [0,L] x [0,W] x [0,H]."""
    for it in items:
        if not all(type(v) is int for v in (it.x, it.y, it.z, it.dx, it.dy, it.dz)):
            raise InvalidSolution("integer", f"{where}: non-integer coordinate or extent in {it}")
        if it.sku not in skus:
            raise InvalidSolution("sku", f"{where}: unknown SKU {it.sku}")
        if not _admissible(skus[it.sku], it):
            raise InvalidSolution("orientation", f"{where}: inadmissible orientation in {it}")
        if it.x < 0 or it.y < 0 or it.z < 0 or it.x + it.dx > L or it.y + it.dy > W or it.z + it.dz > H:
            raise InvalidSolution("outside", f"{where}: item outside [0,{L}]x[0,{W}]x[0,{H}]: {it}")


def _check_pairs(items, stacking: bool, where: str):
    """Non-overlap (interiors disjoint) and, if requested, the stacking constraint (2) for distinct SKUs.
    Items are sorted by x; a pair whose X-interiors intersect satisfies x_j < x_i + dx_i (with x_j >= x_i)."""
    order = sorted(items, key=lambda it: it.x)
    for a, i in enumerate(order):
        for j in order[a + 1:]:
            if j.x >= i.x + i.dx:
                break
            if i.y < j.y + j.dy and j.y < i.y + i.dy and i.z < j.z + j.dz and j.z < i.z + i.dz:
                raise InvalidSolution("overlap", f"{where}: {i} and {j} overlap")
            if stacking and i.sku != j.sku:
                raise InvalidSolution("stacking", f"{where}: {i} and {j} violate the stacking constraint")


def validate_solution(inst: Instance, bins) -> int:
    """Checks a solution of the bin dimensioning problem and returns its cost (total bin volume)."""
    skus = {s.id: s for s in inst.skus}
    types = {t.id: t for t in inst.bin_types}
    stored = {sid: 0 for sid in skus}
    cost = 0
    for b, pb in enumerate(bins):
        if not isinstance(pb, PackedBin) or pb.type not in types:
            raise InvalidSolution("type", f"bin {b}: unknown bin type {getattr(pb, 'type', pb)}")
        t = types[pb.type]
        where = f"bin {b} ({t.id})"
        _check_items(pb.items, skus, t.L, t.W, t.H, where)
        _check_pairs(pb.items, True, where)
        count = {}
        for it in pb.items:
            count[it.sku] = count.get(it.sku, 0) + 1
        if len(count) > inst.m:
            raise InvalidSolution("sku_limit", f"{where}: {len(count)} distinct SKUs > m = {inst.m}")
        for sid, c in count.items():
            if c > skus[sid].n:
                raise InvalidSolution("qty_limit", f"{where}: {c} items of SKU {sid} > n_s = {skus[sid].n}")
            stored[sid] += c
        cost += t.V
    for sid, c in stored.items():
        if c != skus[sid].d:
            raise InvalidSolution("demand", f"SKU {sid}: {c} items stored, d_s = {skus[sid].d}")
    return cost


def validate_block(s: SKU, items, q: int, X: int, W: int, H: int) -> int:
    """Checks that `items` are q items of SKU s packed in [0,X] x [0,W] x [0,H]; returns the occupied length."""
    where = f"block of SKU {s.id}"
    if len(items) != q:
        raise InvalidSolution("count", f"{where}: {len(items)} items instead of {q}")
    if any(it.sku != s.id for it in items):
        raise InvalidSolution("sku", f"{where}: item of another SKU")
    _check_items(items, {s.id: s}, X, W, H, where)
    _check_pairs(items, False, where)
    return max((it.x + it.dx for it in items), default=0)
