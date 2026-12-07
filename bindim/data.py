"""Problem data (Section 3 of the paper).

All lengths are integers in units of 0.01 cm, so that every geometric computation is exact.
Volumes are therefore expressed in (0.01 cm)^3.
"""
import csv
import itertools
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

UNITS_PER_CM = 100


def to_units(value) -> int:
    """Converts a length in cm (number or string) into an exact integer number of 0.01 cm."""
    try:
        d = Decimal(str(value).strip()) * UNITS_PER_CM
    except InvalidOperation as e:
        raise ValueError(f"not a number: {value!r}") from e
    if d != d.to_integral_value():
        raise ValueError(f"{value!r} cm is not a multiple of 0.01 cm")
    return int(d)


@dataclass(frozen=True)
class SKU:
    id: str
    l: int          # length
    w: int          # width
    h: int          # height
    d: int          # number of items d_s
    n: int          # quantity limit n_s
    rot: bool       # rotatability flag rho_s

    @property
    def volume(self) -> int:
        return self.l * self.w * self.h

    @property
    def nbar(self) -> int:
        """bar n_s = min{n_s, d_s}."""
        return min(self.n, self.d)

    @property
    def item_type(self) -> tuple:
        """Dimensions and rotatability, on which the block lengths depend (Proposition 4.1(a))."""
        return (self.l, self.w, self.h, self.rot)


@dataclass(frozen=True)
class BinType:
    id: str
    L: int          # length L_t, along the front opening (axis X)
    W: int          # depth (D_t in the paper; axis Y)
    H: int          # height H_t (axis Z)

    @property
    def V(self) -> int:
        return self.L * self.W * self.H


@dataclass(frozen=True)
class Instance:
    skus: tuple
    bin_types: tuple
    m: int

    def __post_init__(self):
        for s in self.skus:
            if min(s.l, s.w, s.h, s.d, s.n) <= 0:
                raise ValueError(f"SKU {s.id}: dimensions, d and n must be positive")
        for t in self.bin_types:
            if min(t.L, t.W, t.H) <= 0:
                raise ValueError(f"bin type {t.id}: dimensions must be positive")
        if self.m <= 0:
            raise ValueError("m must be positive")
        if len({s.id for s in self.skus}) != len(self.skus) or len({t.id for t in self.bin_types}) != len(self.bin_types):
            raise ValueError("duplicate identifiers")


@dataclass(frozen=True)
class PlacedItem:
    """An item of SKU `sku` with orientation (dx, dy, dz) and position (x, y, z)."""
    sku: str
    x: int
    y: int
    z: int
    dx: int
    dy: int
    dz: int


@dataclass
class PackedBin:
    type: str
    items: list = field(default_factory=list)


def orientations(l: int, w: int, h: int, rot: bool) -> tuple:
    """Set O_s of admissible orientations (dX, dY, dZ): the six permutations of (l, w, h) if the item is
    rotatable; otherwise only rotations about the vertical axis, {(l, w, h), (w, l, h)}."""
    if rot:
        return tuple(sorted(set(itertools.permutations((l, w, h)))))
    return tuple(sorted({(l, w, h), (w, l, h)}))


def catalog(dataset: str) -> tuple:
    """Bin types of the datasets: all combinations of the lengths (X, along the front opening), depths (Y)
    and heights (Z), in cm. The depth is the field W of BinType (D_t in the paper)."""
    if dataset in ("DS-1", "DS-2"):
        Ls, Ws, Hs = (57, 76, 115), (70, 100), (50, 70, 100, 150, 200)
    elif dataset in ("DS-3", "DS-4"):
        Ls, Ws, Hs = (38, 46, 57), (30, 60), (25, 35, 45, 55)
    else:
        raise ValueError(f"unknown dataset {dataset}")
    return tuple(BinType(f"L{L:03d}_W{W:03d}_H{H:03d}", to_units(L), to_units(W), to_units(H))
                 for L, W, H in itertools.product(Ls, Ws, Hs))


def load_instance(csv_path: str, dataset: str, m: int = 4) -> Instance:
    """Reads a file with columns sku_id, length, width, height, total_items, n_s, rotatable (lengths in cm)."""
    skus = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            rot = row["rotatable"].strip()
            if rot not in ("True", "False"):
                raise ValueError(f"SKU {row['sku_id']}: rotatable must be True or False")
            skus.append(SKU(id=row["sku_id"].strip(), l=to_units(row["length"]), w=to_units(row["width"]),
                            h=to_units(row["height"]), d=int(row["total_items"]), n=int(row["n_s"]),
                            rot=(rot == "True")))
    return Instance(skus=tuple(skus), bin_types=catalog(dataset), m=m)


def fits_some_bin(inst: Instance) -> list:
    """SKUs that violate the assumption of Section 3 (no orientation fits in any bin type)."""
    bad = []
    for s in inst.skus:
        if not any(dx <= t.L and dy <= t.W and dz <= t.H
                   for t in inst.bin_types for (dx, dy, dz) in orientations(s.l, s.w, s.h, s.rot)):
            bad.append(s.id)
    return bad
