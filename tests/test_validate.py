"""Tests of the independent validator: a valid solution (the bin of Figure 2) and deliberately broken ones."""
import dataclasses
import pytest

from bindim.data import BinType, Instance, PackedBin, PlacedItem, SKU, to_units
from bindim.validate import InvalidSolution, validate_block, validate_solution

A = SKU("A", 20, 15, 10, d=6, n=6, rot=True)
B = SKU("B", 12, 8, 30, d=3, n=3, rot=False)
C = SKU("C", 22, 20, 11, d=4, n=4, rot=True)
T = BinType("t", 100, 20, 50)


def figure2_items():
    a = [PlacedItem("A", 0, 0, 0, 20, 10, 15), PlacedItem("A", 0, 0, 15, 20, 10, 15),
         PlacedItem("A", 0, 0, 30, 20, 15, 10), PlacedItem("A", 0, 0, 40, 20, 15, 10),
         PlacedItem("A", 20, 0, 0, 10, 15, 20), PlacedItem("A", 20, 0, 20, 10, 15, 20)]
    b = [PlacedItem("B", 30 + 12 * i, 0, 0, 12, 8, 30) for i in range(3)]
    c = [PlacedItem("C", 66, 0, 11 * i, 22, 20, 11) for i in range(4)]
    return a + b + c


def inst(m=3, skus=(A, B, C)):
    return Instance(skus=tuple(skus), bin_types=(T,), m=m)


def check(code, instance, items):
    with pytest.raises(InvalidSolution) as e:
        validate_solution(instance, [PackedBin("t", items)])
    assert e.value.code == code


def replace(items, k, **kw):
    out = list(items)
    out[k] = dataclasses.replace(out[k], **kw)
    return out


def test_valid_solution():
    assert validate_solution(inst(), [PackedBin("t", figure2_items())]) == 100 * 20 * 50


def test_valid_two_bins_and_touching_items():
    P = SKU("P", 10, 10, 10, d=2, n=1, rot=True)
    Q = SKU("Q", 10, 10, 10, d=1, n=1, rot=True)
    I = Instance(skus=(P, Q), bin_types=(BinType("t", 50, 10, 50),), m=2)
    b1 = PackedBin("t", [PlacedItem("P", 0, 0, 0, 10, 10, 10), PlacedItem("Q", 10, 0, 10, 10, 10, 10)])
    b2 = PackedBin("t", [PlacedItem("P", 40, 0, 40, 10, 10, 10)])
    assert validate_solution(I, [b1, b2]) == 2 * 50 * 10 * 50


def test_overlap():
    check("overlap", inst(), replace(figure2_items(), 1, z=14))


def test_stacking_depth():
    # a B item placed behind A items (X-projections intersect, separated along Y, no overlap)
    check("stacking", inst(), replace(figure2_items(), 8, x=0, y=10, z=0))


def test_stacking_vertical():
    P = SKU("P", 10, 10, 10, d=1, n=1, rot=True)
    Q = SKU("Q", 10, 10, 10, d=1, n=1, rot=True)
    I = Instance(skus=(P, Q), bin_types=(BinType("t", 50, 10, 50),), m=2)
    with pytest.raises(InvalidSolution) as e:
        validate_solution(I, [PackedBin("t", [PlacedItem("P", 0, 0, 0, 10, 10, 10), PlacedItem("Q", 5, 0, 10, 10, 10, 10)])])
    assert e.value.code == "stacking"


def test_orientation_non_rotatable_tilted():
    check("orientation", inst(), replace(figure2_items(), 6, dx=30, dy=8, dz=12))


def test_orientation_wrong_extents():
    check("orientation", inst(), replace(figure2_items(), 0, dx=20, dy=10, dz=16))


def test_outside():
    items = figure2_items()
    for k in range(9, 13):
        items = replace(items, k, x=79)
    check("outside", inst(), items)


def test_negative_coordinate():
    check("outside", inst(), replace(figure2_items(), 9, x=-1))


def test_sku_limit():
    check("sku_limit", inst(m=2), figure2_items())


def test_quantity_limit():
    check("qty_limit", inst(skus=(A, dataclasses.replace(B, n=2), C)), figure2_items())


def test_demand_missing_and_excess():
    check("demand", inst(skus=(dataclasses.replace(A, d=7), B, C)), figure2_items())
    check("demand", inst(skus=(dataclasses.replace(A, d=5, n=6), B, C)), figure2_items())


def test_unknown_type_and_sku_and_integer():
    with pytest.raises(InvalidSolution) as e:
        validate_solution(inst(), [PackedBin("u", figure2_items())])
    assert e.value.code == "type"
    check("sku", inst(), replace(figure2_items(), 0, sku="Z"))
    check("integer", inst(), replace(figure2_items(), 0, x=0.0))


def test_block():
    a = figure2_items()[:6]
    assert validate_block(A, a, 6, 30, 20, 50) == 30
    with pytest.raises(InvalidSolution) as e:
        validate_block(A, a, 6, 29, 20, 50)
    assert e.value.code == "outside"
    with pytest.raises(InvalidSolution) as e:
        validate_block(A, a, 5, 30, 20, 50)
    assert e.value.code == "count"


def test_to_units():
    assert to_units("40.5") == 4050 and to_units(57) == 5700 and to_units("5.7") == 570
    with pytest.raises(ValueError):
        to_units("1.005")


DATA = __import__("pathlib").Path(__file__).resolve().parents[1] / "data"


@pytest.mark.parametrize("ds", ["DS-1", "DS-2", "DS-3", "DS-4"])
def test_datasets_load(ds):
    from bindim.data import fits_some_bin, load_instance
    f = DATA / f"{ds}_skus.csv"
    if not f.exists():
        pytest.skip("data not available")
    I = load_instance(str(f), ds)
    assert len(I.skus) > 0 and len(I.bin_types) in (24, 30) and fits_some_bin(I) == []
