#!/usr/bin/env python3
"""Builds the small instances of the experiments on small instances (design of the experiments, Section 2).

A SKU is eligible if no block of its item type with q <= bar n_s has bounds instead of an exact value, that is, if
its item type has no row with q <= bar n_s in intervals_<DS>.csv. For the dataset DS-k and the replicate r, the
eligible SKUs, in the order of the dataset file, are permuted with numpy.random.default_rng([k, r]), and the
instance with n SKUs is formed by the first n SKUs of the permutation, listed in the order of the dataset file; the
instances of a replicate are therefore nested. Every SKU keeps its row of the dataset file, and every instance keeps
the complete catalog of bin types of its dataset.

Output in --out/<DS>:
  instances/<DS>_n<n>_r<r>_skus.csv     the rows of its SKUs, with the columns of the dataset file
  instances/<DS>_n<n>_r<r>_lengths.csv  the rows of lambda_<DS>.csv of its item types, for every cross-section and
                                        q = 1..(largest bar n_s of its SKUs of the item type); all exact
  manifest_<DS>.json                    seeds, eligible SKUs, identifiers of the SKUs of every instance and SHA-256
                                        checksums of the input and output files
The manifest keeps the identifiers of the SKUs, so the instances do not depend on the stream of numpy beyond the run
that built them. Existing instances are rebuilt only with --force, and never if <DS>/runs holds results.

Usage: python scripts/make_small_instances.py --data data --results results --out results/small \
           [--datasets DS-1 DS-2 DS-3 DS-4] [--sizes 5 10 20 40 80] [--replicates 10] [--m 4]
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bindim.data import fits_some_bin, load_instance          # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def instance_name(dataset, n, r):
    return f"{dataset}_n{n:03d}_r{r:02d}"


def _type(row, col):
    rot = row[col["rot"]]
    if rot not in ("True", "False"):
        raise ValueError(f"rot must be True or False, not {rot!r}")
    return int(row[col["l"]]), int(row[col["w"]]), int(row[col["h"]]), rot == "True"


def first_interval_q(path):
    """{item type: smallest q with bounds} from a file of intervals (columns l, w, h, rot, q, ...); {} if absent."""
    qmin = {}
    if not os.path.exists(path):
        return qmin
    with open(path, newline="") as f:
        rd = csv.reader(f)
        col = {c: k for k, c in enumerate(next(rd))}
        for row in rd:
            it, q = _type(row, col), int(row[col["q"]])
            if q < 1:
                raise ValueError(f"{path}: q = {q}")
            qmin[it] = min(qmin.get(it, q), q)
    return qmin


def make_dataset(a, dataset):
    k = int(dataset.split("-")[1])
    data_path = os.path.join(a.data, f"{dataset}_skus.csv")
    lam_path = os.path.join(a.results, dataset, f"lambda_{dataset}.csv")
    itv_path = os.path.join(a.results, dataset, f"intervals_{dataset}.csv")
    out = os.path.join(a.out, dataset)
    runs = os.path.join(out, "runs")
    if os.path.isdir(runs) and os.listdir(runs):
        sys.exit(f"{runs} holds results of runs on the existing instances; move it away before rebuilding them")
    if os.path.exists(os.path.join(out, f"manifest_{dataset}.json")) and not a.force:
        sys.exit(f"{out} already holds instances; use --force to rebuild them")
    if os.path.isdir(os.path.join(out, "instances")):
        shutil.rmtree(os.path.join(out, "instances"))
    os.makedirs(os.path.join(out, "instances"))

    with open(data_path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        raw = list(rd)
    inst = load_instance(data_path, dataset, m=a.m)
    sid = header.index("sku_id")
    if [r[sid].strip() for r in raw] != [s.id for s in inst.skus]:
        raise AssertionError("the rows of the dataset file do not match the instance")
    if fits_some_bin(inst):
        raise ValueError(f"{dataset}: some SKUs fit in no bin type")

    qmin = first_interval_q(itv_path)
    eligible = [i for i, s in enumerate(inst.skus) if s.item_type not in qmin or s.nbar < qmin[s.item_type]]
    if max(a.sizes) > len(eligible):
        raise ValueError(f"{dataset}: only {len(eligible)} eligible SKUs")
    instances = []
    for r in range(1, a.replicates + 1):
        perm = np.random.default_rng([k, r]).permutation(len(eligible))
        for n in a.sizes:
            idx = sorted(eligible[int(p)] for p in perm[:n])
            instances.append((n, r, idx))

    # rows of lambda_<DS>.csv needed: q up to the largest bar n_s of the selected SKUs of each item type
    need = {}
    for _, _, idx in instances:
        for i in idx:
            s = inst.skus[i]
            need[s.item_type] = max(need.get(s.item_type, 0), s.nbar)
    for it, qn in need.items():
        if it in qmin and qmin[it] <= qn:
            raise AssertionError(f"item type {it} has bounds for q = {qmin[it]} <= {qn}")
    secs = sorted({(t.W, t.H) for t in inst.bin_types})
    rows = {}
    with open(lam_path, newline="") as f:
        rd = csv.reader(f)
        lam_header = next(rd)
        col = {c: j for j, c in enumerate(lam_header)}
        for row in rd:
            it = _type(row, col)
            qn = need.get(it)
            if qn is None:
                continue
            q = int(row[col["q"]])
            if q > qn:
                continue
            key = (it, int(row[col["W"]]), int(row[col["H"]]), q)
            if key in rows:
                raise ValueError(f"{lam_path}: repeated row {key}")
            if int(row[col["lam"]]) == 0 or int(row[col["lam"]]) < -1:
                raise ValueError(f"{lam_path}: invalid value in {key}")
            rows[key] = row

    manifest = dict(dataset=dataset, k=k, m=a.m, sizes=a.sizes, replicates=a.replicates,
                    generator="numpy.random.default_rng([k, r]).permutation(number of eligible SKUs)",
                    numpy=np.__version__, skus=len(inst.skus), eligible=len(eligible),
                    eligible_items=sum(inst.skus[i].d for i in eligible),
                    files={"data": dict(path=data_path, sha256=sha256(data_path)),
                           "lambda": dict(path=lam_path, sha256=sha256(lam_path)),
                           "intervals": dict(path=itv_path, sha256=sha256(itv_path) if os.path.exists(itv_path) else None)},
                    instances=[])
    for n, r, idx in instances:
        name = instance_name(dataset, n, r)
        skus = [inst.skus[i] for i in idx]
        qmax = {}
        for s in skus:
            qmax[s.item_type] = max(qmax.get(s.item_type, 0), s.nbar)
        out_rows = []
        for it in sorted(qmax):
            for (W, H) in secs:
                for q in range(1, qmax[it] + 1):
                    key = (it, W, H, q)
                    if key not in rows:
                        raise ValueError(f"{lam_path}: missing row {key}")
                    out_rows.append(rows[key])
        sp = os.path.join(out, "instances", f"{name}_skus.csv")
        lp = os.path.join(out, "instances", f"{name}_lengths.csv")
        with open(sp, "w", newline="") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(header)
            wr.writerows(raw[i] for i in idx)
        with open(lp, "w", newline="") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(lam_header)
            wr.writerows(out_rows)
        manifest["instances"].append(dict(name=name, n=n, r=r, seed=[k, r], skus=[s.id for s in skus],
                                          items=sum(s.d for s in skus), item_types=len(qmax),
                                          files={"skus": dict(path=os.path.relpath(sp, out), sha256=sha256(sp)),
                                                 "lengths": dict(path=os.path.relpath(lp, out), sha256=sha256(lp))}))
    with open(os.path.join(out, f"manifest_{dataset}.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"{dataset}: {len(eligible)} eligible SKUs of {len(inst.skus)}, {len(instances)} instances", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", required=True, help="folder with <DS>/lambda_<DS>.csv and <DS>/intervals_<DS>.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["DS-1", "DS-2", "DS-3", "DS-4"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[5, 10, 20, 40, 80])
    ap.add_argument("--replicates", type=int, default=10)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if sorted(set(a.sizes)) != a.sizes or a.sizes[0] < 1 or a.replicates < 1:
        sys.exit("the sizes must be increasing and positive, and there must be at least one replicate")
    for ds in a.datasets:
        make_dataset(a, ds)


if __name__ == "__main__":
    main()
