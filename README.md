# Exact dimensional decomposition for bin dimensioning

Implementation of the method of the working draft (Sections 3–5): exact block lengths with Algorithm 1,
the one-dimensional problem and its MILP formulation, and the reconstruction of three-dimensional solutions.

## Layout

| path | content | paper |
|---|---|---|
| `bindim/data.py` | instances, orientations, bin catalog; lengths as integers in 0.01 cm | Section 3 |
| `bindim/validate.py` | independent validator of solutions and blocks | Section 3 |
| `bindim/block.py` | block lengths λ_s(q, W, H): bounds (layers and 3D guillotine construction), 0-1 model, Algorithm 1 | Sections 4.2–4.3 |
| `bindim/milp1d.py` | X\*\_{s,q,t}, z^UB, \|J_t\|, MILP, reconstruction in 3D | Section 4.4, Section 5 |
| `bindim/lengths.py` | bounds λ^-_s ≤ λ_s ≤ λ^+_s, lower and upper block lengths X^-, X^+ | heuristics, Section 2 |
| `bindim/heuristics.py` | the eighteen constructive heuristics (Algorithm 2) and their independent check | heuristics, Section 3 |
| `bindim/lower_bound.py` | lower bound from two-resource prices, scaled by the largest pattern price | heuristics, Section 4 |
| `tests/` | test suite and independent oracles (`oracles.py`) | |
| `scripts/run_algorithm1.py` | Algorithm 1 on a chunk of the item types of a dataset | |
| `scripts/combine.py` | merges the chunks and checks completeness | |
| `scripts/check_variants.py` | real-scale cross-check of Algorithm 1 on a sample of item types | |
| `scripts/run_heuristics.py` | heuristics and lower bound on a dataset | heuristics, Section 5 |
| `euler/run_algorithm1.pbs` | array job for Euler (PBS Pro) | |
| `euler/run_heuristics.pbs` | job for `run_heuristics.py` on Euler | |
| `euler/check_variants.pbs` | job for `check_variants.py` on Euler | |

A bin type has a length `L` along its front opening (axis X), a depth `W` (axis Y) and a height `H` (axis Z).
In the code and in the result files, `W` is the depth, written D in the paper, so the cross-sections are
`(W, H)` and λ_s(q, W, H) is λ_s(q, D, H) of the paper; likewise, the sets of extents Δ^X, Δ^Y, Δ^Z of the
paper are `DX`, `DY`, `DZ`, and D\* is `Wstar`.

## Guarantees

- All geometry uses integers (0.01 cm), so there are no rounding errors.
- Any solver status other than optimal or infeasible (for example, a time limit) raises `SolverIncomplete`;
  such a result is never stored.
- Every optimal block is checked by the independent validator, and its occupied length must equal the
  computed block length. A block length below its proven lower bound raises `Inconsistency`.
- The MILP solution is checked against Definition 4.4, converted into a three-dimensional solution and
  validated; its cost must equal the MILP cost.

## Heuristics and lower bound

`scripts/run_heuristics.py` reads the block lengths from the files of `run_algorithm1.py` (column `lam`) and, for the
block lengths that are not known exactly, from files with columns `l, w, h, rot, W, H, q, lo, hi` (bounds; −1 stands
for a value above the largest bin length). It writes the bound with the lower and with the upper block lengths
(`bound_<DS>.csv`) and one row per heuristic (`heuristics_<DS>.csv`). Every solution is checked against
Definition 4.4 with the upper block lengths, and `--check3d K` rebuilds K random bins of each solution in three
dimensions and validates them. The bound is a valid lower bound in exact arithmetic: the floating-point prices are
reduced by safety factors that exceed the rounding errors (see the docstring of `bindim/lower_bound.py`).

```bash
qsub -v DATASET=DS-4 euler/run_heuristics.pbs                       # all chunk files of results/DS-4
qsub -v DATASET=DS-4,INTERVALS='results/DS-4/intervals_*.csv' euler/run_heuristics.pbs
```

## Tests

```bash
python3 -m pytest -q
```

The suite compares Algorithm 1 with exhaustive search, with a big-M formulation with continuous positions,
with itself without bounds, without the meet-in-the-middle reduction and without reuse of equivalent
cross-sections, and with HiGHS. It checks the properties proven in the paper (monotonicity, Lemma 4.2,
bounds, symmetries, scaling). The MILP is compared with dynamic programming over the demands, and the whole
decomposition with a direct three-dimensional MILP (Theorem 4.1). The validator is tested on deliberately
invalid solutions. The eighteen heuristics are compared, bin by bin, with a direct implementation that scans all
open bins; the prices are compared with exact rational arithmetic, their admissibility is checked on all patterns,
the largest pattern price with enumeration, and the bound with the optimum and with the linear relaxation of the
pattern formulation. The tests use small models, within the limits of the restricted Gurobi license.

## Euler

```bash
module load python/3.12.8 gurobi/12.0.3
python3 -c "import numpy, scipy, gurobipy"      # install with pip --user if missing
python3 -m pytest -q
qsub -v DATASET=DS-4,NCHUNKS=200 -J 0-199 euler/run_algorithm1.pbs
python3 scripts/combine.py --data data --dataset DS-4 --res results/DS-4
```

An item type that needs a block model with more than `--max-nnz` nonzeros (default 5e7), whose model is not
solved within `--time-limit` seconds (default 14400), or for which Gurobi fails or memory runs out, is not written to the results: it is listed in `pending_<DS>_<chunk>.csv` and the
run continues with the next item type. `combine.py` then reports its rows as missing, and it is retried
whenever the chunk is relaunched (for example, with a larger `--max-nnz` on a node with more memory).

A subjob that is cut (for example, by the walltime) is relaunched with the same command: rows are written
per complete item type, and incomplete item types are recomputed. `blocks_*.jsonl` (with `--save-blocks`)
may then contain repeated entries for a recomputed item type, all valid. If an item type does not finish
within the walltime, relaunch its chunk with more cores and `--threads`.

Item types that remain unfinished can be completed with intervals instead of exact values. With `MODE=tolerant`, a
block whose model is not solved within the limits gets an interval and the item type goes on; after `MAXFAIL`
(default 1) such blocks in a cross-section, its remaining blocks are computed from the bounds only. With `TYPELIMIT`
(seconds), the blocks of an item type not yet begun once that time has elapsed since its start are computed from
the bounds only (method `budget:...`; the block in progress is finished), so that no item type can exceed the
walltime because of many models that each stay below `TIMELIMIT`. With `MODE=bounds`, no model is solved. Both modes
reuse the values recorded in `unfinished_*`, `partial_*` and `partial_blocks_*` (the block that failed keeps its
interval [LB, UB] and is not attempted again), write the exact values to `lambda_<tag>.csv` and the intervals to
`intervals_<tag>.csv` (columns `lo`, `hi`, with −1 for a value above the largest bin length), and an interval [lo,
hi] always contains λ: `lo` is the smallest normal length not below the proven lower bound (Lemma 4.2) and `hi` the
length of a validated packing. `combine.py` merges both kinds of files.

```bash
awk 'FNR == 2 {print FILENAME}' results/DS-4/unfinished_*.csv | sed -E 's/.*DS-4_0*([0-9]+)of0200.csv/\1/' > tolerant_DS-4.txt
N=$(wc -l < tolerant_DS-4.txt)
qsub -v DATASET=DS-4,NCHUNKS=200,CHUNKLIST=tolerant_DS-4.txt,MODE=tolerant,TIMELIMIT=3600 -J 0-$((N-1)) euler/run_algorithm1.pbs
```

Output `results/<DS>/lambda_<DS>.csv`: one row per item type (`l, w, h, rot`, in 0.01 cm), cross-section
(`W, H`) and `q`; `lam` is λ_s(q, W, H) in 0.01 cm, or −1 if it exceeds the largest bin length; `method`
tells how it was obtained (`bounds`, `model`, `model:infeasible`, `model:empty`, `equivalent`,
`LB>Lbar`, `monotone`, `no_orientation`). The suffix `+resolve` marks a case in which the solver reported a
value above the occupied length of its own solution; the value was not accepted and the model was solved again
for shorter lengths.
