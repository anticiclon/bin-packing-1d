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
| `tests/` | test suite and independent oracles (`oracles.py`) | |
| `scripts/run_algorithm1.py` | Algorithm 1 on a chunk of the item types of a dataset | |
| `scripts/combine.py` | merges the chunks and checks completeness | |
| `scripts/check_variants.py` | real-scale cross-check of Algorithm 1 on a sample of item types | |
| `euler/run_algorithm1.pbs` | array job for Euler (PBS Pro) | |
| `euler/check_variants.pbs` | job for `check_variants.py` on Euler | |

## Guarantees

- All geometry uses integers (0.01 cm), so there are no rounding errors.
- Any solver status other than optimal or infeasible (for example, a time limit) raises `SolverIncomplete`;
  such a result is never stored.
- Every optimal block is checked by the independent validator, and its occupied length must equal the
  computed block length. A block length below its proven lower bound raises `Inconsistency`.
- The MILP solution is checked against Definition 4.4, converted into a three-dimensional solution and
  validated; its cost must equal the MILP cost.

## Tests

```bash
python3 -m pytest -q
```

The suite compares Algorithm 1 with exhaustive search, with a big-M formulation with continuous positions,
with itself without bounds, without the meet-in-the-middle reduction and without reuse of equivalent
cross-sections, and with HiGHS. It checks the properties proven in the paper (monotonicity, Lemma 4.2,
bounds, symmetries, scaling). The MILP is compared with dynamic programming over the demands, and the whole
decomposition with a direct three-dimensional MILP (Theorem 4.1). The validator is tested on deliberately
invalid solutions. The tests use small models, within the limits of the restricted Gurobi license.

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

Output `results/<DS>/lambda_<DS>.csv`: one row per item type (`l, w, h, rot`, in 0.01 cm), cross-section
(`W, H`) and `q`; `lam` is λ_s(q, W, H) in 0.01 cm, or −1 if it exceeds the largest bin length; `method`
tells how it was obtained (`bounds`, `model`, `model:infeasible`, `model:empty`, `equivalent`,
`LB>Lbar`, `monotone`, `no_orientation`). The suffix `+resolve` marks a case in which the solver reported a
value above the occupied length of its own solution; the value was not accepted and the model was solved again
for shorter lengths.
