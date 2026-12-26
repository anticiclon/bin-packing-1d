# Exact dimensional decomposition for bin dimensioning

Implementation of the method of the working draft (Sections 3–5): exact block lengths with Algorithm 1,
the one-dimensional problem and its MILP formulation, and the reconstruction of three-dimensional solutions.

## Layout

| path | content | paper |
|---|---|---|
| `bindim/data.py` | instances, orientations, bin catalog; lengths as integers in 0.01 cm | Section 3 |
| `bindim/validate.py` | independent validator of solutions and blocks | Section 3 |
| `bindim/block.py` | block lengths λ_s(q, W, H): bounds (layers and 3D guillotine construction), 0-1 model, Algorithm 1 | Sections 4.2–4.3 |
| `bindim/milp1d.py` | X\*\_{s,q,t}, z^UB, \|J_t\|, MILP (size, starting solution, time limit, linear relaxation), reconstruction in 3D | Section 4.3, Section 6 |
| `bindim/lengths.py` | bounds λ^-_s ≤ λ_s ≤ λ^+_s, lower and upper block lengths X^-, X^+ | heuristics, Section 2 |
| `bindim/heuristics.py` | the thirty-six constructive heuristics (Algorithm 2), with group sizes chosen at placement, and their independent check | heuristics, Section 3 |
| `bindim/lower_bound.py` | lower bound from two-resource prices, scaled by the largest pattern price | heuristics, Section 4 |
| `bindim/improve.py` | improvement with the exact model (Algorithm 3): parts grown by slack, model (10)–(16) on each part; its parallel variant | heuristics, Section 5; pilot, Section 8 |
| `bindim/localsearch.py` | combinatorial local search: emptying a bin and merging two bins | third pilot, Section 3 |
| `bindim/jobs.py` | groups of bins of the separate jobs, and the history of their union | third pilot, Section 2 |
| `bindim/check3d.py` | three-dimensional check of a bin built with the upper block lengths: a packing of length at most X^+ found again for each group | heuristics, Section 2 |
| `tests/` | test suite and independent oracles (`oracles.py`) | |
| `scripts/run_algorithm1.py` | Algorithm 1 on a chunk of the item types of a dataset | |
| `scripts/combine.py` | merges the chunks and checks completeness | |
| `scripts/check_variants.py` | real-scale cross-check of Algorithm 1 on a sample of item types | |
| `scripts/run_heuristics.py` | heuristics and lower bound on a dataset | heuristics, Sections 3, 4 and 6 |
| `scripts/make_small_instances.py` | small instances drawn from the datasets | small instances, Section 2 |
| `scripts/run_small.py` | heuristics, lower bound, MILP and its linear relaxation on one small instance | small instances, Sections 3–4 |
| `scripts/aggregate_small.py` | tables and figures of the experiments on small instances | small instances, Section 5 |
| `scripts/heuristics_small.py` | the heuristics computed again on one small instance, checked against its result | |
| `scripts/compare_small.py` | the heuristics computed again against the optima and bounds of the small instances | |
| `scripts/improve_small.py` | improvement with the exact model on one small instance, from the best heuristic solution | |
| `scripts/compare_improve.py` | the improved solutions against the optima and bounds of the small instances | |
| `scripts/improve_full.py` | improvement with the exact model on a complete dataset, from the cheapest heuristic solution | pilot, Section 3 |
| `scripts/check3d_solutions.py` | three-dimensional check of 20 random bins of each saved solution of a complete dataset, and its summary | pilot, Section 3 |
| `scripts/analyse_pilot.py` | measurements and decision rules of the pilot on the complete datasets, and the adoption of the parallel variant | pilot, Sections 4 and 8 |
| `scripts/improve_jobs.py` | one job of a candidate of the third pilot (local search, then the parallel variant) | third pilot, Sections 2–4 |
| `scripts/write_groups.py` | the groups of the separate jobs, written once for all the jobs of a candidate | third pilot, Section 2 |
| `scripts/merge_jobs.py` | merge of the jobs of a candidate, with the check of the solutions of the whole dataset | third pilot, Sections 2 and 4 |
| `scripts/decide_candidates.py` | decision rule of the third pilot over the four candidates and datasets | third pilot, Section 4 |
| `euler/run_algorithm1.pbs` | array job for Euler (PBS Pro) | |
| `euler/run_heuristics.pbs` | job for `run_heuristics.py` on Euler | |
| `euler/check_variants.pbs` | job for `check_variants.py` on Euler | |
| `euler/make_small_instances.pbs` | job for `make_small_instances.py` on Euler | |
| `euler/run_small.pbs` | array job for `run_small.py` on Euler, one subjob per small instance | |
| `euler/heuristics_small.pbs` | array job for `heuristics_small.py` on Euler, one subjob per small instance | |
| `euler/improve_small.pbs` | array job for `improve_small.py` on Euler, one subjob per small instance | |
| `euler/improve_full.pbs` | job for `improve_full.py` on Euler | |
| `euler/check3d_solutions.pbs` | array job for `check3d_solutions.py` on Euler, one subjob per solution file | |
| `euler/improve_jobs.pbs` | job or array job for `improve_jobs.py` on Euler, one subjob per job of a candidate | |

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
qsub -v DATASET=DS-4 euler/run_heuristics.pbs           # results/DS-4/lambda_DS-4.csv and intervals_DS-4.csv
qsub -v DATASET=DS-4,LENGTHS='results/DS-4/lambda_DS-4_*of*.csv',INTERVALS='results/DS-4/intervals_DS-4_*of*.csv' \
    euler/run_heuristics.pbs                            # the chunk files instead of the merged ones
```

The job saves the thirty-six solutions and, by default (`CHECK3D=0`), leaves the three-dimensional check to
`scripts/check3d_solutions.py`, which checks 20 random bins of each saved solution in a separate job.

The packings behind the upper block lengths were not stored, so the check (`bindim/check3d.py`) finds again, for
each group (s, q) of a bin, a packing of q items of length at most X^+: by the layered construction, by the
guillotine construction, by concatenating two such packings whose lengths add up to at most X^+, by the decision
model of Algorithm 1 for q items, or by the same model for the largest q\* > q with the same X^+ (X^+ is the
smallest λ^+ over q' ≥ q), keeping q of its items. The models have the limits of the computation of the block
lengths (3600 s, 5e7 nonzeros, 8 threads). The groups are placed side by side and the bin is checked by the
validator. No bin is skipped: every sampled bin is reported as checked, not reproduced (no route found a packing
within the limits), inconsistent (a model proves that no packing of length X^+ exists) or invalid, one row per bin
written as soon as it is checked, so a job submitted again goes on from where it stopped.

## Complete datasets: pilot of the improvement

`scripts/improve_full.py` runs the improvement with the exact model on a complete dataset, as specified in the design
of the pilot: from the cheapest of the thirty-six solutions of `run_heuristics.py` (its file must have the recorded
cost and number of bins and pass the independent check), with the prices of the valid bound computed again and
checked against the recorded value, ν₀ = 24,107 doubled at each new round up to 5e7, τ = 60 s and a total time limit
of 4 h. It saves the solution as it was at 1, 2 and 4 h, each checked before it is written, and records every part
(round, size, outcome, solver and build times, bins not examined and their slack after it), the cost at every
replacement, the end of every round and the peak memory. `scripts/analyse_pilot.py` computes the measurements of the
pilot and applies its four decision rules.

With `--workers k` (in the job, `WORKERS=k`), `improve_full.py` runs the parallel variant of Section 8 of the design:
k parts at a time, each solved by a worker process with its own Gurobi environment and `--threads` threads (1 by
default in the job), the bins of the parts in progress held so that no part takes a bin of another, and each
replacement made when its part ends. The run stops at its start if some worker cannot open its environment. Every
part record also holds its worker, the time at which it was sent and the keys of its bins. With one worker the parts
are those of the sequential search. `analyse_pilot.py --compare` takes the records of the sequential search and
decides the adoption of the variant: its cost at T_p must be lower on every dataset where the sequential search did
not satisfy the first rule. For the variant, the fourth rule counts the time of the workers not spent in the solver,
as a share of k T_p.

```bash
qsub -v DATASET=DS-1 euler/improve_full.pbs                        # the same for DS-2, DS-3, DS-4
qsub -v DATASET=DS-1,WHICH=heuristics -J 0-35 euler/check3d_solutions.pbs  # 20 bins of each heuristic solution
qsub -v DATASET=DS-1,WHICH=pilot -J 0-2 euler/check3d_solutions.pbs        # 20 bins of each solution of the pilot
python3 scripts/check3d_solutions.py --summarize --solutions 'results/DS-1/heuristics/solution_DS-1_*.json' \
    --out-dir results/DS-1/heuristics/check3d --out results/DS-1/heuristics/check3d_summary_DS-1.csv
python3 scripts/analyse_pilot.py --pilots 'results/DS-*/pilot/pilot_DS-*.json' --out results/pilot_analysis
qsub -v DATASET=DS-1,WORKERS=8 euler/improve_full.pbs              # second pilot: results/DS-1/pilot_parallel
qsub -v DATASET=DS-1,WHICH=pilot_parallel -J 0-2 euler/check3d_solutions.pbs
python3 scripts/analyse_pilot.py --pilots 'results/DS-*/pilot_parallel/pilot_DS-*.json' \
    --compare 'results/DS-*/pilot/pilot_DS-*.json' --out results/pilot_parallel_analysis
```

The third pilot (document *Separate jobs and a combinatorial local search for the improvement on the complete
datasets*) compares four candidates on the four datasets, all from the cheapest heuristic solution and with the
parallel variant (8 workers of one thread, nu_0 = 21,246, tau = 60 s, T = 4 h): V, the variant alone; A, separate
jobs of N = 20,000 bins; B, the local search for at most 1 h and then the variant; C, separate jobs with the local
search in each. `scripts/write_groups.py` divides the bins of the starting solution into P = ceil(n / N) groups once
(`bindim/jobs.py`: each grown from the bin of largest slack through the bins that share its SKUs), or takes the groups
of the jobs of another candidate (`--from-jobs`); computed in each job, the groups could differ between nodes, since
the prices that order the bins by slack can differ in their last bits. `scripts/improve_jobs.py` improves one group,
read from that file (`--groups-file`, required when P > 1); `scripts/merge_jobs.py` joins the solutions of the P jobs at each checkpoint (Proposition 1 of the design:
their union is a solution), checks them as solutions of the whole dataset and writes the record of the candidate;
`scripts/decide_candidates.py` applies the decision rule: the candidate with the lowest cost at T on every dataset
or, if there is none, the one with the largest mean of R(T)/E(0). On DS-1 (one job of 20,000 bins) A is V and C is
B, and only V and B are run.

```bash
qsub -v DATASET=DS-2,CANDIDATE=V euler/improve_jobs.pbs            # and B; for DS-1 to DS-4
python3 scripts/write_groups.py --data data --dataset DS-2 --lengths results/DS-2/lambda_DS-2.csv \
    --intervals results/DS-2/intervals_DS-2.csv --heuristics-dir results/DS-2/heuristics \
    --out results/DS-2/third/groups_DS-2.json
qsub -v DATASET=DS-2,CANDIDATE=A -J 0-4 euler/improve_jobs.pbs     # and C; -J 0-7 on DS-3, 0-19 on DS-4
python3 scripts/merge_jobs.py --data data --dataset DS-2 --lengths results/DS-2/lambda_DS-2.csv \
    --intervals results/DS-2/intervals_DS-2.csv --heuristics-dir results/DS-2/heuristics \
    --jobs-dir results/DS-2/third/A --out-dir results/DS-2/third/A/merged
qsub -v DATASET=DS-2,WHICH=third/A/merged -J 0-2 euler/check3d_solutions.pbs
python3 scripts/decide_candidates.py --root results --out results/third_analysis
```

## Experiments on small instances

The design is that of the document *The heuristics and the lower bound against the exact model on small instances*.
`scripts/make_small_instances.py` reads the merged files `results/<DS>/lambda_<DS>.csv` and
`results/<DS>/intervals_<DS>.csv` and keeps the eligible SKUs, those whose block lengths are all exact for
q ≤ n̄_s. For the dataset DS-k and the replicate r, it permutes them with `numpy.random.default_rng([k, r])` and
takes the first n SKUs, n = 5, 10, 20, 40, 80, so that the instances of a replicate are nested. Each instance keeps
the rows of its SKUs in the dataset file, the complete catalog of bin types and m = 4, and its exact block lengths
are copied to `results/small/<DS>/instances/`; `manifest_<DS>.json` records the seeds, the SKUs and the checksums.

`scripts/run_small.py` processes one instance: the lower bound, the thirty-six heuristics (the priced rule with
the weights of the bound), the size of the MILP with
|J_t| from the cost of the best heuristic solution, its linear relaxation and the MILP from that solution, with time
limits (3600 s each) and a limit on the nonzeros (5e7, above which the model is not built). Unlike the complete
method, the MILP reports its outcome (`optimal`, `time_limit`, `too_large` or `failure`) with the best solution and
the best bound instead of raising an exception. The final solution is checked against Definition 4.4, up to 20 random
bins of it and of the best heuristic solution are rebuilt in three dimensions with blocks recomputed by Algorithm 1
(whose lengths must equal the stored ones) and validated, and z^LB ≤ z^MILP ≤ z^h and z^LP ≤ z^MILP are checked; a
failed check stops the run without writing a result. The results go to `results/small/<DS>/runs/<name>.json`, with
the final and the starting solutions and the logs of Gurobi; an instance already done is skipped. An instance whose
MILP ends with the outcome `failure` (for example, a license error) can be run again with `FORCE=1`.

```bash
qsub euler/make_small_instances.pbs                                # once, after combine.py
qsub -v DATASET=DS-1 -J 0-49 euler/run_small.pbs                   # the same for DS-2, DS-3, DS-4
qsub -v DATASET=DS-1,INDEX=7,FORCE=1 euler/run_small.pbs           # one instance again
python3 scripts/aggregate_small.py --instances results/small --out results/small/analysis --figures
```

The index i of a subjob selects the size number ⌊i/10⌋ and the replicate (i mod 10) + 1. `aggregate_small.py`
writes one row per instance and per heuristic, Tables A–D of the design (CSV and LaTeX rows), Figures A–B (with
`--figures`, which needs matplotlib) and the list of the instances without results.

After a change of the heuristics, `scripts/heuristics_small.py` runs them again on an instance that already has a
result of `run_small.py`, without solving the model again: it recomputes the lower bound (which must equal the
recorded one), runs the heuristics, validates their solutions, checks that none costs less than z^LB, the bound of
the solver or the optimum, and rebuilds up to 5 random bins of the best solution in three dimensions. The results go
to `results/small/<DS>/heuristics/`. `scripts/compare_small.py` then gives, per heuristic, the gaps to the optimum
(or the interval that contains it) and, per dataset and number of SKUs, the best heuristic before and after.

```bash
qsub -v DATASET=DS-1 -J 0-49 euler/heuristics_small.pbs           # the same for DS-2, DS-3, DS-4
python3 scripts/compare_small.py --instances results/small --out results/small/analysis_new
```

`scripts/improve_small.py` then applies the improvement with the exact model (Algorithm 3 of the document on the
heuristics) to the best solution of `heuristics_small.py`: parts of at most ν nonzeros, each solved by model
(10)–(16) with the upper block lengths from the bins of the part, within τ seconds (default 60) and a total of T
seconds (default 3600). The limit starts at ν₀ = 24,107; when every bin has been examined and time remains, it is
doubled and a new round begins, unless the model of the whole instance is already within the limit (the last part
was then the whole solution) or the limit has reached 5e7 nonzeros. `--nu-factor 1` keeps the limit fixed. Every part and the final solution are checked against Definition 4.4, the final cost
must not be below z^LB, the bound of the solver or the optimum, and up to 5 random bins of the final solution are
rebuilt in three dimensions. The results go to `results/small/<DS>/improve/`, with one record per part (size,
outcome, time, costs); a part whose model fails (none is expected within ν) is recorded with the message of the
solver and leaves its bins as they were. `scripts/compare_improve.py` gives, per dataset and number of SKUs, the
gaps before and after the improvement, how often the final solution is cheaper than or equal to the solution of the
model of the whole instance, and the share of the parts solved to optimality within τ.

```bash
qsub -v DATASET=DS-1 -J 0-49 euler/improve_small.pbs              # the same for DS-2, DS-3, DS-4
python3 scripts/compare_improve.py --instances results/small --out results/small/analysis_improve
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
invalid solutions. The thirty-six heuristics are compared, bin by bin and group by group, with a direct
implementation that scans all open bins and all the pairs of the opening rules in rational arithmetic; the prices are compared with exact rational arithmetic, their admissibility is checked on all patterns,
the largest pattern price with enumeration, and the bound with the optimum and with the linear relaxation of the
pattern formulation. For the improvement with the exact model, the parts are checked against Proposition 3 of the
document on the heuristics (their bins solve the instance of the part, and an optimal solution of it, compared with
dynamic programming, can replace them), the slacks against their definition, the growth of the parts against a
direct implementation, and the search with no size limit against the optimum. For the experiments on small instances, the size of the MILP counted in advance is compared
with the model built, the MILP with and without starting solution with dynamic programming, and the scripts are run
end to end on a tiny dataset whose block lengths are computed by Algorithm 1. The tests use small models, within the
limits of the restricted Gurobi license.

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
