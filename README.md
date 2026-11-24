# Dimensional Decomposition and Column Generation for Bin Dimensioning in E-Commerce Fulfillment Centers

Code and datasets for the paper:

> **Dimensional Decomposition and Column Generation for Bin Dimensioning in E-Commerce Fulfillment Centers**  
> Gabriel González, Mariá C. V. Nascimento  
> Instituto Tecnológico de Aeronáutica (ITA), Brazil  
> arXiv: [2609.16272](https://arxiv.org/abs/2609.16272)

> **Citation required:** any use of the datasets or the code in this repository requires citing the paper above (see [Citation](#citation)).

---

## Overview

This repository contains the full implementation of the BFD + Column Generation + Restricted IP pipeline for optimising bin dimensions in e-commerce warehouses, together with the four synthetic datasets used in the paper.

The pipeline proceeds in four stages:

```
Data preparation  →  BFD heuristic  →  Column Generation  →  Restricted IP
```

Scalability experiments (Table 6–7 and Figures in the paper) are run through a dedicated script that automates the full pipeline across multiple instance sizes and seeds.

A standalone full-MILP script (`build_model.py`) is also included for benchmarking on small instances; it is not part of the CG + Restricted IP pipeline and is not imported by any other script.

---

## Requirements

- Python 3.12
- [Gurobi](https://www.gurobi.com/) 12.0 (academic or commercial licence required)
- Python packages: `pandas`, `numpy`, `pyarrow`, `gurobipy`

Install Python dependencies:

```bash
pip install pandas numpy pyarrow gurobipy
```

---

## Repository structure

```
bin-packing-1d/
├── code/
│   ├── adding_blocks.py          # Stage 1a: aggregate SKU orders into blocks
│   ├── create_configurations.py  # Stage 1b: enumerate feasible bin configurations
│   ├── save_preprocessed_data.py # Stage 1c: save preprocessed data as Parquet + SQLite
│   ├── bfd_heuristic.py          # Stage 2: Best-Fit-Decreasing heuristic
│   ├── column_generation.py      # Stage 3: Column Generation (LP relaxation)
│   ├── restricted_ip.py          # Stage 4: Restricted Integer Program
│   ├── run_scalability.py        # Scalability experiments (all stages)
│   ├── create_tables.py          # Generate tables and figures for the paper
│   └── build_model.py            # Standalone full-MILP model (not used by the CG+RIP pipeline)
├── data/
│   ├── DS-1_skus.csv             # Dataset 1 (1,556 SKUs)
│   ├── DS-2_skus.csv             # Dataset 2 (94,556 SKUs)
│   ├── DS-3_skus.csv             # Dataset 3 (503,931 SKUs)
│   ├── DS-4_skus.csv             # Dataset 4 (1,520,442 SKUs)
│   └── LICENSE                   # CC BY 4.0 (applies to the data)
├── final_data/                   # Preprocessed Parquet files (generated)
├── results/                      # Outputs (generated)
├── CITATION.cff                  # Citation metadata
├── LICENSE                       # MIT (applies to the code)
└── README.md
```

---

## Datasets

The four datasets are synthetic instances generated from proprietary real-world data of an e-commerce company. The generation process preserves the main statistical characteristics relevant to the bin dimensioning problem (item dimensions, SKU demand levels, per-bin quantity limits, rotatability rates and overall instance scale) without disclosing sensitive operational information. SKU identifiers do not correspond to those of the original database.

Each `DS-X_skus.csv` file contains one row per SKU with dimensions (length, width, height in cm) and demand.

| Dataset | SKUs      |
|---------|-----------|
| DS-1    | 1,556     |
| DS-2    | 94,556    |
| DS-3    | 503,931   |
| DS-4    | 1,520,442 |

Any use of the datasets requires citing the paper (see [Citation](#citation)).

---

## Reproducing the paper results

### Step 1 — Data preparation

Run once per dataset. Generates `data/DS-X_blocks.csv`, `data/DS-X_configurations.csv`, and `final_data/DS-X/*.parquet`.

```bash
cd code

for ds in DS-1 DS-2 DS-3 DS-4; do
    python adding_blocks.py ../data/${ds}_skus.csv
    python create_configurations.py ../data/${ds}_blocks.csv
    python save_preprocessed_data.py ${ds}
done
```

> **Note:** The `.db` files produced by `save_preprocessed_data.py` can be safely deleted after this step to save disk space. Only the three `.parquet` files (`_blocks.parquet`, `_bin_types.parquet`, `_X_optimal.parquet`) are needed downstream.

### Step 2 — Scalability experiments

Runs BFD + CG + RIP for every instance size and seed defined in the paper, writing results to `results/scalability_results_{DS-X}.csv`.

```bash
python run_scalability.py --datasets DS-1 DS-2 DS-3 DS-4
```

**CLI options:**

| Option | Description | Default |
|--------|-------------|---------|
| `--datasets` | Datasets to run (`DS-1` … `DS-4`) | all |
| `--sizes` | Instance sizes (number of SKUs) | all |
| `--seeds` | Random seeds | all |

Example — run only DS-1, sizes 50 and 100, seeds 0 and 1:

```bash
python run_scalability.py --datasets DS-1 --sizes 50 100 --seeds 0 1
```

The script **resumes automatically** from the last completed row if interrupted: simply re-run the same command.

> **On HPC clusters (PBS/Torque):** make sure the Gurobi licence environment variable is exported in your job script:
> ```bash
> export GRB_LICENSE_FILE=/path/to/gurobi.lic
> ```

### Step 3 — Generate tables and figures

Once all scalability CSVs are available, run:

```bash
python create_tables.py
```

This produces the `.tex` tables and `.pdf` figures referenced in the paper, written next to the script in `code/` (see the script header to relocate the output directory).

---

## Running individual pipeline stages

### BFD heuristic

```bash
python bfd_heuristic.py DS-1
python bfd_heuristic.py DS-1 --m 4 --theta 0.05
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--m` | Maximum number of distinct SKUs per bin | 4 |
| `--theta` | Bin-closing threshold (fraction of `L_t` below which a bin's residual triggers closing) | 0.05 |

The fit criterion (minimising residual X-length after insertion) is fixed and not configurable via CLI.

Outputs: `results/DS-X/DS-X_bfd_solution.csv`, `_bfd_bins.csv`, `_bfd_report.txt`

### Column Generation

```bash
python column_generation.py DS-1
python column_generation.py DS-1 --m 4 --init bfd --max_iter 5000
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--m` | Maximum number of distinct SKUs per bin | 4 |
| `--max_skus` | Limit to N SKUs | None |
| `--skus` | Comma-separated specific SKU list (overrides `--max_skus`) | None |
| `--pricing` | Pricing strategy (currently only `per_type` is implemented) | `per_type` |
| `--init` | Initialisation strategy: `bfd` or `singleton` | `bfd` |
| `--verbose` | Verbosity level (0, 1, or 2) | 1 |
| `--sp_time` | Time limit per pricing subproblem (s) | 60.0 |
| `--max_iter` | Maximum CG iterations | 5000 |
| `--sp_max_blocks` | Top-K blocks per pricing subproblem (0 = no limit) | 0 |
| `--log_interval` | Logging interval, in iterations | 5 |

Outputs: `results/DS-X/DS-X_cg_solution.csv`, `_cg_summary.csv`, `_cg_duals.csv`

### Restricted Integer Program

Requires Column Generation to have been run first (reads `DS-X_cg_solution.csv`).

```bash
python restricted_ip.py DS-1
python restricted_ip.py DS-1 --time_limit 7200 --mip_gap 0.001
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--time_limit` | Gurobi time limit (s) | 3600.0 |
| `--mip_gap` | MIP optimality gap | 0.001 |

Outputs: `results/DS-X/DS-X_rip_solution.csv`, `_rip_summary.csv`

---

## Computational environment

All experiments in the paper were run on the [CeMEAI/ICMC-USP Euler cluster](http://euler.cemeai.icmc.usp.br) using:

- CPU: Intel Xeon E5-2650 v2 @ 2.60 GHz
- Python 3.12.8
- Gurobi 12.0.3

---

## Citation

If you use the datasets or the code in this repository, you must cite the following paper:

> González, G., Nascimento, M. C. V. (2026). Dimensional Decomposition and Column Generation for Bin Dimensioning in E-Commerce Fulfillment Centers. arXiv:2609.16272. https://arxiv.org/abs/2609.16272

```bibtex
@article{gonzalez2026bin,
  title   = {Dimensional Decomposition and Column Generation for Bin
             Dimensioning in E-Commerce Fulfillment Centers},
  author  = {Gonz{\'a}lez, Gabriel and Nascimento, Mari{\'a} C. V.},
  year    = {2026},
  journal = {arXiv preprint arXiv:2609.16272},
  url     = {https://arxiv.org/abs/2609.16272}
}
```

---

## Licence

- Code (`code/`): MIT. See [`LICENSE`](LICENSE).
- Data (`data/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [`data/LICENSE`](data/LICENSE). Any use of the datasets requires citing the paper above.
