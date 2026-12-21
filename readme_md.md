# UniCon-Mol: Harnessing Multi-Agent LLM Consensus and Adaptive Exploration for Low-Data Molecular Design

Official implementation of **UniCon-Mol**, a three-phase LLM-driven *de novo* molecular design framework combining unified task normalization, multi-agent expert consensus, and adaptive exploration–exploitation with BRICS fragment feedback and automated validity/duplication repair.

---

## Repository Structure

```text
my_method/
├── main_code/                          # Core UniCon-Mol implementation
│   ├── tartarus/                       # Bundled Tartarus benchmark package (data/, docking_structures/, modules) from tartarus paper
│   ├── main_python.py                  # Main CLI entry point & evolution loop
│   ├── llm_client.py                   # Unified OpenAI / OpenRouter router, key rotation & token tracking
│   ├── benchmark_evaluator.py          # Benchmark evaluator & gateway (PMO/TDC, Tartarus, GuacaMol)
│   ├── expert_consensus.py             # Multi-expert analysis & consensus synthesis pipeline
│   ├── task_constraints.py             # Task constraint auditing & BRICS fragment tracking
│   └── property_auditor.py             # Property/descriptor auditing & RDKit helpers
├── results_ablation/                   # Ablation studies
│   ├── ablation_LLM/                   # LLM backbone comparison & zero-shot baselines
│   ├── gradually_ablation_wo/          # Progressive component removal ablation
│   └── zeroshot_shorthint/             # Zero-shot & short-hint baselines
├── results_adjust_parameter/           # Hyperparameter & component tuning
│   ├── duplicate/                      # Invalid / duplicate handling analysis
│   ├── elite_fragment_parameter/       # Elite and fragment parameter tuning
│   └── expert/                         # Expert-count sampling ablation (1, 3, 5, 10, 20 experts)
├── results_pmo_csv/                    # PMO benchmark results, baselines & token logs
├── results_tartarus/                   # Tartarus benchmark results & summary scripts
├── results_three_method_t_test/        # Statistical significance (t-test) analysis
├── results_validity_uniqueness/        # Validity & uniqueness evaluation summaries
├── environment.yml                     # Conda environment specification (incl. Tartarus & xTB deps)
├── .gitignore                          # Git ignore rules
├── LICENSE                             # MIT License
└── README.md
```

---

## Architecture Overview

1. **Unified Task Normalization (`task_constraints.py`, `property_auditor.py`)**: Parses benchmark source code/descriptions into structured `hard_constrain` and `soft_constrain` templates while auditing molecular properties and SAscore.
2. **Multi-Agent Expert Consensus (`expert_consensus.py`)**: Runs parallel expert analysis (configurable `num_experts` = 1, 3, 5, 10, 20) to synthesize a strategic optimization map.
3. **Adaptive Exploration–Exploitation (`main_python.py`, `llm_client.py`)**: Alternates between high-temperature exploration and BRICS/elite-guided exploitation, with automated `INVALID` / `DUPLICATE` repair loops and multi-key OpenAI/OpenRouter quota rotation.
4. **Unified Benchmark Evaluation (`benchmark_evaluator.py`)**: Dispatches candidate molecules to PMO/TDC, GuacaMol, and Tartarus oracles and logs results as `.csv`.

---

## Installation

### 1. Create and Activate the Conda Environment

```bash
conda env create -f environment.yml
conda activate unicon-mol
```

### 2. `xTB` (v6.3.3) Setup for Tartarus Tasks

`xtb=6.3.3` and `xtb-python=20.2` are included in `environment.yml` (Conda installation). Alternatively, you can download and install `xTB` from the official [grimme-lab/xtb repository](https://github.com/grimme-lab/xtb) / [v6.3.3 releases](https://github.com/grimme-lab/xtb/releases/tag/v6.3.3) and add its `bin` directory to your `PATH` (no repository-root `xtb-6.3.3/` folder is required):

```bash
which xtb
# If using an external binary installation:
export PATH="/path/to/xtb/bin:$PATH"
```

### 3. Bundled Tartarus & Oracle Note

* **Tartarus**: The `tartarus/` package (including `data/`, `docking_structures/`, and Python modules) is already bundled inside `main_code/tartarus/`. You do **not** need to clone or install Tartarus separately—installing the dependencies in `environment.yml` (`pyscf`, `morfeus-ml`, `crest`, `openbabel`, `polanyi`, etc.) is sufficient.
* **PyTDC Oracles**: Pre-trained oracle files for tasks such as `drd2`, `gsk3b`, and `jnk3` are automatically downloaded by `PyTDC` upon first execution.

---

## Core Framework (`main_code/`)

| File / Folder | Description |
| ----- | ----- |
| `tartarus/` | Bundled Tartarus benchmark modules and structural data used directly by `benchmark_evaluator.py`. |
| `main_python.py` | Main CLI entry point orchestrating task parsing, multi-key quota management, evolutionary loop, and result/token CSV logging. |
| `llm_client.py` | Unified LLM API client supporting **OpenAI** and **OpenRouter** endpoints, structured Pydantic parsing, key rotation, and token counting. |
| `benchmark_evaluator.py` | Evaluation gateway routing benchmark calls across **TDC/PMO**, **Tartarus**, and **GuacaMol**. |
| `expert_consensus.py` | Multi-expert analysis and consensus synthesis pipeline. |
| `task_constraints.py` | Task constraint extraction (`MolecularAuditOracle`) and BRICS fragment tracking (`FragmentMetalogician`). |
| `property_auditor.py` | Property/descriptor auditing and RDKit utilities. |

---

## Usage (Running via PBS Job Script)

In HPC/PBS environments, API keys and task arguments are passed directly through the job script to `main_code/main_python.py`.

### CLI Arguments for `main_python.py`

| Argument | Description | Default |
| ----- | ----- | ----- |
| `--api_key` | One or more API keys (`nargs='+'`, supports mixing OpenAI and OpenRouter keys). | *Required* |
| `--my_tasks` | One or more benchmark task names (`nargs='+'`, e.g., `deco_hop`, `celecoxib_rediscovery`, `qed`, `ranolazine_mpo`). | *Required* |
| `--optimize_way` | Optimization direction: `maximum` or `minimum`. | *Required* |
| `--max_gen` | Total number of generations per task. | `500` |
| `--token_limit_per_key` | Token consumption limit per API key (`nargs='+'`). | `[500000]` |
| `--audit_model` | Model used for Stage 1 task/constraint parsing. | `gpt-4.1` |
| `--evo_model` | Model used for Stage 2 & 3 expert consensus and evolution. | `gpt-4.1-mini` |
| `--audit_in_price` / `--audit_out_price` | Input/output cost for audit model (`$/1M` tokens). | `2.00` / `8.00` |
| `--evo_in_price` / `--evo_out_price` | Input/output cost for evolution model (`$/1M` tokens). | `0.40` / `1.60` |
| `--number_to_record` | Run index/indices to record (`nargs='+'`). | `[0]` |

### Example PBS Job Script (`run_unicon_mol.pbs`)

```bash
#!/usr/bin/bash
#PBS -l select=1:ncpus=1:mpiprocs=1:ompthreads=1
#PBS -q workq
#PBS -j oe

START_TIME=$(date +%s)
echo "=== Job started at: $(date) ==="

# Move to main_code/
cd /path/to/my_method/main_code

# Activate Conda environment
source /path/to/conda/etc/profile.d/conda.sh
conda activate unicon-mol

# Ensure Conda / external xTB binaries and libraries are on PATH
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

# OpenBabel data directory (matches environment.yml openbabel=3.1.1, with 3.1.0 fallback)
for babel_dir in "$CONDA_PREFIX/share/openbabel/3.1.1" "$CONDA_PREFIX/share/openbabel/3.1.0"; do
    if [ -d "$babel_dir" ]; then
        export BABEL_DATADIR="$babel_dir"
        break
    fi
done

# Locale & multi-threading settings
export LC_ALL=C
export LC_NUMERIC=C
export LANG=C
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XTB_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="."

# Pass one or more API keys via CLI arguments (NEVER commit real keys)
API_KEY_1="YOUR_OPENAI_API_KEY"
API_KEY_2="YOUR_OPENROUTER_OR_BACKUP_API_KEY"

python main_python.py \
  --api_key "$API_KEY_1" "$API_KEY_2" \
  --my_tasks deco_hop \
  --optimize_way maximum \
  --max_gen 100 \
  --token_limit_per_key 2498000 \
  --audit_model gpt-4.1 \
  --evo_model gpt-4.1-mini \
  --audit_in_price 2.00 \
  --audit_out_price 8.00 \
  --evo_in_price 0.40 \
  --evo_out_price 1.60 \
  --number_to_record 1 2 3 4 5

END_TIME=$(date +%s)
ELAPSED_TIME=$((END_TIME - START_TIME))
echo "=== Job finished at: $(date) ==="
echo "=== Total elapsed time: ${ELAPSED_TIME}s ==="
```

Submit the job with:

```bash
qsub run_unicon_mol.pbs
```

---

### Third-Party Code & Data Attribution

* **Bundled `tartarus/`**: The `main_code/tartarus/` directory (including `data/`, `docking_structures/`, and upstream modules) originates from the Tartarus benchmark/paper rather than our original implementation; keep upstream license and citation terms in mind.
* **Reference data (ZINC)**: ZINC reference files (and any canonical SMILES cache) are kept for novelty evaluation under `results_validity_uniqueness/`, originating from the ZINC 250K reference set used in PMO/Mol-Opt benchmarks.
* **PMO baseline CSVs**: All baseline molecular CSVs for PMO tasks were generated locally by us.
* **Tartarus baseline CSVs**: Most baseline molecular CSVs for Tartarus tasks come from the reference data released with the Tartarus paper; the **only** exception is `JANUS` on `pcdtbt`, which we ran locally because the Tartarus paper did not provide baseline data for that pair.

---

## Security Notes

* **Never commit real API keys** inside `.pbs` scripts, `.py` files, or `.env` files to GitHub.
* Verify that the shell variable names assigned in your job script match the `$VAR` referenced in `--api_key`.

---

## Ablation Studies

All ablation scripts and outputs are organized under `results_ablation/` and `results_adjust_parameter/`:

* **Expert Consensus Scaling**: Sampling ablations across `1, 3, 5, 10, 20` experts (`results_zeroshot_expert_csv/` and `zeroshot_expert_summaries/`, saved as `.csv`).
* **Gradual Component Removal**: Step-by-step removal of template constraints, expert consensus, elite pool, BRICS fragments, and duplicate-repair mechanisms.
* **Model & Prompt Baselines**: Comparisons across LLM backbones and zero-shot baselines.

---

## Citation

If you find this repository useful in your research, please cite:

```bibtex
@article{lin2026uniconmol,
  title   = {Harnessing Multi-Agent LLM Consensus and Adaptive Exploration for Low-Data Molecular Design},
  author  = {Lin, Hong-Ying and Li, Yi-Pei},
  year    = {2026},
  note    = {Manuscript in preparation}
}
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.