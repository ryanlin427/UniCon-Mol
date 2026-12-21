# Expert-Count Ablation Guide

This folder contains the zero-shot multi-expert ablation pipeline, raw outputs, and summary reports (folder and script names include `zeroshot` because these expert ablations are run under a zero-shot setting to prevent interference from other factors).

## Folder & File Overview

* `main_python_expert1.py` & `expert_consensus_1.py`: Stage 1 entry script and consensus module.
  * Outputs reports such as `Celecoxib_expert_reports_20_1.csv` and split sub-task reports (`deco_hop_expert_reports_20_1..4.csv`, `ranolazine_mpo_expert_reports_20_1..4.csv`, `qed_expert_reports_20_1.csv`).(`deco_hop` and `ranolazine_mpo` consist of four subtasks, resulting in four corresponding sub-files).
* `main_python_expert2.py` & `expert_consensus_2.py`: Stage 2 entry script and consensus module.
  * Consumes Stage 1 reports per task and produces per-expert-count files (e.g., `celecoxib_rediscovery_{one,three,five,ten,twenty}_expert.csv`).
* `llm_client.py`, `property_auditor.py`: Shared LLM client and RDKit property helpers used across Stage 1 and Stage 2.
* `test_pure_LLM_for_ablation_expert_num3.py`: Stage 3 standalone LLM script.
  * Takes Stage 2 CSVs and runs 5 repeats × 100 generations per task/setting, writing generated molecules and scores to `results_zeroshot_expert_csv/` (e.g., `results_zeroshot_five_expert_ranolazine_mpo_2.csv`, `results_zeroshot_one_expert_celecoxib_rediscovery_1.csv`).
* `sort_expert_LLM_for_top10auc.py`: Computes Top 10 AUC from `results_zeroshot_expert_csv/` and writes summaries to `zeroshot_expert_summaries/` (e.g., `top10_auc_summary_zeroshot_{one,three,five,ten,twenty}_expert_T0.5.csv`).
* `1_four_tasks_expert_report/`, `2_*_summary/`: Task-level expert reports and summaries.
* `expert_csv.xlsx` (shown as `expert_csv` in Explorer): Reference spreadsheet for expert results.

## Pipeline Order

1. **Stage 1**: Run `main_python_expert1.py` (calling `expert_consensus_1.py`) to generate per-task and split sub-task (`_1`–`_4`) expert reports.
2. **Stage 2**: Run `main_python_expert2.py` (calling `expert_consensus_2.py`, sharing `llm_client.py` and `property_auditor.py`) to produce per-expert-count CSVs (`one`, `three`, `five`, `ten`, `twenty`).
3. **Stage 3**: Run `test_pure_LLM_for_ablation_expert_num3.py` on Stage 2 CSVs (5 runs × 100 generations) to populate `results_zeroshot_expert_csv/`.
4. **Aggregation**: Run `sort_expert_LLM_for_top10auc.py` to compute Top 10 AUC summaries under `zeroshot_expert_summaries/` (`T0.5` indicates temperature 0.5).