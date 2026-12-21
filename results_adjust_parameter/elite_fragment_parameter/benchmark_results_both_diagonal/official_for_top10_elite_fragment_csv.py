import glob
import os
import re
import numpy as np
import pandas as pd

PMO_23_TASKS_ORDER = [
    "qed",
    "jnk3",
    "drd2",
    "gsk3b",
    "mestranol_similarity",
    "albuterol_similarity",
    "thiothixene_rediscovery",
    "celecoxib_rediscovery",
    "troglitazone_rediscovery",
    "perindopril_mpo",
    "ranolazine_mpo",
    "sitagliptin_mpo",
    "amlodipine_mpo",
    "fexofenadine_mpo",
    "osimertinib_mpo",
    "zaleplon_mpo",
    "median1",
    "median2",
    "isomers_c7h8n2o2",
    "isomers_c9h10n2o2pf2cl",
    "deco_hop",
    "scaffold_hop",
    "valsartan_smarts",
]


def transform_score_for_auc(raw_score, pure_task_name, error_threshold=50.0):
  if raw_score >= error_threshold or np.isnan(raw_score) or np.isinf(raw_score):
    return 0.0

  return max(0.0, float(raw_score))


def calculate_pmo_official_top_auc(
    scores, max_oracle_calls=100, top_n=10, freq_log=10, finish=True
):
  scores = list(scores)
  n_valid = len(scores)
  if n_valid == 0:
    return 0.0

  if n_valid > max_oracle_calls:
    scores = scores[:max_oracle_calls]
    n_valid = max_oracle_calls

  total_sum = 0.0
  prev = 0.0
  called = 0

  for idx in range(freq_log, n_valid, freq_log):
    temp_scores = scores[:idx]
    top_scores = sorted(temp_scores, reverse=True)[:top_n]
    top_n_now = float(np.mean(top_scores))
    total_sum += freq_log * (top_n_now + prev) / 2.0
    prev = top_n_now
    called = idx

  top_scores = sorted(scores, reverse=True)[:top_n]
  top_n_now = float(np.mean(top_scores))
  total_sum += (n_valid - called) * (top_n_now + prev) / 2.0

  if finish and n_valid < max_oracle_calls:
    total_sum += (max_oracle_calls - n_valid) * top_n_now

  return float(total_sum / float(max_oracle_calls))


def evaluate_file_with_cap(
    df,
    smiles_col,
    score_col,
    pure_task_name,
    target_oracle_budget,
    attempt_multiplier=2.0,
):
  max_attempts = (
      int(target_oracle_budget * attempt_multiplier)
      if attempt_multiplier
      else len(df)
  )
  sub_df = df.iloc[:max_attempts]

  smiles_series = sub_df[smiles_col].astype(str).str.strip().str.upper()
  scores_series = pd.to_numeric(sub_df[score_col], errors="coerce")

  reward_scores = []
  for smi, sc in zip(smiles_series, scores_series):
    if smi in ["INVALID", "DUPLICATE", "NAN", "NONE", ""] or pd.isna(sc):
      continue
    reward_val = transform_score_for_auc(float(sc), pure_task_name)
    reward_scores.append(reward_val)
    if len(reward_scores) >= target_oracle_budget:
      break

  return calculate_pmo_official_top_auc(
      reward_scores,
      max_oracle_calls=target_oracle_budget,
      top_n=10,
      freq_log=1,
      finish=True,
  )


def parse_hyperparam_filename(filename):
  """
    Accurately parse variant name, task name, and round number from filename:
    Example: results_1_1_elite_1_frag_1_ranolazine_mpo_3.csv
      -> method_variant = "1_1_elite_1_frag_1"
      -> round_col      = "Round3"
      -> pure_task      = "ranolazine_mpo"
    """
  basename = os.path.basename(filename)
  all_known_tasks = sorted(PMO_23_TASKS_ORDER, key=len, reverse=True)

  for task in all_known_tasks:
    p = rf"^results_(.+?)_({re.escape(task)})(?:_current)?_(\d+)(?:\.csv)?$"
    m = re.match(p, basename, flags=re.IGNORECASE)
    if m:
      method_variant, matched_task, round_num = m.groups()
      pure_task = next(
          (t for t in all_known_tasks if t.lower() == matched_task.lower()),
          matched_task.lower(),
      )
      return method_variant, f"Round{round_num}", pure_task

  return None, None, None


def get_smiles_and_score_cols(df):
  col_lower_map = {str(c).strip().lower(): c for c in df.columns}
  smiles_col = col_lower_map.get("smiles")
  score_col = col_lower_map.get("score")
  if smiles_col is None or score_col is None:
    if len(df.columns) >= 3:
      smiles_col = smiles_col or df.columns[1]
      score_col = score_col or df.columns[2]
    else:
      smiles_col = smiles_col or df.columns[0]
      score_col = score_col or df.columns[1]
  return smiles_col, score_col


def export_summary_for_variant(
    variant_df, method_variant, budgets, output_dir
):
  variant_df = variant_df.drop_duplicates(
      subset=["display_name", "round", "budget"], keep="first"
  )

  pivot_df = variant_df.pivot_table(
      index="display_name",
      columns=["round", "budget"],
      values="auc",
      aggfunc="first",
  )

  rounds_sorted = sorted(
      variant_df["round"].unique(),
      key=lambda x: int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else 0,
  )

  pmo_ordered_names = [f"{method_variant}_{t}" for t in PMO_23_TASKS_ORDER]
  existing_pmo = [n for n in pmo_ordered_names if n in pivot_df.index]
  other_tasks = sorted([n for n in pivot_df.index if n not in pmo_ordered_names])
  pivot_df = pivot_df.reindex(
      index=existing_pmo + other_tasks,
      columns=pd.MultiIndex.from_product([rounds_sorted, budgets]),
  )

  avg_df = pd.DataFrame(index=pivot_df.index)
  std_df = pd.DataFrame(index=pivot_df.index)

  for b in budgets:
    b_cols = [(r, b) for r in rounds_sorted]
    avg_df[("Average", b)] = pivot_df[b_cols].mean(axis=1)
    std_df[("std", b)] = pivot_df[b_cols].std(axis=1, ddof=1)

  avg_df.columns = pd.MultiIndex.from_tuples(avg_df.columns)
  std_df.columns = pd.MultiIndex.from_tuples(std_df.columns)
  final_df = pd.concat([pivot_df, avg_df, std_df], axis=1)

  if existing_pmo:
    pmo_sub = final_df.loc[existing_pmo]
    sum_row = {}
    for r in rounds_sorted:
      for b in budgets:
        sum_row[(r, b)] = pmo_sub[(r, b)].sum()
    for b in budgets:
      sum_row[("Average", b)] = pmo_sub[("Average", b)].sum()
      round_sums = [sum_row[(r, b)] for r in rounds_sorted]
      sum_row[("std", b)] = (
          float(np.std(round_sums, ddof=1)) if len(round_sums) > 1 else 0.0
      )

    blank_row = pd.DataFrame(
        [[np.nan] * len(final_df.columns)], index=[""], columns=final_df.columns
    )
    sum_df = pd.DataFrame(
        [sum_row], index=["PMO_SUM"], columns=final_df.columns
    )
    output_df = pd.concat([final_df, blank_row, sum_df], axis=0)
  else:
    output_df = final_df

  output_df.index.name = method_variant
  out_path = os.path.join(output_dir, f"top10_auc_summary_{method_variant}.csv")
  output_df.to_csv(out_path)
  print(f"[Done] {method_variant}: Summary table exported -> {out_path}")


def process_all_hyperparam_files(
    input_dir=".",
    budgets=(100, 200, 300, 400, 500),
    attempt_multiplier=2.0,
    output_dir="hyperparam_summaries",
):
  budgets = list(budgets)
  os.makedirs(output_dir, exist_ok=True)
  records = []

  # Search all .csv files in both current directory and one level of subdirectories
  file_list = sorted(
      glob.glob(os.path.join(input_dir, "*.csv"))
      + glob.glob(os.path.join(input_dir, "*", "*.csv"))
  )

  for file_path in file_list:
    method_variant, round_col, pure_task = parse_hyperparam_filename(file_path)
    if not round_col:
      continue

    df = pd.read_csv(file_path, keep_default_na=False)
    smiles_col, score_col = get_smiles_and_score_cols(df)
    display_name = f"{method_variant}_{pure_task}"

    for budget in budgets:
      auc_val = evaluate_file_with_cap(
          df,
          smiles_col,
          score_col,
          pure_task_name=pure_task,
          target_oracle_budget=budget,
          attempt_multiplier=attempt_multiplier,
      )
      records.append({
          "method_variant": method_variant,
          "display_name": display_name,
          "round": round_col,
          "budget": budget,
          "auc": auc_val,
      })

  all_df = pd.DataFrame(records)
  if all_df.empty:
    print(f"[Warning] No matching CSV files found in {input_dir}.")
    return

  for variant_name, group_df in all_df.groupby("method_variant", sort=True):
    export_summary_for_variant(group_df, variant_name, budgets, output_dir)


if __name__ == "__main__":
  process_all_hyperparam_files(
      input_dir=".",
      budgets=[100],
      attempt_multiplier=2.0,
      output_dir="hyperparam_summaries",
  )
