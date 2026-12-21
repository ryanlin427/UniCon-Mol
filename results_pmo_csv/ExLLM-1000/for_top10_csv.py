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
  """
    Standardize PMO task score transformation:
    - Anomaly / timeout codes (>= 50.0, e.g., 999 timeout, 10000 error): convert to 0.0 (preserves oracle call slot)
    - PMO 23 tasks & other maximization tasks: preserve raw value (>= 0)
    """
  if raw_score >= error_threshold or np.isnan(raw_score) or np.isinf(raw_score):
    return 0.0

  return max(0.0, float(raw_score))


def calculate_pmo_official_top_auc(
    scores, max_oracle_calls=100, top_n=10, freq_log=10, finish=True
):
  """Official PMO standard top_auc (no upper score cap; flat-padded with final Top-10 mean when below budget)"""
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
    if smi in ["INVALID", "DUPLICATE", "NAN", "NONE", "","NOT_VALID","duplicate","N/A","NA"] or pd.isna(sc):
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


def parse_filename(filename, method_name):
  """
    Parse filename: supports results_{method}_{task}_{round}.csv and raw generation_results filenames.
    Returns: (round_col, pure_task_name, display_row_name)
    """
  basename = os.path.basename(filename)

  # Format 1: results_{method_name}_{task}_{round}.csv
  p1 = rf"^results_{re.escape(method_name)}_(.+?)(?:_current)?_(\d+)(?:\.csv)?$"
  m1 = re.match(p1, basename, flags=re.IGNORECASE)
  if m1:
    raw_task, round_num = m1.groups()
    pure_task = re.sub(r"^method_", "", raw_task, flags=re.IGNORECASE)
    return f"Round{round_num}", pure_task, f"{method_name}_{pure_task}"

  # Format 2: Fallback generic results_(.+?)_{task}_{round}.csv
  p2 = r"^results_(.+?)_(.+?)(?:_current)?_(\d+)(?:\.csv)?$"
  m2 = re.match(p2, basename, flags=re.IGNORECASE)
  if m2:
    _, raw_task, round_num = m2.groups()
    pure_task = re.sub(r"^method_", "", raw_task, flags=re.IGNORECASE)
    return f"Round{round_num}", pure_task, f"{method_name}_{pure_task}"

  # Format 3: Raw unrenamed generation_results_None_{task}_{round}_...csv
  p3 = r"^generation_results_[^_]+_(.+?)(?:_current)?_(\d+)_.*(?:\.csv)?$"
  m3 = re.match(p3, basename, flags=re.IGNORECASE)
  if m3:
    raw_task, round_num = m3.groups()
    pure_task = re.sub(r"^method_", "", raw_task, flags=re.IGNORECASE)
    return f"Round{round_num}", pure_task, f"{method_name}_{pure_task}"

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


def process_method_folder(
    folder_path,
    method_label,
    budgets=(100, 200, 300, 400, 500),
    attempt_multiplier=2.0,
    output_dir="all_summaries",
):
  budgets = list(budgets)
  records = []
  file_list = sorted(glob.glob(os.path.join(folder_path, "*.csv")))

  for file_path in file_list:
    round_col, pure_task, display_name = parse_filename(file_path, method_label)
    if not round_col:
      continue

    df = pd.read_csv(file_path, keep_default_na=False)
    smiles_col, score_col = get_smiles_and_score_cols(df)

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
          "pure_task": pure_task,
          "display_name": display_name,
          "round": round_col,
          "budget": budget,
          "auc": auc_val,
      })

  result_df = pd.DataFrame(records)
  if result_df.empty:
    print(f"[Warning] Folder {folder_path} produced no valid data.")
    return

  result_df = result_df.drop_duplicates(
      subset=["display_name", "round", "budget"], keep="first"
  )

  pivot_df = result_df.pivot_table(
      index="display_name",
      columns=["round", "budget"],
      values="auc",
      aggfunc="first",
  )

  rounds_sorted = sorted(
      result_df["round"].unique(),
      key=lambda x: int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else 0,
  )

  # Ordering: sort PMO 23 tasks in official order first, followed by other tasks alphabetically
  pmo_ordered_names = [f"{method_label}_{t}" for t in PMO_23_TASKS_ORDER]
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

  # Compute bottom SUM row only when the folder contains PMO tasks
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

  output_df.index.name = method_label
  out_path = os.path.join(output_dir, f"top10_auc_summary_{method_label}.csv")
  output_df.to_csv(out_path)
  print(f"[Done] {method_label}: Summary table exported -> {out_path}")


if __name__ == "__main__":
  base_dir = "."
  output_dir = "all_summaries"
  os.makedirs(output_dir, exist_ok=True)

  budgets_list = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
  ATTEMPT_MULTIPLIER = 2.0

  method_folders = sorted([
      d
      for d in glob.glob(os.path.join(base_dir, "results_*_csv"))
      if os.path.isdir(d)
  ])

  for folder in method_folders:
    folder_name = os.path.basename(folder)
    m = re.match(r"^results_(.+?)_csv$", folder_name)
    method_name = m.group(1) if m else folder_name

    process_method_folder(
        folder_path=folder,
        method_label=method_name,
        budgets=budgets_list,
        attempt_multiplier=ATTEMPT_MULTIPLIER,
        output_dir=output_dir,
    )
