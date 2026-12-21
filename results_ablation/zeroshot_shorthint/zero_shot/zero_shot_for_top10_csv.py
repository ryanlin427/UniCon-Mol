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


def evaluate_zeroshot_shuffled_with_cap(
    sub_df,
    pure_task_name,
    target_oracle_budget,
    attempt_multiplier=2.0,
    n_shuffles=50,
    random_seed=42,
):
  max_attempts = (
      int(target_oracle_budget * attempt_multiplier)
      if attempt_multiplier
      else len(sub_df)
  )
  capped_df = sub_df.iloc[:max_attempts]

  smiles_col, score_col = get_smiles_and_score_cols(capped_df)
  smiles_series = capped_df[smiles_col].astype(str).str.strip().str.upper()
  scores_series = pd.to_numeric(capped_df[score_col], errors="coerce")

  valid_scores = []
  for smi, sc in zip(smiles_series, scores_series):
    if smi in ["INVALID", "DUPLICATE", "NAN", "NONE", "","NOT_VALID","duplicate","N/A","NA"] or pd.isna(sc):
      continue
    reward_val = transform_score_for_auc(float(sc), pure_task_name)
    valid_scores.append(reward_val)
    if len(valid_scores) >= target_oracle_budget:
      break

  if len(valid_scores) == 0:
    return np.zeros(n_shuffles, dtype=float)

  rng = np.random.default_rng(random_seed)
  scores_arr = np.array(valid_scores)
  auc_records = []

  for _ in range(n_shuffles):
    shuffled_scores = rng.permutation(scores_arr).tolist()
    auc = calculate_pmo_official_top_auc(
        shuffled_scores,
        max_oracle_calls=target_oracle_budget,
        top_n=10,
        freq_log=1,
        finish=True,
    )
    auc_records.append(auc)

  return np.array(auc_records, dtype=float)


def parse_model_zeroshot_filename(filename):
  """
    Accurately parse model name, task name, and round number from filename:
    Example: results_gpt-oss-120bzero_shot_celecoxib_rediscovery_1.csv
      -> model_prefix = "gpt-oss-120bzero_shot"
      -> round_col    = "Round1"
      -> pure_task    = "celecoxib_rediscovery"
    """
  basename = os.path.basename(filename)
  all_known_tasks = sorted(PMO_23_TASKS_ORDER, key=len, reverse=True)

  for task in all_known_tasks:
    p = rf"^results_(.+?)_({re.escape(task)})(?:_current)?_(\d+)(?:\.csv)?$"
    m = re.match(p, basename, flags=re.IGNORECASE)
    if m:
      model_prefix, matched_task, round_num = m.groups()
      pure_task = next(
          (t for t in all_known_tasks if t.lower() == matched_task.lower()),
          matched_task.lower(),
      )
      return model_prefix, f"Round{round_num}", pure_task

  return None, None, None


def export_summary_table(variant_df, method_label, budgets, output_dir):
  rounds_sorted = sorted(
      variant_df["round"].unique(),
      key=lambda x: int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else 0,
  )

  pmo_ordered_names = [f"{method_label}_{t}" for t in PMO_23_TASKS_ORDER]
  existing_tasks = variant_df["display_name"].unique().tolist()
  existing_pmo = [n for n in pmo_ordered_names if n in existing_tasks]
  other_tasks = sorted([n for n in existing_tasks if n not in pmo_ordered_names])
  ordered_index = existing_pmo + other_tasks

  cols = pd.MultiIndex.from_product(
      [rounds_sorted + ["Average", "std"], budgets]
  )
  output_df = pd.DataFrame(index=ordered_index, columns=cols, dtype=float)

  all_trajectories = {}

  for _, row in variant_df.iterrows():
    d_name = row["display_name"]
    r_col = row["round"]
    b = row["budget"]
    auc_arr = row["auc_array"]

    output_df.loc[d_name, (r_col, b)] = float(np.mean(auc_arr))
    all_trajectories.setdefault((d_name, b), []).append(auc_arr)

  for d_name in ordered_index:
    for b in budgets:
      if (d_name, b) in all_trajectories:
        pooled = np.concatenate(all_trajectories[(d_name, b)])
        output_df.loc[d_name, ("Average", b)] = float(np.mean(pooled))
        output_df.loc[d_name, ("std", b)] = (
            float(np.std(pooled, ddof=1)) if len(pooled) > 1 else 0.0
        )

  if existing_pmo:
    sum_row = {}
    for r in rounds_sorted:
      for b in budgets:
        sum_row[(r, b)] = output_df.loc[existing_pmo, (r, b)].sum()

    for b in budgets:
      sum_row[("Average", b)] = output_df.loc[existing_pmo, ("Average", b)].sum()
      task_arrays = [
          np.concatenate(all_trajectories[(t, b)])
          for t in existing_pmo
          if (t, b) in all_trajectories
      ]
      if task_arrays:
        min_len = min(len(a) for a in task_arrays)
        sum_per_shuffle = np.sum([a[:min_len] for a in task_arrays], axis=0)
        sum_row[("std", b)] = (
            float(np.std(sum_per_shuffle, ddof=1)) if min_len > 1 else 0.0
        )
      else:
        sum_row[("std", b)] = 0.0

    blank_row = pd.DataFrame(
        [[np.nan] * len(output_df.columns)], index=[""], columns=output_df.columns
    )
    sum_df = pd.DataFrame([sum_row], index=["PMO_SUM"], columns=output_df.columns)
    output_df = pd.concat([output_df, blank_row, sum_df], axis=0)

  output_df.index.name = method_label
  out_path = os.path.join(output_dir, f"top10_auc_summary_{method_label}.csv")
  output_df.to_csv(out_path)
  print(f"[Done] {method_label}: Summary table exported -> {out_path}")


def process_all_zeroshot_models(
    input_dir=".",
    temperatures=(0.0, 0.5, 1.0),
    budgets=(100, 200, 300, 400, 500),
    attempt_multiplier=2.0,
    n_shuffles=50,
    random_seed=42,
    output_dir="zeroshot_models_summaries",
):
  budgets = list(budgets)
  os.makedirs(output_dir, exist_ok=True)
  records = []

  # Search current directory and all subdirectories (regardless of whether folder names end with csv)
  file_list = sorted(
      glob.glob(os.path.join(input_dir, "results_*.csv"))
      + glob.glob(os.path.join(input_dir, "*", "results_*.csv"))
  )

  for file_path in file_list:
    model_prefix, round_col, pure_task = parse_model_zeroshot_filename(file_path)
    if not round_col:
      continue

    df = pd.read_csv(file_path, keep_default_na=False)
    df.columns = [str(c).strip().lower() for c in df.columns]

    has_temp_col = "temperature" in df.columns
    if has_temp_col:
      # Normalize temperature to clean strings (numeric e.g. 0.5 -> "0.5", text e.g. default -> "default")
      temp_series = df["temperature"].astype(str).str.strip()
      valid_temp_mask = ~temp_series.str.lower().isin(["", "nan", "none", "na"])
      df["temp_clean"] = temp_series

      unique_temps_in_file = (
          df.loc[valid_temp_mask, "temp_clean"].unique().tolist()
      )
      # Order numeric temperatures by specified order first, followed by text temperatures (e.g. default)
      pref_str = [str(t) for t in temperatures]
      ordered_temps = [t for t in pref_str if t in unique_temps_in_file] + [
          t for t in unique_temps_in_file if t not in pref_str
      ]
      target_temps = ordered_temps if ordered_temps else [None]
    else:
      target_temps = [None]

    for temp in target_temps:
      if temp is not None:
        sub_df = df[df["temp_clean"] == temp].copy()
        method_label = f"{model_prefix}_T{temp}"
      else:
        sub_df = df.copy()
        method_label = model_prefix

      if sub_df.empty:
        continue

      display_name = f"{method_label}_{pure_task}"

      for budget in budgets:
        auc_arr = evaluate_zeroshot_shuffled_with_cap(
            sub_df=sub_df,
            pure_task_name=pure_task,
            target_oracle_budget=budget,
            attempt_multiplier=attempt_multiplier,
            n_shuffles=n_shuffles,
            random_seed=random_seed,
        )
        records.append({
            "method_label": method_label,
            "display_name": display_name,
            "round": round_col,
            "budget": budget,
            "auc_array": auc_arr,
        })

  all_df = pd.DataFrame(records)
  if all_df.empty:
    print(f"[Warning] No matching CSV files found in {input_dir}.")
    return

  for method_label, group_df in all_df.groupby("method_label", sort=True):
    export_summary_table(group_df, method_label, budgets, output_dir)


if __name__ == "__main__":
  process_all_zeroshot_models(
      input_dir=".",
      temperatures=[0.0, 0.5, 1.0],
      budgets=[100,200,300,400,500],
      attempt_multiplier=2.0,
      n_shuffles=50,
      random_seed=42,
      output_dir="zeroshot_all_summaries",
  )
