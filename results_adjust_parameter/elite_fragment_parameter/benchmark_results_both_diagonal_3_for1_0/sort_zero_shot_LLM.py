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


def evaluate_zeroshot_shuffled_with_cap(
    sub_df,
    pure_task_name,
    target_oracle_budget,
    attempt_multiplier=2.0,
    n_shuffles=50,
    random_seed=42,
):
  """
    Return the full AUC array (length = n_shuffles) across n_shuffles random shuffles
    within the window so both the shuffle mean (Average) and shuffle standard deviation (std)
    can be computed accurately.
    """
  max_attempts = (
      int(target_oracle_budget * attempt_multiplier)
      if attempt_multiplier
      else len(sub_df)
  )
  capped_df = sub_df.iloc[:max_attempts]

  smiles_series = capped_df["smiles"].astype(str).str.strip().str.upper()
  scores_series = pd.to_numeric(capped_df["score"], errors="coerce")

  valid_scores = []
  for smi, sc in zip(smiles_series, scores_series):
    if smi in ["INVALID", "DUPLICATE", "NAN", "NONE", ""] or pd.isna(sc):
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


def parse_zeroshot_filename(filename):
  basename = os.path.basename(filename)
  all_known_tasks = sorted(PMO_23_TASKS_ORDER, key=len, reverse=True)

  for task in all_known_tasks:
    p_a = rf"^({re.escape(task)})_results_(\d+)(?:\.csv)?$"
    m_a = re.match(p_a, basename, flags=re.IGNORECASE)
    if m_a:
      matched_task, round_num = m_a.groups()
      pure_task = next(
          (t for t in all_known_tasks if t.lower() == matched_task.lower()),
          matched_task.lower(),
      )
      return f"Round{round_num}", pure_task

  for task in all_known_tasks:
    p_b = rf"^results_.+?_({re.escape(task)})(?:_current)?_(\d+)(?:\.csv)?$"
    m_b = re.match(p_b, basename, flags=re.IGNORECASE)
    if m_b:
      matched_task, round_num = m_b.groups()
      pure_task = next(
          (t for t in all_known_tasks if t.lower() == matched_task.lower()),
          matched_task.lower(),
      )
      return f"Round{round_num}", pure_task

  return None, None


def export_summary_table(variant_df, method_label, budgets, output_dir):
  """
    When only a single file is present (e.g., Round1 only), Average and std directly reflect
    the mean and standard deviation across n_shuffles shuffles; when multiple Round files exist,
    trajectories across all Rounds x n_shuffles are pooled to compute mean and standard deviation.
    """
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

  # Record all shuffle trajectories per (task, budget) to accurately compute PMO_SUM std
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
      # Sum AUC across all 23 tasks per shuffle, then compute std across the 50 shuffle totals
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
  print(f"[Done] {method_label}: Summary table with shuffle std exported -> {out_path}")


def process_zeroshot_folder(
    input_dir=".",
    base_method_name="zero_shot_4.1_mini",
    temperatures=(0.0, 0.5, 1.0),
    budgets=(100, 200, 300, 400, 500),
    attempt_multiplier=2.0,
    n_shuffles=50,
    random_seed=42,
    output_dir="zeroshot_summaries",
):
  budgets = list(budgets)
  os.makedirs(output_dir, exist_ok=True)
  records = []

  file_list = sorted(
      glob.glob(os.path.join(input_dir, "*.csv"))
      + glob.glob(os.path.join(input_dir, "*", "*.csv"))
  )

  for file_path in file_list:
    round_col, pure_task = parse_zeroshot_filename(file_path)
    if not round_col:
      continue

    df = pd.read_csv(file_path, keep_default_na=False)
    df.columns = df.columns.str.strip().str.lower()

    has_temp_col = "temperature" in df.columns
    if has_temp_col:
      df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
      target_temps = list(temperatures)
    else:
      target_temps = [None]

    for temp in target_temps:
      if temp is not None:
        sub_df = df[df["temperature"] == temp].copy()
        method_label = f"{base_method_name}_T{temp}"
      else:
        sub_df = df.copy()
        method_label = base_method_name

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
    print(f"[Warning] No matching Zero-shot CSV files found in {input_dir}.")
    return

  for method_label, group_df in all_df.groupby("method_label", sort=True):
    export_summary_table(group_df, method_label, budgets, output_dir)


if __name__ == "__main__":
  process_zeroshot_folder(
      input_dir=".",
      base_method_name="zero_shot_4.1_mini",
      temperatures=[0.5],
      budgets=[100],
      attempt_multiplier=2.0,
      n_shuffles=50,
      random_seed=42,
      output_dir="zeroshot_summaries",
  )
