import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def extract_500_runs_from_df(df, method_keyword):
    """Extract raw 500-step data (last 5 columns) across 23 tasks for a given method from a DataFrame."""
    df = df.dropna(how="all").copy()
    df.index = df.index.astype(str).str.strip()

    # Filter out header and summary rows (sum, mean, total)
    df = df[~df.index.str.contains("sum|mean|total|nan", case=False)]

    # Normalize task names by stripping everything up to and including "{method_keyword}_"
    # Example: "GPT-4my_method_mestranol_similarity" -> "mestranol_similarity"
    pattern = rf".*{method_keyword}_"
    df.index = df.index.str.replace(pattern, "", regex=True, case=False).str.strip().str.lower()

    # Select the last 5 columns (Round 1~5 at 500 steps)
    runs_500 = df.iloc[:, -5:].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    runs_500.columns = ["Round1", "Round2", "Round3", "Round4", "Round5"]
    return runs_500


def load_all_methods_from_excel(excel_path, methods):
    xls = pd.ExcelFile(excel_path)
    sheet_names = xls.sheet_names
    results = {}

    for m in methods:
        # Case 1: Each method is stored in its own sheet
        matched_sheets = [s for s in sheet_names if m.lower() in s.lower()]
        if matched_sheets:
            df = pd.read_excel(excel_path, sheet_name=matched_sheets[0], skiprows=2, index_col=0)
            results[m] = extract_500_runs_from_df(df, m)
        else:
            # Case 2: All methods are stacked in the first sheet (Sheet 0)
            df_all = pd.read_excel(excel_path, sheet_name=0, skiprows=2, index_col=0)
            # Keep only rows whose index contains the method keyword
            df_sub = df_all[df_all.index.astype(str).str.contains(f"{m}_", case=False, na=False)]
            results[m] = extract_500_runs_from_df(df_sub, m)

    return results


# ==============================================================================
# Main Execution
# ==============================================================================
methods = ["my_method", "ExLLM", "MOLLEO"]
data_dict = load_all_methods_from_excel("t_test.xlsx", methods)

runs_my = data_dict["my_method"]
runs_ex = data_dict["ExLLM"]
runs_mo = data_dict["MOLLEO"]

# Ensure exact alignment across all 23 tasks for all three methods
common_tasks = runs_my.index.intersection(runs_ex.index).intersection(runs_mo.index)
assert len(common_tasks) == 23, f"Unexpected task count! Aligned {len(common_tasks)} tasks: {list(common_tasks)}"

runs_my = runs_my.loc[common_tasks]
runs_ex = runs_ex.loc[common_tasks]
runs_mo = runs_mo.loc[common_tasks]

# 1. Overall test across 23 tasks (Holm-Bonferroni correction)
mean_my, mean_ex, mean_mo = runs_my.mean(axis=1), runs_ex.mean(axis=1), runs_mo.mean(axis=1)
pairs_overall = [
    ("my_method vs ExLLM", mean_my, mean_ex),
    ("my_method vs MOLLEO", mean_my, mean_mo),
    ("ExLLM vs MOLLEO", mean_ex, mean_mo),
]

t_pvals, w_pvals, overall_rows = [], [], []
for name, x, y in pairs_overall:
    diff = x - y
    t_stat, t_p = stats.ttest_rel(x, y)
    w_stat, w_p = stats.wilcoxon(x, y)
    t_pvals.append(t_p)
    w_pvals.append(w_p)
    overall_rows.append({
        "Comparison": name,
        "Mean_Diff": round(diff.mean(), 6),
        "Win_Rate": f"{(diff > 0).sum()}/23",
        "t_stat": round(t_stat, 4),
        "t_pval_raw": t_p,
        "w_pval_raw": w_p,
    })

_, t_corr, _, _ = multipletests(t_pvals, method="holm")
_, w_corr, _, _ = multipletests(w_pvals, method="holm")
overall_df = pd.DataFrame(overall_rows)
overall_df["t_pval_Holm"] = t_corr
overall_df["w_pval_Holm"] = w_corr
overall_df.to_csv("overall_significance_summary.csv", index=False, encoding="utf-8-sig")


# 2. Per-task Welch's t-test comparison (n=5 vs n=5)
def compare_pair_per_task(df1, df2, name1, name2):
    diffs, pvals, winners = [], [], []
    for task in common_tasks:
        v1, v2 = df1.loc[task].values, df2.loc[task].values
        diff = v1.mean() - v2.mean()
        _, p = stats.ttest_ind(v1, v2, equal_var=False)
        diffs.append(round(diff, 5))
        pvals.append(round(p, 5))

        if p < 0.05 and diff > 0:
            winners.append(f"{name1} significantly better (*)")
        elif p < 0.05 and diff < 0:
            winners.append(f"{name2} significantly better (*)")
        else:
            winners.append("No significant difference (ns)")
    return diffs, pvals, winners


diff_ME, p_ME, win_ME = compare_pair_per_task(runs_my, runs_ex, "my_method", "ExLLM")
diff_MM, p_MM, win_MM = compare_pair_per_task(runs_my, runs_mo, "my_method", "MOLLEO")
diff_EM, p_EM, win_EM = compare_pair_per_task(runs_ex, runs_mo, "ExLLM", "MOLLEO")

task_df = pd.DataFrame({
    "Task": common_tasks,
    "my_method_Mean": runs_my.mean(axis=1).round(5).values,
    "my_method_SD": runs_my.std(axis=1, ddof=1).round(5).values,
    "ExLLM_Mean": runs_ex.mean(axis=1).round(5).values,
    "ExLLM_SD": runs_ex.std(axis=1, ddof=1).round(5).values,
    "MOLLEO_Mean": runs_mo.mean(axis=1).round(5).values,
    "MOLLEO_SD": runs_mo.std(axis=1, ddof=1).round(5).values,
    "Diff_(my-ExLLM)": diff_ME,
    "pval_(my_vs_ExLLM)": p_ME,
    "Result_(my_vs_ExLLM)": win_ME,
    "Diff_(my-MOLLEO)": diff_MM,
    "pval_(my_vs_MOLLEO)": p_MM,
    "Result_(my_vs_MOLLEO)": win_MM,
    "Diff_(ExLLM-MOLLEO)": diff_EM,
    "pval_(ExLLM_vs_MOLLEO)": p_EM,
    "Result_(ExLLM_vs_MOLLEO)": win_EM,
})

task_df.to_csv("per_task_500_comparison.csv", index=False, encoding="utf-8-sig")


# 3. Print significantly winning tasks for each pair directly to terminal
def print_pairwise_winners(col_result, col_diff, col_pval, name1, name2):
    print(f"\n================ {name1} vs {name2} ================")
    w1 = task_df[task_df[col_result] == f"{name1} significantly better (*)"]
    print(f"▶ [{name1} significantly outperforms {name2}] ({len(w1)} tasks, p < 0.05):")
    print(w1[["Task", f"{name1}_Mean", f"{name2}_Mean", col_diff, col_pval]].to_string(index=False) if not w1.empty else "  None")

    w2 = task_df[task_df[col_result] == f"{name2} significantly better (*)"]
    print(f"\n▶ [{name2} significantly outperforms {name1}] ({len(w2)} tasks, p < 0.05):")
    print(w2[["Task", f"{name1}_Mean", f"{name2}_Mean", col_diff, col_pval]].to_string(index=False) if not w2.empty else "  None")


print_pairwise_winners("Result_(my_vs_ExLLM)", "Diff_(my-ExLLM)", "pval_(my_vs_ExLLM)", "my_method", "ExLLM")
print_pairwise_winners("Result_(my_vs_MOLLEO)", "Diff_(my-MOLLEO)", "pval_(my_vs_MOLLEO)", "my_method", "MOLLEO")