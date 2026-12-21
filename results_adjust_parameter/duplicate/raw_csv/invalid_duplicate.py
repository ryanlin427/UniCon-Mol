import pandas as pd

# -------------------------------------------------------------
# 1. Specify the list of CSV file paths to analyze here
# -------------------------------------------------------------
runs = [1, 2, 3, 4, 5]
tasks = ["qed", "celecoxib_rediscovery", "ranolazine_mpo", "deco_hop"]
configs = [
    "fixInv1_fixDup0_scoreWin0",
    "fixInv1_fixDup1_scoreWin1",
    "fixInv1_fixDup1_scoreWin2",
    "fixInv1_fixDup1_scoreWin4",
]

# Expand in order: task -> run 1~5 -> 4 configurations
csv_files = [
    f"{r}_{task}_{cfg}_results.csv"
    for task in tasks
    for r in runs
    for cfg in configs
]

def calculate_metrics(n_total, n_invalid, n_duplicate):
    """Calculate Validity and Uniqueness."""
    if n_total == 0:
        return 0.0, 0.0
    
    # Validity (%) = (1 - N_invalid / N_total) * 100
    validity = (1.0 - (n_invalid / n_total)) * 100.0
    
    # Total number of valid molecules
    valid_molecules = n_total - n_invalid
    
    # Uniqueness (%) = (N_total - N_duplicate - N_invalid) / (N_total - N_invalid) * 100
    if valid_molecules > 0:
        uniqueness = ((n_total - n_duplicate - n_invalid) / valid_molecules) * 100.0
    else:
        uniqueness = 0.0
        
    return validity, uniqueness

def analyze_csv(filepath):
    df = pd.read_csv(filepath)
    # Strip leading/trailing whitespace to prevent string matching mismatches
    df['status'] = df['status'].astype(str).str.strip()
    
    # ---------------------------------------------------------
    # A. Initial status statistics
    # ---------------------------------------------------------
    initial_rows = df[df['status'].str.startswith("INITIAL_")]
    
    # If a generation has multiple initial rows, keep the first one by default
    initial_summary = initial_rows.drop_duplicates(subset=['generation'], keep='first')
    
    n_total_init = len(initial_summary)
    init_counts = initial_summary['status'].value_counts()
    
    n_invalid_init = init_counts.get("INITIAL_INVALID", 0)
    n_dup_init = init_counts.get("INITIAL_DUPLICATE", 0)
    
    init_val, init_uniq = calculate_metrics(n_total_init, n_invalid_init, n_dup_init)
    
    # ---------------------------------------------------------
    # B. Repaired (final result) status statistics
    # Take the last row for each generation, representing the post-repair status
    # (or INITIAL_VALID if no repair was performed)
    # ---------------------------------------------------------
    final_summary = df.drop_duplicates(subset=['generation'], keep='last')
    
    n_total_rep = len(final_summary)
    rep_counts = final_summary['status'].value_counts()
    
    # Invalid categories: INITIAL_INVALID (unrepaired), REPAIR_FAILED_INVALID, REPAIRED_BECOME_INVALID
    n_invalid_rep = (
        rep_counts.get("INITIAL_INVALID", 0) +
        rep_counts.get("REPAIR_FAILED_INVALID", 0) +
        rep_counts.get("REPAIRED_BECOME_INVALID", 0)
    )
    
    # Duplicate categories: INITIAL_DUPLICATE (unrepaired), REPAIR_STILL_DUPLICATE
    n_dup_rep = (
        rep_counts.get("INITIAL_DUPLICATE", 0) +
        rep_counts.get("REPAIR_STILL_DUPLICATE", 0)
    )
    
    rep_val, rep_uniq = calculate_metrics(n_total_rep, n_invalid_rep, n_dup_rep)
    
    return {
        "File": filepath,
        "Total_Generations": n_total_init,
        "Initial_Validity(%)": round(init_val, 2),
        "Initial_Uniqueness(%)": round(init_uniq, 2),
        "Repaired_Validity(%)": round(rep_val, 2),
        "Repaired_Uniqueness(%)": round(rep_uniq, 2)
    }

# -------------------------------------------------------------
# 2. Batch execution and result output
# -------------------------------------------------------------
results = []
for file in csv_files:
    try:
        metrics = analyze_csv(file)
        results.append(metrics)
    except Exception as e:
        print(f"Error processing file {file}: {e}")

results_df = pd.DataFrame(results)
print("\n=== result ===")
print(results_df.to_string(index=False))


results_df.to_csv("invalid_duplicate_summary_metrics_summary_metrics.csv", index=False)