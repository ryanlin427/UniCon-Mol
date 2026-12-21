#!/usr/bin/env python3
"""
ExLLM Post-Processing & Cheminformatics Analysis Pipeline
==================================================================
Processes raw `results_*.csv` (with DUPLICATE & INVALID rows intact) and
`token_GPT-4ExLLM_*.csv`:
  - Enforces dual-budget stopping criteria (`max_gens` and `max_oracles`)
  - Computes Novelty against a reference dataset (e.g., ZINC 250K)

Generates:
  1. Table_Chemical_Quality.csv  (Top-10 Score, Validity, Uniqueness, Novelty, IntDiv1, SAscore, QED)
  2. Explore_vs_Exploit_Stats.csv (Mode-specific Mean Score, Top-10 Score, Validity, Uniqueness, Novelty, IntDiv1 & Record-breaking %)
  3. Table_Token_Cost.csv         (Input/Output/Total tokens & gpt-4.1-mini API cost)
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED, RDConfig

# Silence RDKit verbose parse warnings for invalid SMILES
RDLogger.DisableLog('rdApp.*')

# Import RDKit official SA_Score module
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer


# All 23 PMO tasks in official ordering
PMO_TASKS = [
    'qed', 'jnk3', 'drd2', 'gsk3b',
    'mestranol_similarity', 'albuterol_similarity', 'thiothixene_rediscovery',
    'celecoxib_rediscovery', 'troglitazone_rediscovery', 'perindopril_mpo',
    'ranolazine_mpo', 'sitagliptin_mpo', 'amlodipine_mpo',
    'fexofenadine_mpo', 'osimertinib_mpo', 'zaleplon_mpo',
    'median1', 'median2', 'isomers_c7h8n2o2', 'isomers_c9h10n2o2pf2cl',
    'deco_hop', 'scaffold_hop', 'valsartan_smarts'
]

# Search modes tracked in `explore/exploit` column
SEARCH_MODES = ['explore', 'exploit', 'middle']

# Unified invalid SMILES markers
INVALID_MARKERS = {'INVALID', 'DUPLICATE', 'NOT_SMILES', 'NOT_VALID', 'N/A', 'NAN', 'NONE', ''}


def extract_task_name(filepath: str) -> str:
    """Extract standardized PMO task name robustly regardless of file prefixes/suffixes."""
    base = os.path.basename(filepath)
    for task in sorted(PMO_TASKS, key=len, reverse=True):
        if task in base:
            return task
    return base.replace("results_", "").replace(".csv", "")


def canonicalize_smiles(smi: str):
    """Parse SMILES via RDKit and return canonical SMILES; returns None if invalid or duplicate marker."""
    if not smi or smi.upper() in INVALID_MARKERS:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def load_reference_smiles(zinc_path: str) -> set:
    """
    Load reference dataset (e.g., ZINC 250K) and return a set of RDKit Canonical SMILES.
    Strips surrounding quotes (e.g., `"SMILES"`) and caches non-empty results.
    """
    if not zinc_path or not os.path.exists(zinc_path):
        print(f"⚠️ Reference dataset not found at '{zinc_path}'. Novelty will be reported as NaN.")
        return set()

    cache_path = f"{zinc_path}.canon_cache.txt"
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            ref_set = {line.strip() for line in f if line.strip()}
        if len(ref_set) > 0:
            print(f"📚 Loaded {len(ref_set):,} cached canonical reference SMILES from {cache_path}")
            return ref_set
        os.remove(cache_path)

    print(f"⏳ Canonicalizing reference dataset ({zinc_path}) for Novelty calculation (one-time setup)...")
    raw_smiles = []
    with open(zinc_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = [p.strip().strip('"').strip("'") for p in line.strip().split()]
            if parts and parts[0].lower() != 'smiles':
                raw_smiles.append(parts[0])

    ref_set = set()
    for smi in raw_smiles:
        canon = canonicalize_smiles(smi)
        if canon is not None:
            ref_set.add(canon)

    if len(ref_set) == 0:
        raise ValueError(f"❌ Parsed 0 valid SMILES from '{zinc_path}'.")

    try:
        with open(cache_path, 'w', encoding='utf-8') as f:
            for canon in sorted(ref_set):
                f.write(canon + '\n')
        print(f"💾 Cached {len(ref_set):,} canonical reference SMILES to {cache_path}")
    except Exception as e:
        print(f"⚠️ Could not write cache file ({e}), continuing in memory.")

    return ref_set


def compute_novelty_pct(smiles_list: list, ref_smiles_set: set) -> float:
    """Compute Novelty (% of unique valid canonical SMILES not present in reference dataset)."""
    if not ref_smiles_set or not smiles_list:
        return np.nan
    unique_smis = set(smiles_list)
    novel_count = sum(1 for s in unique_smis if s not in ref_smiles_set)
    return float((novel_count / len(unique_smis)) * 100.0)


def truncate_by_dual_budget(df: pd.DataFrame, max_gens: int = 1000, max_oracles: int = 500) -> pd.DataFrame:
    """
    Enforce dual-budget stopping criteria on raw trajectory CSV:
      1. Scan at most `max_gens` initial rows (LLM generation cap).
      2. Stop immediately at the exact row where `max_oracles` valid oracle evaluations are reached.
    """
    df_capped = df.iloc[:max_gens].copy().reset_index(drop=True)
    df_capped['smiles_clean'] = df_capped['smiles'].fillna('').astype(str).str.strip()
    df_capped['smiles_upper'] = df_capped['smiles_clean'].str.upper()
    df_capped['score_num'] = pd.to_numeric(df_capped['score'], errors='coerce')
    df_capped['canon_smiles'] = df_capped['smiles_clean'].apply(canonicalize_smiles)

    valid_oracle_count = 0
    cutoff_idx = len(df_capped) - 1

    for idx, row in df_capped.iterrows():
        if row['smiles_upper'] not in ["INVALID", "DUPLICATE", "NAN", "NONE", "", "NOT_VALID"] and pd.notna(row['score_num']):
            valid_oracle_count += 1
            if valid_oracle_count >= max_oracles:
                cutoff_idx = idx
                break

    return df_capped.iloc[:cutoff_idx + 1].copy()


def compute_internal_diversity(smiles_list: list, radius: int = 2, n_bits: int = 2048) -> float:
    """Compute Internal Diversity (IntDiv1 = 1 - average pairwise Tanimoto similarity)."""
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
    n = len(fps)
    if n < 2:
        return 0.0
    sims = []
    for i in range(n):
        for j in range(i + 1, n):
            sims.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
    return float(1.0 - np.mean(sims))


def analyze_single_run(
    csv_path: str, task_name: str, ref_smiles_set: set, optimize_way: str = "maximum",
    max_oracles: int = 500, attempt_multiplier: float = 2.0
) -> dict:
    """Compute chemical quality metrics (including Novelty) and mode-specific stats."""
    raw_df = pd.read_csv(csv_path, keep_default_na=False)
    if len(raw_df) == 0:
        return None

    # --- 1. Truncate at max_oracles (500) & max_gens (1000) for Chemical Quality & Mode Analysis ---
    max_gens = int(max_oracles * attempt_multiplier)
    df = truncate_by_dual_budget(raw_df, max_gens=max_gens, max_oracles=max_oracles)
    actual_gens_used = len(df)

    is_dup_marker = df['smiles_upper'] == 'DUPLICATE'
    # Recorded valid oracle rows
    oracle_df = df[(~df['smiles_upper'].isin(["INVALID", "DUPLICATE", "NAN", "NONE", "", "NOT_VALID"])) & df['score_num'].notna()].copy()
    # Chemically parseable rows for RDKit descriptors
    valid_chem_df = oracle_df[oracle_df['canon_smiles'].notna()].copy()
    unique_df = valid_chem_df.drop_duplicates(subset=['canon_smiles'], keep='first').copy()
    implicit_dups = len(valid_chem_df) - len(unique_df)

    n_unique_valid = len(unique_df)
    n_total_dups = int(is_dup_marker.sum()) + implicit_dups
    n_chem_valid_total = n_unique_valid + n_total_dups

    validity = (n_chem_valid_total / actual_gens_used) * 100.0 if actual_gens_used > 0 else 0.0
    uniqueness = (n_unique_valid / n_chem_valid_total) * 100.0 if n_chem_valid_total > 0 else 0.0
    novelty = compute_novelty_pct(unique_df['canon_smiles'].tolist(), ref_smiles_set)

    # Final Top-10 Snapshot Metrics (Score, Novelty, SAscore, QED, IntDiv1)
    ascending = (optimize_way == "minimum")
    top10_df = unique_df.sort_values(by='score_num', ascending=ascending).head(10)
    top10_smiles = top10_df['canon_smiles'].tolist()
    top10_score_mean = float(top10_df['score_num'].mean()) if len(top10_df) > 0 else 0.0
    top10_novelty = compute_novelty_pct(top10_smiles, ref_smiles_set)

    sa_scores, qed_scores = [], []
    for smi in top10_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            try:
                sa_scores.append(sascorer.calculateScore(mol))
                qed_scores.append(QED.qed(mol))
            except Exception:
                pass

    top10_sa = float(np.mean(sa_scores)) if sa_scores else np.nan
    top10_qed = float(np.mean(qed_scores)) if qed_scores else np.nan
    top10_intdiv1 = compute_internal_diversity(top10_smiles)

    # --- 2. Mode-Specific Analysis (explore / exploit / middle) ---
    mode_stats = {}
    has_mode_col = 'explore/exploit' in df.columns

    if has_mode_col:
        df['mode_clean'] = df['explore/exploit'].astype(str).str.strip().str.lower()
        oracle_df['mode_clean'] = oracle_df['explore/exploit'].astype(str).str.strip().str.lower()

        # Record-breaking share across the trajectory
        breaks = {m: 0 for m in SEARCH_MODES}
        best_so_far = float('inf') if ascending else -float('inf')

        for _, row in oracle_df.iterrows():
            sc = row['score_num']
            m = row['mode_clean']
            improved = (sc < best_so_far) if ascending else (sc > best_so_far)
            if improved:
                best_so_far = sc
                if m in breaks:
                    breaks[m] += 1

        total_breaks = sum(breaks.values())

        for m in SEARCH_MODES:
            # All generation attempts under mode `m` (including INVALID & DUPLICATE rows)
            mode_all_df = df[df['mode_clean'] == m]
            total_attempts_m = len(mode_all_df)

            # Valid oracle evaluations under mode `m`
            mode_oracle_df = oracle_df[oracle_df['mode_clean'] == m]
            count_m = len(mode_oracle_df)

            # Mode-specific Validity, Uniqueness, Novelty, and Internal Diversity (IntDiv1)
            mode_dup_markers = int((mode_all_df['smiles_upper'] == 'DUPLICATE').sum())
            mode_chem_df = mode_oracle_df[mode_oracle_df['canon_smiles'].notna()]
            mode_unique_df = mode_chem_df.drop_duplicates(subset=['canon_smiles'], keep='first')
            mode_implicit_dups = len(mode_chem_df) - len(mode_unique_df)

            n_unique_m = len(mode_unique_df)
            n_chem_valid_m = n_unique_m + mode_dup_markers + mode_implicit_dups

            val_pct_m = (n_chem_valid_m / total_attempts_m * 100.0) if total_attempts_m > 0 else np.nan
            uniq_pct_m = (n_unique_m / n_chem_valid_m * 100.0) if n_chem_valid_m > 0 else np.nan
            nov_pct_m = compute_novelty_pct(mode_unique_df['canon_smiles'].tolist(), ref_smiles_set) if n_unique_m > 0 else np.nan
            intdiv1_m = compute_internal_diversity(mode_unique_df['canon_smiles'].tolist()) if n_unique_m >= 2 else np.nan

            # Mode-specific Mean Score, Top-10 Score & Record-Break %
            mean_sc_m = float(mode_oracle_df['score_num'].mean()) if count_m > 0 else np.nan
            top10_sc_m = (
                float(mode_oracle_df.sort_values(by='score_num', ascending=ascending).head(10)['score_num'].mean())
                if count_m > 0 else np.nan
            )

            break_pct_m = (breaks[m] / total_breaks * 100.0) if total_breaks > 0 else 0.0

            mode_stats[f'{m}_attempts'] = total_attempts_m
            mode_stats[f'{m}_count'] = count_m
            mode_stats[f'{m}_validity_pct'] = val_pct_m
            mode_stats[f'{m}_uniqueness_pct'] = uniq_pct_m
            mode_stats[f'{m}_novelty_pct'] = nov_pct_m
            mode_stats[f'{m}_intdiv1'] = intdiv1_m
            mode_stats[f'{m}_mean_score'] = mean_sc_m
            mode_stats[f'{m}_top10_score'] = top10_sc_m
            mode_stats[f'{m}_break_pct'] = break_pct_m
    else:
        for m in SEARCH_MODES:
            mode_stats[f'{m}_attempts'] = 0
            mode_stats[f'{m}_count'] = 0
            mode_stats[f'{m}_validity_pct'] = np.nan
            mode_stats[f'{m}_uniqueness_pct'] = np.nan
            mode_stats[f'{m}_novelty_pct'] = np.nan
            mode_stats[f'{m}_intdiv1'] = np.nan
            mode_stats[f'{m}_mean_score'] = np.nan
            mode_stats[f'{m}_top10_score'] = np.nan
            mode_stats[f'{m}_break_pct'] = 0.0

    return {
        'file': os.path.basename(csv_path),
        'actual_gens_used': actual_gens_used,
        'unique_valid_oracles': len(oracle_df),
        'top10_score': top10_score_mean,
        'validity_pct': validity,
        'uniqueness_pct': uniqueness,
        'novelty_pct': novelty,
        'top10_novelty_pct': top10_novelty,
        'top10_intdiv1': top10_intdiv1,
        'top10_sascore': top10_sa,
        'top10_qed': top10_qed,
        **mode_stats
    }


def analyze_token_files(input_dir: str, output_dir: str, method: str = "GPT-4ExLLM"):
    """Aggregate token CSV files and compute average tokens and gpt-4.1-mini API cost."""
    token_files = glob.glob(os.path.join(input_dir, f"token_{method}_*.csv"))
    if not token_files:
        print(f"⚠️ No token_{method}_*.csv files found; skipping token cost summary.")
        return

    # gpt-4.1-mini standard pricing ($0.40 / 1M input tokens, $1.60 / 1M output tokens)
    PRICE_IN_PER_1M = 0.40
    PRICE_OUT_PER_1M = 1.60

    records = []
    for tf in token_files:
        task = extract_task_name(tf)
        try:
            df_t = pd.read_csv(tf)
            if len(df_t) == 0:
                continue
            df_t.columns = df_t.columns.str.strip().str.lower()

            # Case A: Cumulative format (input, output, combine)
            if 'input' in df_t.columns and 'output' in df_t.columns:
                last_row = df_t.iloc[-1]
                in_tok = float(last_row['input'])
                out_tok = float(last_row['output'])
                comb_tok = float(last_row['combine']) if 'combine' in df_t.columns else (in_tok + out_tok)

            # Case B: Per-call format (prompt_tokens, completion_tokens) -> sum per-call usage directly
            elif 'prompt_tokens' in df_t.columns and 'completion_tokens' in df_t.columns:
                in_tok = float(pd.to_numeric(df_t['prompt_tokens'], errors='coerce').sum())
                out_tok = float(pd.to_numeric(df_t['completion_tokens'], errors='coerce').sum())
                comb_tok = in_tok + out_tok

            else:
                print(f"⚠️ Unrecognized token columns in {tf}: {list(df_t.columns)}")
                continue

            cost_usd = (in_tok / 1e6) * PRICE_IN_PER_1M + (out_tok / 1e6) * PRICE_OUT_PER_1M
            records.append({
                'task': task,
                'input_tokens': in_tok,
                'output_tokens': out_tok,
                'total_tokens': comb_tok,
                'est_cost_usd': cost_usd
            })
        except Exception as e:
            print(f"⚠️ Error reading {tf}: {e}")

    if not records:
        return

    df_tok = pd.DataFrame(records)
    summary = df_tok.groupby('task').agg(
        runs=('total_tokens', 'count'),
        input_mean=('input_tokens', 'mean'),
        output_mean=('output_tokens', 'mean'),
        total_mean=('total_tokens', 'mean'),
        total_std=('total_tokens', 'std'),
        cost_usd_mean=('est_cost_usd', 'mean')
    ).reset_index()

    task_order = {t: i for i, t in enumerate(PMO_TASKS)}
    summary['sort_idx'] = summary['task'].map(lambda x: task_order.get(x, 999))
    summary = summary.sort_values(by=['sort_idx', 'task']).drop(columns=['sort_idx'])

    overall = pd.DataFrame([{
        'task': 'OVERALL_AVERAGE',
        'runs': int(summary['runs'].sum()),
        'input_mean': summary['input_mean'].mean(),
        'output_mean': summary['output_mean'].mean(),
        'total_mean': summary['total_mean'].mean(),
        'total_std': summary['total_mean'].std(),
        'cost_usd_mean': summary['cost_usd_mean'].mean()
    }])
    summary = pd.concat([summary, overall], ignore_index=True)
    summary.to_csv(os.path.join(output_dir, "Table_Token_Cost.csv"), index=False, float_format="%.2f")
    print("✅ Saved Table_Token_Cost.csv")


def main():
    parser = argparse.ArgumentParser(description="Post-process raw ExLLM CSVs for chemical quality, Novelty & mode statistics")
    parser.add_argument("--input_dir", type=str, default=".", help="Directory containing raw results_*.csv files")
    parser.add_argument("--output_dir", type=str, default="./Analysis_Results", help="Output directory")
    parser.add_argument("--zinc_path", type=str, default="zinc.tab", help="Path to ZINC 250K reference file (.tab/.csv/.txt) for Novelty calculation")
    parser.add_argument("--optimize_way", type=str, default="maximum", choices=["maximum", "minimum"])
    parser.add_argument("--max_oracles", type=int, default=500, help="Target valid unique oracle calls (default: 500)")
    parser.add_argument("--attempt_multiplier", type=float, default=2.0, help="Generation attempt multiplier per budget (default: 2.0 -> 1000 max rows)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load ZINC 250K reference set for Novelty calculation
    ref_smiles_set = load_reference_smiles(args.zinc_path)

    all_candidates = sorted(glob.glob(os.path.join(args.input_dir, "results_*.csv")))

    if not all_candidates:
        print(f"❌ No raw results_*.csv files found in '{args.input_dir}'.")
        return

    print(f"🔍 Found {len(all_candidates)} raw trajectory CSVs (Multiplier: {args.attempt_multiplier}x | Max Oracles: {args.max_oracles}).")
    all_run_stats = []

    for rf in all_candidates:
        task = extract_task_name(rf)
        stats = analyze_single_run(
            rf,
            task_name=task,
            ref_smiles_set=ref_smiles_set,
            optimize_way=args.optimize_way,
            max_oracles=args.max_oracles,
            attempt_multiplier=args.attempt_multiplier
        )
        if stats is None:
            continue
        stats['task'] = task
        all_run_stats.append(stats)

    df_runs = pd.DataFrame(all_run_stats)
    df_runs.to_csv(os.path.join(args.output_dir, "raw_per_run_metrics.csv"), index=False, float_format="%.4f")

    agg_dict = {
        'runs': ('unique_valid_oracles', 'count'),
        'avg_gens_used': ('actual_gens_used', 'mean'),
        'avg_valid_oracles': ('unique_valid_oracles', 'mean'),
        'top10_score_mean': ('top10_score', 'mean'),
        'top10_score_sd': ('top10_score', 'std'),
        'validity_mean': ('validity_pct', 'mean'),
        'validity_sd': ('validity_pct', 'std'),
        'uniqueness_mean': ('uniqueness_pct', 'mean'),
        'uniqueness_sd': ('uniqueness_pct', 'std'),
        'novelty_mean': ('novelty_pct', 'mean'),
        'novelty_sd': ('novelty_pct', 'std'),
        'top10_novelty_mean': ('top10_novelty_pct', 'mean'),
        'top10_novelty_sd': ('top10_novelty_pct', 'std'),
        'intdiv1_mean': ('top10_intdiv1', 'mean'),
        'intdiv1_sd': ('top10_intdiv1', 'std'),
        'sascore_mean': ('top10_sascore', 'mean'),
        'sascore_sd': ('top10_sascore', 'std'),
        'qed_mean': ('top10_qed', 'mean'),
        'qed_sd': ('top10_qed', 'std'),
    }

    # Add per-mode aggregation columns
    for m in SEARCH_MODES:
        agg_dict[f'{m}_attempts_mean'] = (f'{m}_attempts', 'mean')
        agg_dict[f'{m}_count_mean'] = (f'{m}_count', 'mean')
        agg_dict[f'{m}_validity_mean'] = (f'{m}_validity_pct', 'mean')
        agg_dict[f'{m}_validity_sd'] = (f'{m}_validity_pct', 'std')
        agg_dict[f'{m}_uniqueness_mean'] = (f'{m}_uniqueness_pct', 'mean')
        agg_dict[f'{m}_uniqueness_sd'] = (f'{m}_uniqueness_pct', 'std')
        agg_dict[f'{m}_novelty_mean'] = (f'{m}_novelty_pct', 'mean')
        agg_dict[f'{m}_novelty_sd'] = (f'{m}_novelty_pct', 'std')
        agg_dict[f'{m}_intdiv1_mean'] = (f'{m}_intdiv1', 'mean')
        agg_dict[f'{m}_intdiv1_sd'] = (f'{m}_intdiv1', 'std')
        agg_dict[f'{m}_mean_score'] = (f'{m}_mean_score', 'mean')
        agg_dict[f'{m}_mean_score_sd'] = (f'{m}_mean_score', 'std')
        agg_dict[f'{m}_top10_score'] = (f'{m}_top10_score', 'mean')
        agg_dict[f'{m}_break_pct'] = (f'{m}_break_pct', 'mean')

    agg_df = df_runs.groupby('task').agg(**agg_dict).reset_index()

    task_order = {t: i for i, t in enumerate(PMO_TASKS)}
    agg_df['sort_idx'] = agg_df['task'].map(lambda x: task_order.get(x, 999))
    agg_df = agg_df.sort_values(by=['sort_idx', 'task']).drop(columns=['sort_idx'])

    # 1. Save Master Chemical Quality Table
    chem_cols = [
        'task', 'runs', 'avg_gens_used', 'avg_valid_oracles',
        'top10_score_mean', 'top10_score_sd',
        'validity_mean', 'validity_sd', 'uniqueness_mean', 'uniqueness_sd',
        'novelty_mean', 'novelty_sd', 'top10_novelty_mean', 'top10_novelty_sd',
        'intdiv1_mean', 'intdiv1_sd', 'sascore_mean', 'sascore_sd', 'qed_mean', 'qed_sd'
    ]
    agg_df[chem_cols].to_csv(os.path.join(args.output_dir, "Table_Chemical_Quality.csv"), index=False, float_format="%.4f")
    print("✅ Saved Table_Chemical_Quality.csv (including Novelty & Top-10 Novelty)")

    # 2. Save Mode-Specific Explore / Exploit / Middle Stats Table
    dyn_cols = ['task', 'runs']
    for m in SEARCH_MODES:
        dyn_cols.extend([
            f'{m}_attempts_mean',
            f'{m}_count_mean',
            f'{m}_validity_mean',
            f'{m}_validity_sd',
            f'{m}_uniqueness_mean',
            f'{m}_uniqueness_sd',
            f'{m}_novelty_mean',
            f'{m}_novelty_sd',
            f'{m}_intdiv1_mean',
            f'{m}_intdiv1_sd',
            f'{m}_mean_score',
            f'{m}_mean_score_sd',
            f'{m}_top10_score',
            f'{m}_break_pct',
        ])
    agg_df[dyn_cols].to_csv(os.path.join(args.output_dir, "Explore_vs_Exploit_Stats.csv"), index=False, float_format="%.4f")
    print("✅ Saved Explore_vs_Exploit_Stats.csv (with mode-specific Validity, Uniqueness, Novelty, IntDiv1 & Mean Score)")

    # 3. Aggregate Token Cost CSVs
    analyze_token_files(args.input_dir, args.output_dir)
    print(f"\n🎉 All post-processing deliverables saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
