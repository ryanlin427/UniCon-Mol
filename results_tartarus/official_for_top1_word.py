import os
import re
import glob
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

# 1. Model order and corresponding folder names (HC-SMILES and HC-SELFIES swapped)
METHODS = [
    ("UniCon-Mol", "results_my_method_csv"),
    ("JANUS", "results_JANUS_csv"),
    ("GB-GA", "results_GB_GA_csv"),
    ("REINVENT", "results_REINVENT_csv"),
    ("HC-SMILES", "results_hill_climbing_smiles_csv"),
    ("HC-SELFIES", "results_hill_climbing_selfies_csv"),
    ("VAE-SELFIES", "results_VAE_SELFIES_csv"),
    ("VAE-SMILES", "results_VAE_SMILES_csv"),
]

# 2. Task order
TASKS = ["1syh", "4lde", "6y2f", "pcbm", "pcdtbt", "osc", "st"]

# Optimization direction per task:
# "min": lower is better (1syh, 4lde, 6y2f)
# "zero": closest to 0 and converted to positive (st)
# "max": higher is better (pcbm, pcdtbt, osc)
TASK_OBJECTIVE = {
    "1syh": "min",
    "4lde": "min",
    "6y2f": "min",
    "pcbm": "max",
    "pcdtbt": "max",
    "osc": "max",
    "st": "zero",
}

# Cross-run aggregation mode for `st`: "abs" converts the value closest to 0 to |score| before computing mean ± std
ST_STAT_MODE = "abs"

MAX_UNIQUE_MOLS = 500


# =====================================================================
# Part 1: Data Loading and Statistics
# =====================================================================

def read_run_csv(filepath):
    """Read a single run CSV file and automatically detect `smiles` and `score` columns."""
    df = pd.read_csv(filepath)
    cols_lower = {str(c).strip().lower(): c for c in df.columns}

    if "smiles" in cols_lower and "score" in cols_lower:
        smi_col = cols_lower["smiles"]
        score_col = cols_lower["score"]
    else:
        if df.shape[1] < 3:
            raise ValueError(f"{filepath} has fewer than 3 columns and lacks 'smiles'/'score' columns.")
        smi_col = df.columns[1]
        score_col = df.columns[2]

    sub = df[[smi_col, score_col]].copy()
    sub.columns = ["smiles", "score"]
    sub["smiles"] = sub["smiles"].astype(str).str.strip()
    sub = sub[sub["smiles"].ne("") & sub["smiles"].str.lower().ne("nan")]
    sub["score"] = pd.to_numeric(sub["score"], errors="coerce")
    sub = sub.dropna(subset=["score"])
    return sub


def get_best_score_in_top_n(df, task, n=500):
    """Deduplicate by `smiles` in order, take the first `n` unique molecules, and return the best score for the task."""
    unique_df = df.drop_duplicates(subset=["smiles"], keep="first").head(n)
    if unique_df.empty:
        raise ValueError(f"No valid molecule records found for task '{task}' after filtering.")

    scores = unique_df["score"].to_numpy(dtype=float)
    obj = TASK_OBJECTIVE[task]

    if obj == "min":
        return float(np.min(scores))
    elif obj == "max":
        return float(np.max(scores))
    elif obj == "zero":
        idx = int(np.argmin(np.abs(scores)))
        best_raw = float(scores[idx])
        return float(abs(best_raw)) if ST_STAT_MODE == "abs" else best_raw
    else:
        raise ValueError(f"Unknown task objective setting: {obj}")


def find_task_run_files(folder_path, task):
    """Find all run CSV files for a given task in `folder_path` and sort them by trailing seed number."""
    all_csvs = glob.glob(os.path.join(folder_path, "*.csv"))
    pattern = re.compile(rf"_{re.escape(task)}_(\d+)\.csv$", re.IGNORECASE)

    matched = []
    for f in all_csvs:
        fname = os.path.basename(f)
        m = pattern.search(fname)
        if m:
            matched.append((int(m.group(1)), f))

    matched.sort(key=lambda x: x[0])
    return matched


def collect_all_results(base_dir="."):
    """Iterate over all method folders and tasks to compute mean ± std for each method on each task."""
    stats = {m_name: {} for m_name, _ in METHODS}
    detail_records = []

    for m_name, folder_name in METHODS:
        folder_path = os.path.join(base_dir, folder_name)
        if not os.path.isdir(folder_path):
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        for task in TASKS:
            run_files = find_task_run_files(folder_path, task)
            if not run_files:
                raise FileNotFoundError(f"No run CSV files found for task '{task}' in {folder_path}")

            run_bests = []
            for seed_id, fpath in run_files:
                df_run = read_run_csv(fpath)
                best_val = get_best_score_in_top_n(df_run, task, n=MAX_UNIQUE_MOLS)
                run_bests.append(best_val)
                detail_records.append(
                    {
                        "Method": m_name,
                        "Task": task,
                        "Seed": seed_id,
                        "Best_Score_Top500": best_val,
                        "File": os.path.basename(fpath),
                    }
                )

            arr = np.array(run_bests, dtype=float)
            avg = float(np.mean(arr))
            std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            if task == "st" and ST_STAT_MODE == "abs":
                avg = abs(avg)
            stats[m_name][task] = (avg, std)

    pd.DataFrame(detail_records).to_csv("top500_best_per_run_details.csv", index=False)
    return stats


def compute_task_ranks(all_task_means, task):
    """Rank methods using values rounded to 3 decimal places so ties match the displayed table."""
    obj = TASK_OBJECTIVE[task]
    # Round to 3 decimal places first to match `:.3f` displayed in the table
    vals = np.round(np.array(all_task_means, dtype=float), 3)

    if obj == "min":
        rank_input = vals
    elif obj == "max":
        rank_input = -vals
    elif obj == "zero":
        rank_input = np.abs(vals)
    else:
        raise ValueError(f"Unknown task objective setting: {obj}")

    return rankdata(rank_input, method="min").astype(int)


# =====================================================================
# Part 2: Booktabs Formatting (with Superscript Ranks & Avg. Rank)
# =====================================================================

def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    """Set border styles on the four sides of a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)

    for edge, spec in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        existing = tcBorders.find(qn(f"w:{edge}"))
        if existing is not None:
            tcBorders.remove(existing)
        if spec is not None:
            val, sz, color = spec
            border_el = parse_xml(
                f'<w:{edge} {nsdecls("w")} w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            )
            tcBorders.append(border_el)
        else:
            border_el = parse_xml(f'<w:{edge} {nsdecls("w")} w:val="nil"/>')
            tcBorders.append(border_el)


def set_cell_margins(cell, top=40, bottom=40, left=30, right=30):
    """Set cell padding in dxa (20 dxa = 1 pt)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_run_tnr(p, text, bold=False, italic=False, underline=False, superscript=False, size_pt=8.0):
    """Add a Times New Roman text run to a paragraph."""
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.underline = underline
    run.font.superscript = superscript
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size_pt)
    return run


def generate_word_table(output_path="tartarus_top1_best_table.docx", base_dir=".", table_num=1):
    stats = collect_all_results(base_dir)

    doc = Document()

    section = doc.sections[0]
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)
    section.left_margin = Inches(0.6)
    section.right_margin = Inches(0.6)

    # 1. Table caption (placed above the table, bold "Table X." + superscript footnote marker a)
    caption = doc.add_paragraph()
    caption.paragraph_format.space_before = Pt(6)
    caption.paragraph_format.space_after = Pt(4)
    caption.paragraph_format.keep_with_next = True
    add_run_tnr(caption, f"Table {table_num}. ", bold=True, size_pt=9.0)
    add_run_tnr(
        caption,
        "Best Single-Molecule Score within the First 500 Unique Molecules on Tartarus Tasks",
        size_pt=9.0,
    )
    add_run_tnr(caption, "a", italic=True, superscript=True, size_pt=9.0)

    # 2. Create table (1 header + 7 tasks + 1 Avg. Rank row = 9 rows; Task + 8 methods = 9 columns)
    num_rows = len(TASKS) + 2
    num_cols = len(METHODS) + 1
    table = doc.add_table(rows=num_rows, cols=num_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    # Total width = 0.68 + 0.79 * 8 = 7.00 inches (within full two-column width limit)
    col_widths = [Inches(0.68)] + [Inches(0.79)] * len(METHODS)

    # booktabs borders (no vertical borders, no gray shading)
    THICK_TOP_BOT = ("single", 12, "000000")  # 1.5 pt top/bottom heavy rule
    THIN_HEADER = ("single", 6, "000000")     # 0.75 pt rule below header
    THIN_SUMMARY = ("single", 4, "000000")    # 0.5 pt divider above Avg. Rank

    # --- Populate header row (Row 0) ---
    headers = ["Task"] + [m[0] for m in METHODS]
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.width = col_widths[c_idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=50, bottom=50, left=20, right=20)
        set_cell_borders(cell, top=THICK_TOP_BOT, bottom=THIN_HEADER)

        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_run_tnr(p, h_text, bold=True, size_pt=8.0)

    # Track per-task ranks for each method to compute Avg. Rank
    method_ranks_history = {m_name: [] for m_name, _ in METHODS}

    # --- Populate task rows (Rows 1 ~ 7) ---
    for r_offset, task in enumerate(TASKS):
        r_idx = r_offset + 1
        all_task_means = [stats[m_name][task][0] for m_name, _ in METHODS]
        task_ranks = compute_task_ranks(all_task_means, task)

        # First column: task name + optimization direction arrow
        arrow = "↑" if TASK_OBJECTIVE[task] == "max" else "↓"
        c0 = table.cell(r_idx, 0)
        c0.width = col_widths[0]
        c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(c0, top=35, bottom=35, left=20, right=20)
        set_cell_borders(c0)

        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        add_run_tnr(p0, f"{task} ({arrow})", size_pt=8.0)

        # Remaining columns: Mean±SD + superscript rank
        for c_offset, (m_name, _) in enumerate(METHODS):
            c_idx = c_offset + 1
            rank_val = int(task_ranks[c_offset])
            method_ranks_history[m_name].append(rank_val)

            cell = table.cell(r_idx, c_idx)
            cell.width = col_widths[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=35, bottom=35, left=15, right=15)
            set_cell_borders(cell)

            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)

            avg, std = stats[m_name][task]
            val_str = f"{avg:.3f}±{std:.2f}"

            is_first = (rank_val == 1)
            is_second = (rank_val == 2)

            add_run_tnr(p, val_str, bold=is_first, underline=is_second, size_pt=8.0)
            add_run_tnr(p, str(rank_val), bold=is_first, superscript=True, size_pt=6.5)

    # --- Populate summary row at bottom (Row 8: Avg. Rank) ---
    avg_r_idx = len(TASKS) + 1
    avg_ranks = [float(np.mean(method_ranks_history[m_name])) for m_name, _ in METHODS]
    best_avg_rank = min(avg_ranks)

    c0_avg = table.cell(avg_r_idx, 0)
    c0_avg.width = col_widths[0]
    c0_avg.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    set_cell_margins(c0_avg, top=45, bottom=45, left=20, right=20)
    set_cell_borders(c0_avg, top=THIN_SUMMARY, bottom=THICK_TOP_BOT)

    p0_avg = c0_avg.paragraphs[0]
    p0_avg.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p0_avg.paragraph_format.space_before = Pt(0)
    p0_avg.paragraph_format.space_after = Pt(0)
    add_run_tnr(p0_avg, "Avg. Rank (↓)", bold=True, size_pt=8.0)

    for c_offset, (m_name, _) in enumerate(METHODS):
        c_idx = c_offset + 1
        avg_rk = avg_ranks[c_offset]
        is_best_overall = np.isclose(avg_rk, best_avg_rank, atol=1e-6)

        cell = table.cell(avg_r_idx, c_idx)
        cell.width = col_widths[c_idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=45, bottom=45, left=15, right=15)
        set_cell_borders(cell, top=THIN_SUMMARY, bottom=THICK_TOP_BOT)

        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_run_tnr(p, f"{avg_rk:.2f}", bold=is_best_overall, size_pt=8.0)

    # 3. Table footnote (placed directly below the table, using italic lowercase superscript `a`)
    footnote = doc.add_paragraph()
    footnote.paragraph_format.space_before = Pt(3)
    footnote.paragraph_format.space_after = Pt(6)
    add_run_tnr(footnote, "a", italic=True, superscript=True, size_pt=7.5)
    add_run_tnr(
        footnote,
        "Values represent mean ± standard deviation across independent runs. Superscript numbers denote the rank within each task (1 = best; ties assigned minimum rank). ",
        size_pt=7.5,
    )
    add_run_tnr(footnote, "Bold", bold=True, size_pt=7.5)
    add_run_tnr(footnote, " and ", size_pt=7.5)
    add_run_tnr(footnote, "underlined", underline=True, size_pt=7.5)
    add_run_tnr(
        footnote,
        " values indicate the best and second-best performing methods for each task, respectively. Arrows denote the optimization direction: (↓) lower (or closer to zero for st) is better; (↑) higher is better.",
        size_pt=7.5,
    )

    doc.save(output_path)
    print(f"Successfully generated Word table: {output_path}")
    print("Also exported per-run details CSV: top500_best_per_run_details.csv")


if __name__ == "__main__":
    generate_word_table(output_path="tartarus_top1_best_table.docx", base_dir=".", table_num=1)