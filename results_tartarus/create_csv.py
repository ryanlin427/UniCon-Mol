import csv
import re
from pathlib import Path
from rdkit import Chem, RDLogger

# Suppress RDKit warning messages when parsing invalid SMILES strings
RDLogger.DisableLog("rdApp.*")


def get_canonical_smiles(smi: str) -> str | None:
    """Validate a SMILES string and return its canonical form, or None if invalid."""
    if not smi or smi.lower() in {"smiles", "none", "nan", "invalid"}:
        return None
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def parse_and_extract_unique_top_n(txt_path: Path, max_valid: int = 500):
    """
    Extract up to `max_valid` valid, unique (by canonical SMILES) molecules in order from a txt file.
    Output format: [(generation, smiles, score), ...]
    """
    valid_rows = []
    seen_canonical = set()
    current_gen = 0

    with txt_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            # Detect generation section headers (e.g., "Generation 3" or "--- Gen 3 ---")
            gen_header = re.search(r"(?:generation|gen)[\s:=_-]*(\d+)", line, re.IGNORECASE)
            if gen_header and len(line.split()) <= 3:
                current_gen = int(gen_header.group(1))
                continue

            # Support comma-, tab-, or whitespace-delimited lines
            parts = [p.strip() for p in re.split(r"[,\t\s]+", line) if p.strip()]
            if len(parts) < 2:
                continue

            gen_val, smi_val, score_val = None, None, None

            # Case 1: [generation, smiles, score]
            if len(parts) >= 3 and parts[0].isdigit():
                gen_val = parts[0]
                smi_val = parts[1]
                score_val = parts[2]
            # Case 2: [smiles, score]
            elif len(parts) >= 2:
                gen_val = str(current_gen)
                smi_val = parts[0]
                score_val = parts[1]

            # Ensure score is a valid number
            try:
                float(score_val)
            except (TypeError, ValueError):
                continue

            # Validate SMILES and deduplicate using canonical SMILES
            can_smi = get_canonical_smiles(smi_val)
            if can_smi is not None and can_smi not in seen_canonical:
                seen_canonical.add(can_smi)
                # Keep the original SMILES string in CSV (change to `can_smi` to store canonical SMILES instead)
                valid_rows.append((gen_val, smi_val, score_val))

                if len(valid_rows) >= max_valid:
                    break

    return valid_rows


def main():
    base_dir = Path(".")
    txt_files = sorted(base_dir.glob("*/*/run_*.txt"))

    if not txt_files:
        print("No matching */*/run_*.txt files found. Please check if you are running from the top-level directory.")
        return

    print(f"{'Target Filename':<42} | {'Unique Valid SMILES'}")
    print("-" * 68)

    for txt_file in txt_files:
        method_name = txt_file.parent.name
        target_name = txt_file.parent.parent.name
        seed = txt_file.stem.replace("run_", "")

        stem_name = f"results_{method_name}_{target_name}_{seed}"
        new_txt_path = base_dir / f"{stem_name}.txt"
        new_csv_path = base_dir / f"{stem_name}.csv"

        if new_txt_path.exists() or new_csv_path.exists():
            print(f"{stem_name:<42} | Skipped (file already exists)")
            continue

        # 1. Read and extract the first 500 unique valid SMILES records
        valid_records = parse_and_extract_unique_top_n(txt_file, max_valid=500)

        # 2. Write CSV (columns: generation, smiles, score)
        with new_csv_path.open("w", newline="", encoding="utf-8") as csv_f:
            writer = csv.writer(csv_f)
            writer.writerow(["generation", "smiles", "score"])
            writer.writerows(valid_records)

        # 3. Move and rename the original txt file to the top-level directory
        txt_file.rename(new_txt_path)

        # 4. Print summary to terminal
        print(f"{stem_name:<42} | {len(valid_records)}")


if __name__ == "__main__":
    main()