import os
import csv
import json
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List
import llm_client as LC

CURRENT_TASK_NAME: str = "unknown_task"
SUBTASK_COUNTER: int = 0

TASK_PREFIX_MAP = {
    "celecoxib_rediscovery": "Celecoxib",
    "deco_hop": "deco_hop",
    "qed": "qed",
    "ranolazine_mpo": "ranolazine_mpo",
}


def start_task_session(task_name: str):
    global CURRENT_TASK_NAME, SUBTASK_COUNTER
    CURRENT_TASK_NAME = task_name
    SUBTASK_COUNTER = 0


def _next_subtask_filepath(task_name: str, num_experts: int) -> str:
    global SUBTASK_COUNTER
    SUBTASK_COUNTER += 1
    prefix = TASK_PREFIX_MAP.get(task_name, task_name)
    return f"{prefix}_expert_reports_{num_experts}_{SUBTASK_COUNTER}.csv"


MAP_ANALYSER_PROMPT = """You are an expert molecular theoretician and computational medicinal chemist.
Your task is to analyze ONE single specific molecular constraint isolated from a larger dataset.

Execute your analysis based on the constraint type:
1. For Structural / Similarity Constraints: Conduct a cold, objective structural decoding. Dissect the target SMILES/SMARTS into its fundamental chemical components, topological linkages, core rings, and key functional groups. Do NOT issue instructions to include or exclude; simply list what the reference structure consists of.
2. For Physical Property Constraints (e.g., TPSA, logP, Bertz): Act as a precise fragment recommender. Brainstorm 4-6 highly reproducible functional groups, fragment types, or structural decoration strategies most commonly used in medicinal chemistry to hit this exact numerical threshold.
3. For Matching / Complex Partner Constraints (e.g., electronic donors/acceptors, protein-ligand pairs, host-guest complexes): 
   Act as a complementary molecular structural designer. Do NOT recommend the fragments of the reference target itself. 
   Instead, dynamically identify the fundamental nature of the partner interaction (whether it is mediated by electronic/orbital interactions or non-covalent/spatial binding). 
   Brainstorm 4-6 highly specific structural fragments or molecular scaffolds for the NEW molecule that achieve optimal functional complementarity, paying strict attention to:
   - Electronic/Chemical Complementarity: Match orbital energy levels (e.g., frontier molecular orbitals) or chemical potential gradients (e.g., charge/hydrogen bond donors vs. acceptors).
   - Interfacial/Spatial Compatibility: Ensure proper physical blending, morphology, or stereochemical fit with the target's geometric structure.

Focus 100% on this isolated target constraint with pure chemical terminology."""


def _dissect_molecule_to_pure_universal_features(smiles_context: str) -> str:
    if not smiles_context or smiles_context == "N/A" or len(smiles_context) <= 3:
        return ""
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        mol = Chem.MolFromSmiles(smiles_context)
        if mol is None:
            return ""
        scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
        scaffold_smiles = Chem.MolToSmiles(scaffold_mol) if scaffold_mol else "N/A"
        atom_counts = {}
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            atom_counts[symbol] = atom_counts.get(symbol, 0) + 1
        atom_budget_str = ", ".join([f"{amt} {sym} atom(s)" for sym, amt in atom_counts.items()])
        ring_info = mol.GetRingInfo()
        ring_atom_indices = ring_info.AtomRings()
        ring_descriptions = []
        for atom_ids in ring_atom_indices:
            ring_size = len(atom_ids)
            hetero_atoms_in_ring = {}
            for aid in atom_ids:
                atom_obj = mol.GetAtomWithIdx(aid)
                sym = atom_obj.GetSymbol()
                if sym != "C":
                    hetero_atoms_in_ring[sym] = hetero_atoms_in_ring.get(sym, 0) + 1
            hetero_str = ", ".join([f"{amt} {sym}" for sym, amt in hetero_atoms_in_ring.items()])
            if hetero_str:
                ring_descriptions.append(f"one {ring_size}-membered ring containing ({hetero_str})")
            else:
                ring_descriptions.append(f"one pure carbon {ring_size}-membered ring")
        all_rings_str = "; ".join(ring_descriptions) if ring_descriptions else "No ring systems detected"
        return (
            f"[RDKit Factual Verification Meta-Data] "
            f"Core Murcko Scaffold: '{scaffold_smiles}'. "
            f"Exact Full Atom Budget: {atom_budget_str}. "
            f"Detected Ring Infrastructure: {all_rings_str}."
        )
    except Exception:
        return ""


def fetch_single_expert_report_with_retry(constraint_json_str: str, expert_index: int, max_retries: int = 5) -> str:
    time.sleep(random.uniform(0.05, 0.35))
    base_delay = 1.0
    for attempt in range(max_retries):
        try:
            return LC.run_LLM(
                system_prompt=MAP_ANALYSER_PROMPT,
                user_prompt=f"Analyze this isolated constraint: {constraint_json_str}",
                temp=0.5,
                role_stage="evo"
            )
        except LC.AllKeysExhaustedError:
            raise
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"[❌ FATAL] Expert {expert_index} failed completely after {max_retries} attempts.")
                return f"Expert {expert_index} Error: {str(e)}"
            delay = (base_delay * (2 ** attempt)) + random.uniform(0.1, 0.5)
            print(f"[⚠️ RETRY] Expert {expert_index} hit issue. Retrying in {delay:.2f}s...")
            time.sleep(delay)
    return ""


def _write_subtask_reports_file(file_path: str, expert_reports: List[str]):
    with open(file_path, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["expert_id", "description"])
        for idx, report in enumerate(expert_reports):
            writer.writerow([idx + 1, report])
    print(f"💾 Saved subtask report: {file_path} ({len(expert_reports)} records)")


def collect_and_save_subtask_reports(category_name: str, constraint_data: dict, num_experts: int):
    constraint_json_str = json.dumps(constraint_data, ensure_ascii=False)
    print(f"\n[🚀 START] Track: {category_name.upper()} | Data Payload: {constraint_json_str}...")

    expert_reports = []
    with ThreadPoolExecutor(max_workers=num_experts) as executor:
        futures = {
            executor.submit(fetch_single_expert_report_with_retry, constraint_json_str, i): i
            for i in range(num_experts)
        }
        for future in as_completed(futures):
            expert_reports.append(future.result())

    out_path = _next_subtask_filepath(CURRENT_TASK_NAME, num_experts)
    _write_subtask_reports_file(out_path, expert_reports)


def execute_molecular_pipeline(stage0_input_data: dict, num_experts: int = 20) -> dict:
    if "hard_constrain" in stage0_input_data:
        for struct_item in stage0_input_data["hard_constrain"]:
            if isinstance(struct_item, dict):
                smiles_val = struct_item.get("smiles", "N/A")
                name_val = struct_item.get("name", "N/A")
                iupac_val = struct_item.get("iupac", "N/A")
                status_val = struct_item.get("status", "must_have")

                if smiles_val and smiles_val != "N/A":
                    target_string = smiles_val
                elif iupac_val and iupac_val != "N/A":
                    target_string = iupac_val
                else:
                    target_string = name_val

                operational_intent = (
                    "FORBIDDEN_ZONE_MUST_NOT_HAVE"
                    if status_val in ("must_not_have", "not_like")
                    else "REQUIRED_ANCHOR_MUST_HAVE"
                )
            elif isinstance(struct_item, list) and len(struct_item) > 1:
                target_string = str(struct_item[1])
                operational_intent = "REQUIRED_ANCHOR_MUST_HAVE"
            else:
                target_string = str(struct_item)
                operational_intent = "REQUIRED_ANCHOR_MUST_HAVE"

            rdkit_structural_facts = ""
            if target_string and target_string != "N/A":
                rdkit_structural_facts = _dissect_molecule_to_pure_universal_features(target_string)

            generic_struct_payload = {
                "identity": target_string,
                "upstream_operational_intent": operational_intent,
                "rdkit_verified_facts": rdkit_structural_facts
            }
            collect_and_save_subtask_reports(
                category_name="hard_constrain_scaffold_track",
                constraint_data=generic_struct_payload,
                num_experts=num_experts
            )

    if "soft_constrain" in stage0_input_data:
        for prop_name, details in stage0_input_data["soft_constrain"].items():
            for item in details:
                if len(item) != 3:
                    continue
                operator = item[0]
                primary_value = item[1]
                smiles_context = item[2]
                rdkit_universal_facts = _dissect_molecule_to_pure_universal_features(smiles_context)

                generic_property_item = {
                    "property_name": prop_name,
                    "operator": operator,
                    "target_value": primary_value,
                    "reference_context": smiles_context,
                    "rdkit_verified_facts": rdkit_universal_facts
                }

                is_forbidden_structure_zone = (
                    "similarity" in prop_name.lower() and operator == "!="
                )

                if is_forbidden_structure_zone:
                    generic_property_item["upstream_operational_intent"] = "FORBIDDEN_ZONE_MUST_NOT_HAVE"
                    category_label = "property_forbidden_structure_track"
                else:
                    generic_property_item["upstream_operational_intent"] = "REQUIRED_ANCHOR_MUST_HAVE"
                    category_label = f"property_{prop_name}_{primary_value}"

                collect_and_save_subtask_reports(
                    category_name=category_label,
                    constraint_data=generic_property_item,
                    num_experts=num_experts
                )

    return {"task": CURRENT_TASK_NAME, "subtasks_saved": SUBTASK_COUNTER}