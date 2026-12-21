import os
import json
from typing import List, Literal, Type
import pandas as pd
from pydantic import BaseModel, Field
import llm_client as LC

SOURCE_PREFIX_MAP = {
    "celecoxib_rediscovery": "Celecoxib",
    "deco_hop": "deco_hop",
    "qed": "qed",
    "ranolazine_mpo": "ranolazine_mpo",
}

K_WORD_MAP = {
    1: "one",
    3: "three",
    5: "five",
    10: "ten",
    20: "twenty",
}


class hard_constrainDecodedConsensus(BaseModel):
    identity: str = Field(description="The original SMARTS/SMILES target string or reference identifier.")
    status: Literal["must_have", "must_not_have"] = Field(
        description="The actionable operational assignment. Use 'must_have' if inverse is False (retain core). Use 'must_not_have' if inverse is True (banned/to be decorated/hopping)."
    )
    fragments: List[str] = Field(description="Flattened list of objective, decoded structural components, functional groups, and linkages (under 15 words each, NO verbs).")
    summary: str = Field(description="A dense, 2-sentence max objective chemical characterization of the molecule.")


class soft_constrainRecommendationConsensus(BaseModel):
    recommended_fragments: List[str] = Field(
        description="Flattened list of recommended functional groups or structural decoration strategies to effectively hit the background target window."
    )
    summary: str = Field(
        description="A dense, 2-sentence max actionable recommendation strategy for matching the physical property."
    )


REDUCE_INTEGRATOR_PROMPT = """You are a Lead Scientific Director. You are cross-examining independent analysis reports generated via sampling regarding a single molecular constraint.

Your goal is to extract high-frequency structural agreements, eliminate lone statistical anomalies, and synthesize them into a clean, flat data layout.

### Strict Formatting Instructions:
1. For Structural/Similarity constraints: Populate the "fragments" array with direct topological descriptions.
2. For Physical Property / Elemental Formula constraints: Populate the "recommended_fragments" array with actionable, neutral functional group suggestions or atomic requirement logs.
3. Absolutely NO "include", "exclude", "must-have", or "must-avoid" directives or command verbs. Keep descriptions completely objective, descriptive, and neutral.
4. You MUST map the status field strictly based on the "upstream_operational_intent" provided in the input data:
   - If "upstream_operational_intent" equals "FORBIDDEN_ZONE_MUST_NOT_HAVE", you MUST assign "status": "must_not_have".
   - If "upstream_operational_intent" equals "REQUIRED_ANCHOR_MUST_HAVE", you MUST assign "status": "must_have".
5. [FACTUAL DATA OVERRIDE]: If the input data contains a non-empty "rdkit_verified_facts" field, you MUST treat this metadata as the absolute topological ground truth. When synthesizing the final "fragments", "recommended_fragments", and the "summary", your descriptions MUST strictly align with the precise counts, ring sizes, and connectivity attributes verified in "rdkit_verified_facts". Completely discard any sampled expert hypotheses that contradict these backend-verified mathematical realities.

### Strict Output Density Constraints:
1. Do NOT include textbook definitions, explanations of standard chemical terms, or meta-commentary.
2. Keep each string inside the array under 15 words. 
3. The "summary" MUST be limited to a maximum of 2 sentences focusing purely on objective chemical realities, elemental budget restrictions, or assembly strategies.

Output your final decision STRICTLY as a raw JSON object matching the requested schema. Do NOT wrap your JSON in markdown code blocks like ```json ... ```. Output raw JSON text only."""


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


def _load_subtask_dataframes(task_name: str, num_experts: int = 20, source_dir: str = ".") -> List[pd.DataFrame]:
    prefix = SOURCE_PREFIX_MAP.get(task_name, task_name)
    dfs: List[pd.DataFrame] = []
    idx = 1
    while True:
        candidates = [
            os.path.join(source_dir, f"{prefix}_expert_reports_{num_experts}_{idx}"),
            os.path.join(source_dir, f"{prefix}_expert_reports_{num_experts}_{idx}.csv"),
        ]
        found_path = next((p for p in candidates if os.path.exists(p)), None)
        if found_path is None:
            break
        dfs.append(pd.read_csv(found_path, encoding="utf-8-sig"))
        idx += 1

    if not dfs:
        raise FileNotFoundError(f"Subtask report files not found for task [{task_name}] (prefix: {prefix}expert_reports{num_experts}_1 ...)")
    return dfs


def get_summary_output_filepath(task_name: str, k_experts: int, output_dir: str = ".") -> str:
    k_word = K_WORD_MAP.get(k_experts, str(k_experts))
    return os.path.join(output_dir, f"{task_name}_{k_word}_expert.csv")


def process_constraint_from_subtask_df(
    category_name: str,
    constraint_data: dict,
    df_subtask: pd.DataFrame,
    num_experts: int,
    response_format: Type[BaseModel]
) -> dict:
    k = min(num_experts, len(df_subtask))
    sampled_df = df_subtask.sample(n=k, replace=False)

    if "description" in sampled_df.columns:
        reports = sampled_df["description"].tolist()
    else:
        reports = sampled_df.iloc[:, -1].tolist()

    aggregated_workspace = (
        f"=== CONTEXT CATEGORY: {category_name}_upstream_operational_intent_"
        f"{constraint_data['upstream_operational_intent']} ===\n"
        f"=== CONSTRAINT PAYLOAD: {json.dumps(constraint_data, ensure_ascii=False)} ===\n"
    )
    for idx, report in enumerate(reports):
        aggregated_workspace += f"\n--- SAMPLED EXPERT REPORT #{idx + 1} ---\n{report}\n"

    parsed_obj = LC.run_LLM_parse(
        system_prompt=REDUCE_INTEGRATOR_PROMPT,
        user_prompt=aggregated_workspace,
        response_format=response_format,
        temp=0.0,
        role_stage="evo"
    )
    return parsed_obj.model_dump()


def execute_molecular_pipeline(stage0_input_data: dict, num_experts: int = 10, task_name: str = "") -> dict:
    subtask_dfs = _load_subtask_dataframes(task_name=task_name, num_experts=20, source_dir=".")
    subtask_ptr = 0

    def next_df() -> pd.DataFrame:
        nonlocal subtask_ptr
        if subtask_ptr >= len(subtask_dfs):
            raise IndexError(
                f"The number of constraints for task [{task_name}] exceeds the number of found subtask files ({len(subtask_dfs)})"
            )
        df_curr = subtask_dfs[subtask_ptr]
        subtask_ptr += 1
        return df_curr

    final_pipeline_output = {
        "hard_constrain_consensuses": [],
        "soft_constrain_consensuses": {}
    }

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
            consensus_report = process_constraint_from_subtask_df(
                category_name="hard_constrain_scaffold_track",
                constraint_data=generic_struct_payload,
                df_subtask=next_df(),
                num_experts=num_experts,
                response_format=hard_constrainDecodedConsensus
            )
            final_pipeline_output["hard_constrain_consensuses"].append(consensus_report)

    if "soft_constrain" in stage0_input_data:
        for prop_name, details in stage0_input_data["soft_constrain"].items():
            if prop_name not in final_pipeline_output["soft_constrain_consensuses"]:
                final_pipeline_output["soft_constrain_consensuses"][prop_name] = []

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
                    current_schema = hard_constrainDecodedConsensus
                    generic_property_item["upstream_operational_intent"] = "FORBIDDEN_ZONE_MUST_NOT_HAVE"
                    category_label = "property_forbidden_structure_track"
                else:
                    current_schema = soft_constrainRecommendationConsensus
                    generic_property_item["upstream_operational_intent"] = "REQUIRED_ANCHOR_MUST_HAVE"
                    category_label = f"property_{prop_name}_{primary_value}"

                consensus_report = process_constraint_from_subtask_df(
                    category_name=category_label,
                    constraint_data=generic_property_item,
                    df_subtask=next_df(),
                    num_experts=num_experts,
                    response_format=current_schema
                )

                if isinstance(consensus_report, dict):
                    consensus_report["associated_property"] = prop_name
                    consensus_report["target_value"] = primary_value

                final_pipeline_output["soft_constrain_consensuses"][prop_name].append(consensus_report)

    return final_pipeline_output


def run_sampling_summaries_for_task(
    task_name: str,
    stage0_input_data: dict,
    sample_counts: List[int] = None,
    repeats: int = 3,
    output_dir: str = "."
):
    if sample_counts is None:
        sample_counts = [1, 3, 5, 10, 20]

    os.makedirs(output_dir, exist_ok=True)
    for k in sample_counts:
        results_summary = []
        for run_idx in range(1, repeats + 1):
            summary_dict = execute_molecular_pipeline(
                stage0_input_data=stage0_input_data,
                num_experts=k,
                task_name=task_name
            )
            results_summary.append({
                "run_id": run_idx,
                "summary_result": summary_dict
            })

        out_file = get_summary_output_filepath(task_name, k, output_dir=output_dir)
        pd.DataFrame(results_summary, columns=["run_id", "summary_result"]).to_csv(
            out_file, index=False, encoding="utf-8-sig"
        )
        print(f"✅ [{task_name}] k={k} ({repeats} repeats) exported to: {out_file}")