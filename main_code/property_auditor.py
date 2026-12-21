import os
import sys
import re
import json
import llm_client as LC
from rdkit import Chem
from rdkit.Chem import Descriptors, GraphDescriptors, QED, RDConfig

sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer


class CheminformaticsPipeline:
    def get_rdkit_keyword_from_llm(self, user_key: str) -> str:
        """Align extracted terms or custom property names to standard RDKit keywords."""
        if "similarity" in user_key.lower() or "isomer" in user_key.lower():
            return "N/A"

        align_prompt = f"""
            **Role:** Cheminformatics Data Extractor.
            **Task:** Convert molecular requirements from the **Input Text** into a RDKit Reference keywords based on semantic meaning.

            **RDKit Reference Table:**
            - LogP (Lipophilicity): `MolLogP`
            - TPSA (Polar Surface Area): `TPSA`
            - Molecular Weight (Size): `MolWt`
            - Complexity / Bertz Index: `BertzCT`
            - Drug-likeness Score: `QED`
            - Synthetic Accessibility (Ease of Synthesis): `SAScore`
            - Fraction of sp3 Carbons (Stereochemical Complexity): `FractionCSP3`
            - Aromatic Rings Count: `NumAromaticRings`
            - Total Rings Count: `RingCount`
            - H-Bond Donors: `NumHDonors`
            - H-Bond Acceptors: `NumHAcceptors`
            - Rotatable Bonds: `NumRotatableBonds`

            **Advanced Matching Rules:**
            1. If the input text refers to counting a specific chemical element atom (e.g., "氟原子數量", "Fluorine count", "Cl atoms"), you MUST output the format: `AtomCount_[ElementSymbol]` (e.g., `AtomCount_F`, `AtomCount_Cl`).
            2. If the input text has NO matching definition or semantic similarity to the table above, output `N/A`.
            3. You MUST ONLY output the keyword string or `N/A`. Do not include any punctuation, quotes, introduction, markdown blocks (like ```) or explanation.

            **Input Text:** 
            "{user_key}"

            **Output:**"""
        try:
            rdk_keyword = LC.run_LLM(system_prompt=" ", user_prompt=align_prompt, temp=0.2)
            print("rdk_keyword:", rdk_keyword)
            return re.sub(r"[`'\"]", "", rdk_keyword.strip()).strip()
        except Exception as e:
            print(f"⚠️ [LLM Alignment Failed] API call error: {e}")
            return "N/A"

    def get_actual_value(self, mol, prop_name: str):
        if prop_name.startswith("AtomCount_"):
            symbol = prop_name.split("_")[-1].strip().upper()
            return sum(1 for atom in mol.GetAtoms() if atom.GetSymbol().upper() == symbol)
        if prop_name == "SAScore":
            return sascorer.calculateScore(mol)
        if prop_name == "BertzCT":
            return GraphDescriptors.BertzCT(mol)
        if prop_name == "QED":
            return QED.qed(mol)
        if hasattr(Descriptors, prop_name):
            return getattr(Descriptors, prop_name)(mol)
        return None

    def is_numerical(self, value) -> bool:
        if isinstance(value, (int, float)):
            return True
        try:
            float(str(value))
            return True
        except ValueError:
            return False

    def process_and_inject_properties(self, llm_extracted_json: dict) -> dict:
        soft_constrain = llm_extracted_json.get('soft_constrain', {})
        hard_constrain = llm_extracted_json.get('hard_constrain', [])

        for item in hard_constrain:
            name_val = item.get('name', '')
            if "[MANDATORY_" not in name_val and "[TARGETED_" not in name_val:
                if item.get('status') == 'must_have':
                    item['name'] = f"{name_val} [MANDATORY_STRUCTURAL_FEATURE_MUST_KEEP]"
                elif item.get('status') == 'must_not_have':
                    item['name'] = f"{name_val} [TARGETED_FOR_DELETION_AND_SCAFFOLD_HOPPING]"

        for prop_name, rules in soft_constrain.items():
            rdk_keyword = self.get_rdkit_keyword_from_llm(prop_name)
            if rdk_keyword == 'N/A':
                continue
            for i in range(len(rules)):
                if len(rules[i]) != 3:
                    continue
                operator, primary_value, smiles_context = rules[i]

                if self.is_numerical(primary_value):
                    if smiles_context != "N/A":
                        rules[i] = [operator, primary_value, "N/A"]
                        print(f"Hard-constraint isolated property '{prop_name}' entry [{i}] already has an explicit value; cleared trailing SMILES.")
                    continue

                if smiles_context != "N/A":
                    mol = Chem.MolFromSmiles(smiles_context)
                    if not mol:
                        continue
                    actual_value = self.get_actual_value(mol, rdk_keyword)
                    if actual_value is not None:
                        new_val_str = f"{actual_value:.2f}" if isinstance(actual_value, float) else str(actual_value)
                        rules[i] = [operator, new_val_str, "N/A"]
                        print(f"Injection + isolation succeeded for '{prop_name}' ({rdk_keyword}) entry [{i}] -> populated with ground-truth value {new_val_str} and cleared reference structure.")

        for prop_name, rules in soft_constrain.items():
            for i in range(len(rules)):
                if len(rules[i]) == 3:
                    _, primary_value, _ = rules[i]
                    if str(primary_value).lower() in ["smiles", "smarts"]:
                        print(f"📌 [Smart Retention] Property '{prop_name}' is an unnamed molecular topology reference; structure preserved intact for downstream analysis.")

        return llm_extracted_json


def run_properties_audit(decom_requirement: dict) -> dict:
    pipeline = CheminformaticsPipeline()
    final_perfect_json = pipeline.process_and_inject_properties(decom_requirement)
    print("\n--- 🧠 Final Output: Solid Multi-Molecule Reference Map Data ---")
    print(json.dumps(final_perfect_json, indent=2, ensure_ascii=False))
    return final_perfect_json
