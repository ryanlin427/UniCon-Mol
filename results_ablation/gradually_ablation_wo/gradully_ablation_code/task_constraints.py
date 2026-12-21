import os
import json
from typing import List, Dict, Optional, Any, Literal, Tuple
from rdkit import Chem
from rdkit.Chem import BRICS
from pydantic import BaseModel, Field, field_validator
import llm_client as LC


class hard_constrainItem(BaseModel):
    name: str = Field(default="N/A", description="The identifier or name of the molecule structure. Fill with 'N/A' if missing.")
    smiles: str = Field(default="N/A", description="The SMILES/SMARTS string of the structure. Fill with 'N/A' if missing.")
    iupac: str = Field(default="N/A", description="The IUPAC name of the structure. Fill with 'N/A' if missing.")
    status: Literal["must_have", "like", "not_like", "must_not_have"] = Field(
        description="Strictly classify structural requirements based on logic gates."
    )

    @field_validator('name', 'smiles', 'iupac', mode='before')
    @classmethod
    def convert_empty_to_na(cls, v: str) -> str:
        if v is None or (isinstance(v, str) and not v.strip()):
            return "N/A"
        return v


class ConstraintItem(BaseModel):
    operator: str = Field(description="The operator for the constraint, e.g., '==', '!=', '>=', '<=', '>', '<'.")
    value_or_molecule_name: str = Field(default="N/A", description="The target value OR molecule name. Fill with 'N/A' if missing.")
    smiles_or_IUPAC: str = Field(default="N/A", description="The SMILES string or IUPAC of the reference molecule. Fill with 'N/A' if missing.")

    @field_validator('value_or_molecule_name', 'smiles_or_IUPAC', mode='before')
    @classmethod
    def convert_empty_to_na(cls, v: str) -> str:
        if v is None or (isinstance(v, str) and not v.strip()):
            return "N/A"
        return v


class PropertyItem(BaseModel):
    property_name: str = Field(description="The name/key of the property, e.g., 'logP', 'tpsa', 'bertz'.")
    constraints: List[ConstraintItem] = Field(description="A list of constraints for this property.")

class ChemicalAnalysis(BaseModel):
    hard_constrain: List[hard_constrainItem] = Field(description="A list containing dictionaries of structured molecular optimization targets.")
    property_list: List[PropertyItem] = Field(alias="property", description="A list of properties, where each contains its name and a list of constraints.")

    @property
    def formatted_property(self) -> Dict[str, List[List[str]]]:
        result = {}
        for item in self.property_list:
            result[item.property_name] = [
                [c.operator, c.value_or_molecule_name, c.smiles_or_IUPAC]
                for c in item.constraints
            ]
        return result


class MolecularAuditOracle:
    def __init__(self, task_source_code: str, model: str = None):
        self.task_source = task_source_code
        # Reads the independently configured STAGE1_AUDIT_MODEL from For_LLM.py by default, while allowing external overrides.
        self.model = model if model is not None else LC.STAGE1_AUDIT_MODEL
        self.structured_data = None
        self.strategic_result = None

    def get_structured_json(self) -> dict:
        test_prompt="""

            You are an advanced expert knowledge graph builder and entity extraction compiler. 
            Your task is to map unstructured chemical requirements (which may be python code, natural language text, spreadsheets, or technical specs) into strict structured optimization targets. 
            You must prevent entity contamination by analyzing the FUNCTIONAL DESTINATION of each entity.

            Strictly enforce these generalized compilation rules:

            0. **Root Output JSON Structure**:
            - The output MUST be a strict JSON object containing exactly two root keys:
                * `"hard_constrain"`: A list of structural filters/scaffolds/decorations (`[]` if none).
                * `"soft_constrain"`: A dictionary (key-value mapping) where each key is a property/metric name string, and each value MUST be a list of 3-element tuples: `[[operator, primary_value, structure_or_nomenclature_context], ...]`.

            1. **Entity Disambiguation & Separation**:
            - A molecular structure or chemical entity (provided via SMILES, SMARTS, IUPAC, or a common name) can serve different operational roles. You must classify it based on its functional role in the task context, NOT its data type:
                * **Structural Target**: Any entity that defines a substructure match, core scaffold, structural alignment, or fragment-level structural filter for the candidate molecule itself MUST belong to the `hard_constrain` list.
                * **Property Reference**: If the molecule's structure is ONLY used as a comparative benchmark to calculate or define global chemical descriptor boundaries (such as logP, tpsa, weight, bertz, or whole-molecule continuous similarity metrics) for evaluating new candidates, it is a **Property Reference**.
                * **Complementary Partner**: An external counterpart, receptor protein, paired donor, acceptor, or host environment that interacts with the candidate to evaluate system-level performance (e.g., docking targets, bulk heterojunction pairs).
                * **Strict Isolation Rule**: Any entity acting ONLY as a Property Reference or a Complementary Partner **MUST NOT** be added to the `hard_constrain` list, and its literal structure/name **MUST NOT** be injected as a root-level key inside the JSON or `soft_constrain` dictionary.
            - **[CRITICAL - MAXIMIZE IDENTITY TRACING & RECURSIVE PIERCING]** When a property constraint or structural target references an entity, you MUST exhaustively trace its identity across the entire input text/code:
                * Look for chemical names, identifiers, annotations, variable declarations, or adjacent comments linked to that structure.
                * **[STANDARDIZED IDENTIFIER PRIORITY]** When an entity context provides both a broad descriptive name and an authoritative standardized accession token or database identifier (e.g., PDB ID, CAS number, UniProt ID), prioritize the standardized token as the core identifier, while retaining the descriptive name or verbatim text in the structure context field.
                * **[FOR CODE INPUTS - RECURSIVE UN-SHADOWING & STRUCTURE TRACING]** If a structure or target value is passed via an intermediate variable, generic placeholder, or property-derived variable (e.g., 'target', 'other_mol', 'target_logp', 'target_tpsa', 'mu_value'), you MUST execute a recursive un-shadowing logic. Do NOT stop at the intermediate assignment row. You MUST pierce through function calls (e.g., tracing back from wrapper calculations like `calculated_metric = descriptor_function(compound_variable)`) and climb up the execution flow or call hierarchy to capture the ultimate root physical chemical structure string (e.g., SMILES/SMARTS) and its clean compound entity name.
                * Treat "N/A" as an ABSOLUTE LAST RESORT for names. If there is even a subtle hint or identifier string associated with the molecule anywhere in the input, you MUST use it.

            2. **Property Condition Value Packaging Rules**:
            - To enforce format security and prevent downstream parsing errors, the value for each property inside the `soft_constrain` dictionary MUST be a list of 3-element tuples: `[operator, primary_value, structure_or_nomenclature_context]`.
            - The `operator` MUST be a standard logical or mathematical comparison operator: '==', '!=', '>=', '<=', '>', '<'.
            - **[SIMILARITY OPERATOR RIGID ALIGNMENT]** When evaluating a property related to molecule similarity or distance metrics (e.g., Tanimoto, Pharmacophore similarity, ECFP4 similarity):
                1. If the goal or modifier explicitly mandates to MAXIMIZE similarity, COUPLING with reference, or keeping proximity to the anchor, you MUST output the operator **'>='**.
                2. If the goal or modifier explicitly mandates to MINIMIZE similarity, AVOID overlap, BREAK intellectual property, or diversify away from the reference anchor, you MUST output the operator **'!='**.
                3. DO NOT switch between these two operators randomly based on surrounding 'must_have' or 'must_not_have' status. Look ONLY at the mathematical optimization direction of that specific similarity objective.
            - [WARNING] DO NOT invent string operators or non-standard symbols like '~=' inside the soft_constrain constraints list.
            - **[STANDARD MODIFIER DEFINITIONS]** When evaluating common continuous scoring function modifiers in chemical code, map their mathematical logic directly to standard operators based on their real filtering intent:
                1. **MaxGaussianModifier / MaxModifier / Maximize**: These modifiers reward values that are ABOVE a threshold (keeping the score at 1.0 when X >= mu and penalizing when X < mu). Therefore, the correct mathematical operator is **'>='**.
                2. **MinGaussianModifier / MinModifier / Minimize / More Negative Binding Affinity**: These modifiers reward values that are BELOW a threshold (keeping the score at 1.0 when X <= mu and penalizing when X > mu, or targeting stronger negative binding energies). Therefore, the correct mathematical operator is **'<='**.
                3. **GaussianModifier / Central Target / Target Range**: These modifiers reward values centered precisely around a target peak point or range (penalizing when X moves away in either direction). Therefore, the correct mathematical operator is **'=='**.
                4. **Zero-Value Inversion (`!=`)**: If a similarity, distance, or reference-matching modifier specifies a target peak, baseline, or center point (e.g., mu) exactly equal to `0` or `0.0` (indicating the goal is to completely minimize similarity or avoid matching that reference entity), the intended constraint is Not-Equal. You MUST use the operator **'!='**.
            
            - **[CONTEXTUAL KEY CONVENTIONS]**:
                1. **Interactive / Paired Roles**: When designing a candidate to function as a specific role alongside a complementary partner, first identify the goal is design donor or acceptor. Then format the key as: ` (design a doner/acceptor for  )`, and prefix the partner's name in the tuple with ` `.
                2. Application / Scope Context:
                - When an optimization property is explicitly designated for an overarching operational domain, external system, or targeted application, format the key as: <property_name> (for <application_context>).
                - [SCOPE HIERARCHY RULE]: Always extract the highest-level operational or system-level objective described in the task. Do NOT use internal computational parameters, intermediate physical/electronic states, calculation methods, or transition modes as the scope.
                3. **Standard Descriptors & Comparisons**: For universal descriptors (e.g., general logP, MW, standard SAscore), keep the property key concise without qualification.

            - **[LITERAL FIDELITY & NO HALLUCINATED CONVERSION]**:
                * For the third element (`structure_or_nomenclature_context`), preserve the exact literal structure string (SMILES, SMARTS, or IUPAC) provided in the input. DO NOT guess or hallucinate SMILES if not explicitly present.
            - [CRITERIA] If any field within the tuple is missing, unknown, or not applicable, you MUST explicitly fill it with the string "N/A" instead of an empty string. Every tuple MUST maintain a strict length of 3.
            - Map your analysis across these 5 abstract cases:
                * **Case A: Pure Numerical Constraints** -> Map as `["<operator>", "<numerical_value>", "N/A"]`.
                * **Case B: Relational Reference Targets (Similarity / Distance / Interaction)** -> Map as `["<operator>", "<reference_name>", "<reference_structure_string>"]`.
                * **Case C: Descriptor Derived from Reference Molecule (Uncomputed Numerical Value)** -> When a numerical descriptor target is dynamically calculated from a reference entity (e.g., `target = descriptor(mol)`), the scalar value is pending computation: Map as `["<operator>", "N/A", "<reference_structure_string>"]`.
                * **Case D: Anonymous References (Truly no name hints exist, only structure)** -> Map as `["<operator>", "N/A", "<structure_string>"]`.
                * **Case E: Virtual / Formula / Abstract Targets (Composition, Isomers, Elements)** -> Map as `["<operator>", "<formula_or_target_token>", "N/A"]`.

            3. **hard_constrain & soft_constrain Rules**:
            - `hard_constrain`: Molecules or fragments that represent smarts, scaffold, decoration, substructure, or structural filters for the candidate molecule itself, and no Gussian or tanimoto similarity with it, will be categorize in `hard_constrain`.
                * [CRITICAL] Molecules that only serve as global starting points (e.g., 'starting_population', 'seed_molecules'), generic reference compounds for calculating whole-molecule similarity scores, or external complementary partners MUST NOT be placed in the `hard_constrain` list. Their `hard_constrain` list MUST remain an empty array `[]` if no sub-component or fragment filters are defined for the candidate itself.
            - `soft_constrain`: Identify property keys (e.g., logP, MW, or contextual metric keys). Value for each property MUST be a LIST of the 3-element condition tuples defined above.
        """
        # Handle structured calls uniformly via For_LLM and tag role_stage="audit" to apply the dedicated 4.1 pricing tier.
        parsed_obj = LC.run_LLM_parse(
            system_prompt=test_prompt,
            user_prompt=self.task_source,
            response_format=ChemicalAnalysis,
            temp=0.0,
            model=self.model,
            role_stage="audit"
        )

        final_output = {
            "hard_constrain": [item.model_dump() for item in parsed_obj.hard_constrain],
            "soft_constrain": parsed_obj.formatted_property
        }
        return final_output


class FragmentMetalogician:
    def __init__(self, optimize_way: str):
        self.fragment_data = {}
        self.optimize_way = optimize_way

    def update_knowledge(self, smiles: str, new_score: float):
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            try:
                frags = set(BRICS.BRICSDecompose(mol))
                for atom in mol.GetAtoms():
                    if atom.GetSymbol() != "C":
                        frags.add(f"[{atom.GetSymbol()}]")
                for f in frags:
                    if f not in self.fragment_data:
                        self.fragment_data[f] = {'count': 0, 'total_score': 0.0}
                    self.fragment_data[f]['count'] += 1
                    self.fragment_data[f]['total_score'] += new_score
            except Exception:
                pass

    def get_reliable_fragments(self, optimize_way: str) -> str:
        if not self.fragment_data:
            return "No experience yet."
        if optimize_way == "minimum":
            scored = sorted(
                [(f, d['total_score'] / d['count']) for f, d in self.fragment_data.items()],
                key=lambda x: x[1]
            )[:10]
            return "Proven Motifs: " + ", ".join([f"{f}({a:+.3f})" for f, a in scored])
        elif optimize_way == "maximum":
            scored = sorted(
                [(f, d['total_score'] / d['count']) for f, d in self.fragment_data.items()],
                key=lambda x: x[1],
                reverse=True
            )[:10]
            return "Proven Motifs: " + ", ".join([f"{f}({a:+.3f})" for f, a in scored])
        return "No experience yet."
