import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("XTB_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import sys
import six
import argparse

sys.modules['rdkit.six'] = six
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

import property_auditor
import expert_consensus_2
import llm_client as LC

TASK_REGISTRY = {
    'qed': """
    
    QED (Quantitative Estimate of Drug-likeness) is a measure that quantifieshow
    'drug-like' a molecule is based on properties such as molecular weight,solubility,
    and the number of hydrogen bond donors and acceptors.We want to design a molecule that has high qed score.

    """
    ,

    'celecoxib_rediscovery':"""
    
    Celecoxib IUPAC name: 4-[5-(4-methylphenyl)-3-(trifluoromethyl)pyrazol-1-yl]benzenesulfonamide.

    def similarity(smiles: str, name: str, fp_type: str = 'ECFP4',
            rediscovery: bool = False) -> GoalDirectedBenchmark:
    category = 'rediscovery' if rediscovery else 'similarity'
    benchmark_name = f'{name} {category}'

    scoring_function = TanimotoScoringFunction(target=smiles, fp_type=fp_type, score_modifier=modifier)


    return GoalDirectedBenchmark(name=benchmark_name,
                                objective=scoring_function,
                                contribution_specification=specification)

    similarity(smiles='N/A', name='Celecoxib',
                fp_type='ECFP4', rediscovery=True)
    """
    
    ,
    "ranolazine_mpo":"""
    def ranolazine_mpo() -> GoalDirectedBenchmark:

    ranolazine = 'COc1ccccc1OCC(O)CN2CCN(CC(=O)Nc3c(C)cccc3C)CC2'

    similar_to_ranolazine = TanimotoScoringFunction(ranolazine, fp_type='AP')

    logP_under_4 = RdkitScoringFunction(descriptor=logP, score_modifier=MaxGaussianModifier(mu=7))

    tpsa_f = RdkitScoringFunction(descriptor=tpsa, score_modifier=MaxGaussianModifier(mu=95))

    fluorine = RdkitScoringFunction(descriptor=AtomCounter('F'), score_modifier=GaussianModifier(mu=1))

    optimize_ranolazine = GeometricMeanScoringFunction([similar_to_ranolazine, logP_under_4, fluorine, tpsa_f])


    return GoalDirectedBenchmark(name='Ranolazine MPO',
                                objective=optimize_ranolazine,
                                contribution_specification=specification,
                                starting_population=[ranolazine])
    """

    ,
    "deco_hop":"""
    def decoration_hop() -> GoalDirectedBenchmark:
    smiles = 'CCCOc1cc2ncnc(Nc3ccc4ncsc4c3)c2cc1S(=O)(=O)C(C)(C)C'
    #similar to pharmacophor
    pharmacophor_sim = TanimotoScoringFunction(smiles, fp_type='PHCO'
                                            )
    # change deco
    deco1 = SMARTSScoringFunction('CS([#6])(=O)=O', inverse=True)
    deco2 = SMARTSScoringFunction('[#7]-c1ccc2ncsc2c1', inverse=True)

    # keep scaffold
    scaffold = SMARTSScoringFunction('[#7]-c1n[c;h1]nc2[c;h1]c(-[#8])[c;h0][c;h1]c12', inverse=False)

    deco_hop1_fn = ArithmeticMeanScoringFunction([pharmacophor_sim, deco1, deco2, scaffold])


    return GoalDirectedBenchmark(name='Deco Hop',
                                objective=deco_hop1_fn,
                                contribution_specification=specification)



    """
    }


class AIMCC_Brain:
    def __init__(self, task_info: str, optimize_way: str):
        self.task_info = task_info
        self.optimize_way = optimize_way
        self.source_code = TASK_REGISTRY.get(task_info, f"Design a molecule optimizing {task_info}.")
        print(f"🛠️  Stage 1: Starting MolecularAudit -> {task_info}")
        #self.oracle = S2.MolecularAuditOracle(task_source_code=self.source_code)
        self.mission_structure = {}
        self.sorted_peroperties_data = {}

    def initialize_strategy(self):
        print(f"🛰️  Stage 2: Parsing chemical intent for task [{self.task_info}]...")
        #Hardcode the template so we don't have to regenerate it.
        mission_template={"qed":
            {
            "hard_constrain": [],
            "soft_constrain": {
                "qed": [
                [
                    ">=",
                    "N/A",
                    "N/A"
                ]
                ]
            }
            },"celecoxib_rediscovery":
            {
            "hard_constrain": [],
            "soft_constrain": {
                "Tanimoto similarity (ECFP4)": [
                [
                    ">=",
                    "Celecoxib",
                    "4-[5-(4-methylphenyl)-3-(trifluoromethyl)pyrazol-1-yl]benzenesulfonamide"
                ]
                ]
            }
            },"ranolazine_mpo":
            {
            "hard_constrain": [],
            "soft_constrain": {
                "similarity (Tanimoto, AP)": [
                [
                    ">=",
                    "ranolazine",
                    "COc1ccccc1OCC(O)CN2CCN(CC(=O)Nc3c(C)cccc3C)CC2"
                ]
                ],
                "logP": [
                [
                    ">=",
                    "7",
                    "N/A"
                ]
                ],
                "tpsa": [
                [
                    ">=",
                    "95",
                    "N/A"
                ]
                ],
                "fluorine_atom_count": [
                [
                    "==",
                    "1",
                    "N/A"
                ]
                ]
            }
            },"deco_hop":
            {
            "hard_constrain": [
                {
                "name": "scaffold [MANDATORY_STRUCTURAL_FEATURE_MUST_KEEP]",
                "smiles": "[#7]-c1n[c;h1]nc2[c;h1]c(-[#8])[c;h0][c;h1]c12",
                "iupac": "N/A",
                "status": "must_have"
                },
                {
                "name": "deco1 [TARGETED_FOR_DELETION_AND_SCAFFOLD_HOPPING]",
                "smiles": "CS([#6])(=O)=O",
                "iupac": "N/A",
                "status": "must_not_have"
                },
                {
                "name": "deco2 [TARGETED_FOR_DELETION_AND_SCAFFOLD_HOPPING]",
                "smiles": "[#7]-c1ccc2ncsc2c1",
                "iupac": "N/A",
                "status": "must_not_have"
                }
            ],
            "soft_constrain": {
                "pharmacophore similarity": [
                [
                    ">=",
                    "smiles",
                    "CCCOc1cc2ncnc(Nc3ccc4ncsc4c3)c2cc1S(=O)(=O)C(C)(C)C"
                ]
                ]
            }
            }}
        #self.mission_structure = self.oracle.get_structured_json()
        self.mission_structure = mission_template[self.task_info]

    def decompose_requirement(self, decom_requirement):
        property_result = property_auditor.run_properties_audit(decom_requirement)
        self.sorted_peroperties_data = property_result
        expert_consensus_2.run_sampling_summaries_for_task(
            task_name=self.task_info,
            stage0_input_data=self.sorted_peroperties_data,
            sample_counts=[1, 3, 5, 10, 20],
            repeats=5,
            output_dir="."
        )


def batch_run_tasks(task_list, optimize_way):
    for task_info in task_list:
        print(f"\n{'='*50}\n🔥 Stage 2 Summary Task: {task_info}\n{'='*50}")
        brain = AIMCC_Brain(task_info, optimize_way)
        brain.initialize_strategy()
        brain.decompose_requirement(brain.mission_structure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2: Load all subtask 20-expert files and run sampling summaries.")
    parser.add_argument('--api_key', type=str, nargs='+', required=True)
    parser.add_argument('--my_tasks', type=str, nargs='+', required=True)
    parser.add_argument('--optimize_way', type=str, default="maximum", choices=["maximum", "minimum"])
    parser.add_argument('--token_limit_per_key', type=int, nargs='+', default=[500_000])
    parser.add_argument('--audit_model', type=str, default="gpt-4.1")
    parser.add_argument('--evo_model', type=str, default="google/gemma-4-31b-it")
    parser.add_argument('--audit_in_price', type=float, default=2.00)
    parser.add_argument('--audit_out_price', type=float, default=8.00)
    parser.add_argument('--evo_in_price', type=float, default=0.15)
    parser.add_argument('--evo_out_price', type=float, default=0.60)
    args = parser.parse_args()

    LC.setup_models_and_pricing(
        audit_model=args.audit_model,
        evo_model=args.evo_model,
        audit_in_price=args.audit_in_price,
        audit_out_price=args.audit_out_price,
        evo_in_price=args.evo_in_price,
        evo_out_price=args.evo_out_price,
    )
    LC.setup_key_manager(api_keys=args.api_key, threshold=args.token_limit_per_key)
    batch_run_tasks(task_list=args.my_tasks, optimize_way=args.optimize_way)



# python 2_main_python_smiles_constrain_expert.py \
#   --api_key "your_API_KEY" \
#   --audit_model "gpt-4.1" \
#   --my_tasks celecoxib_rediscovery deco_hop qed ranolazine_mpo