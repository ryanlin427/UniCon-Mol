import os


os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("XTB_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import csv
import sys
import six
import argparse
import json
import time
import re
import warnings
sys.modules['rdkit.six'] = six
from rdkit import Chem,RDLogger
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)
import task_constraints as TC
import property_auditor
import expert_consensus
import llm_client as LC
from benchmark_evaluator import UniversalEvaluator, Gateway

elite_pool = list()
last_correct_smiles = None
last_total_score = None
last_break_score = dict()

TASK_REGISTRY = {
    

    'tartarus_pce_pcbm':"""
    design of a small organic donor molecule to be used with [6,6]-phenyl-C61-butyric acid methyl ester (PCBM) as acceptor in a bulk heterojunction device
    """
    ,
    'tartarus_pce_pcdtbt':"""
    design of a small organic acceptor molecule to be used in bulk heterojunction devices with poly[N-90-heptadecanyl-2,7-carbazole-alt-5,5-(40,70-di-2-thienyl-20,10,30-benzothiadiazole)] (PCDTBT) as a donor
    """
    ,
    'tartarus_tadf_st':"""
    Design an organic emissive molecule for TADF OLEDs, minimizing the singlet-triplet gap of it, subject to an SAscore <= 4.5.
    """
    ,
    'tartarus_tadf_osc':"""
    Design an organic emissive molecule for TADF OLEDs, maximizing the oscillator strength between the first excited singlet and ground state of it, subject to an SAscore <= 4.5.

    """
    ,

    'tartarus_docking_1syh':"""
    Design a small molecule targeting the ionotropic glutamate receptor (PDB: 1SYH) associated with neurological and psychiatric diseases.
    (where a more negative value indicates stronger binding affinity)
    """
    ,
    'tartarus_docking_4lde':"""
    Design a small molecule targeting the $\beta_2$-adrenoceptor GPCR (PDB: 4LDE) to modulate adrenaline binding for muscle relaxation and bronchodilation.
    (where a more negative value indicates stronger binding affinity)
    """
    ,
    'tartarus_docking_6y2f':"""
    Design a small molecule inhibitor targeting the SARS-CoV-2 main protease (PDB: 6Y2F) to disrupt viral RNA translation.
    (where a more negative value indicates stronger binding affinity)
    """
    ,

    'qed': """
    
    QED (Quantitative Estimate of Drug-likeness) is a measure that quantifieshow
    'drug-like' a molecule is based on properties such as molecular weight,solubility,
    and the number of hydrogen bond donors and acceptors.We want to design a molecule that has high qed score.

    """
    ,
    'drd2': """
    Dopamine receptor D2 (DRD2) is a receptor involved in the modulation of neurotransmission
    and is a target for various psychiatric and neurological disorders. We want to design a molecule that has high drd2 score.
    
    """
    ,

    'gsk3b': """

    Glycogen synthase kinase 3 beta, also known as GSK3β, is an enzyme that in humans is 
    encoded by the GSK3β gene. Abnormal regulation and expression of GSK3β is associated with an
    increased susceptibility towards bipolar disorder. The oracle is a random forest classifer using ECFP6 fingerprints. 
    We want to design a molecule that has high gsk3b score.


    """
    ,

    'jnk3': """
    c-Jun N-terminal kinase 3 (JNK3) is a kinase involved in stress signaling and
    is targeted for neuroprotection in diseases like Alzheimer's.Introducing small polar
    or electronegative groups can enhance binding affinity to JNK3.
    We want to design a molecule that has high jnk3 score.
    """
    ,

    'mestranol_similarity':"""
    
    Mestranol IUPAC name: (8R,9S,13S,14S,17R)-17-ethynyl-3-methoxy-13-methyl-7,8,9,11,12,14,15,16-octahydro-6H-cyclopenta[a]phenanthren-17-ol.

    def similarity(smiles: str, name: str, fp_type: str = 'ECFP4',
            rediscovery: bool = False) -> GoalDirectedBenchmark:
    category = 'rediscovery' if rediscovery else 'similarity'
    benchmark_name = f'{name} {category}'

    scoring_function = TanimotoScoringFunction(target=smiles, fp_type=fp_type, score_modifier=modifier)


    return GoalDirectedBenchmark(name=benchmark_name,
                                objective=scoring_function,
                                contribution_specification=specification)

        similarity(smiles='N/A', name='Mestranol',
                fp_type='AP')
    
    """
    ,
    
    'albuterol_similarity':"""
    
    Albuterol IUPAC name: 4-[2-(tert-butylamino)-1-hydroxyethyl]-2-(hydroxymethyl)phenol.

    def similarity(smiles: str, name: str, fp_type: str = 'ECFP4',
            rediscovery: bool = False) -> GoalDirectedBenchmark:
    category = 'rediscovery' if rediscovery else 'similarity'
    benchmark_name = f'{name} {category}'

    scoring_function = TanimotoScoringFunction(target=smiles, fp_type=fp_type, score_modifier=modifier)


    return GoalDirectedBenchmark(name=benchmark_name,
                                objective=scoring_function,
                                contribution_specification=specification)

    similarity(smiles='N/A', name='Albuterol',
                fp_type='FCFP4')
    
    """
    ,

    'thiothixene_rediscovery':"""

    Thiothixene IUPAC name: (9Z)-N,N-dimethyl-9-[3-(4-methylpiperazin-1-yl)propylidene]thioxanthene-2-sulfonamide.    
    
    def similarity(smiles: str, name: str, fp_type: str = 'ECFP4',
            rediscovery: bool = False) -> GoalDirectedBenchmark:
    category = 'rediscovery' if rediscovery else 'similarity'
    benchmark_name = f'{name} {category}'

    scoring_function = TanimotoScoringFunction(target=smiles, fp_type=fp_type, score_modifier=modifier)


    return GoalDirectedBenchmark(name=benchmark_name,
                                objective=scoring_function,
                                contribution_specification=specification)

    similarity(smiles='N/A', name='Thiothixene',
                fp_type='ECFP4', rediscovery=True)
    
    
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
    'troglitazone_rediscovery':"""

    Troglitazone IUPAC name: 5-[[4-[(6-hydroxy-2,5,7,8-tetramethyl-3,4-dihydrochromen-2-yl)methoxy]phenyl]methyl]-1,3-thiazolidine-2,4-dione.
    
    def similarity(smiles: str, name: str, fp_type: str = 'ECFP4',
            rediscovery: bool = False) -> GoalDirectedBenchmark:
    category = 'rediscovery' if rediscovery else 'similarity'
    benchmark_name = f'{name} {category}'

    scoring_function = TanimotoScoringFunction(target=smiles, fp_type=fp_type, score_modifier=modifier)


    return GoalDirectedBenchmark(name=benchmark_name,
                                objective=scoring_function,
                                contribution_specification=specification)
    
    
    similarity(smiles='N/A', name='Troglitazone',
        fp_type='ECFP4', rediscovery=True)
    
    """
    ,

    'osimertinib_mpo':"""
    def hard_osimertinib(mean_cls=GeometricMeanScoringFunction) -> GoalDirectedBenchmark:
    smiles = 'COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc2nccc(n2)c3cn(C)c4ccccc34'

    similar_to_osimertinib = TanimotoScoringFunction(smiles, fp_type='FCFP4')

    but_not_too_similar = TanimotoScoringFunction(smiles, fp_type='ECFP6',
                                                score_modifier=MinGaussianModifier(mu=0.85))

    tpsa_over_100 = RdkitScoringFunction(descriptor=tpsa,
                                        score_modifier=MaxGaussianModifier(mu=100))

    logP_scoring = RdkitScoringFunction(descriptor=logP,
                                        score_modifier=MinGaussianModifier(mu=1))

    make_osimertinib_great_again = mean_cls(
        [similar_to_osimertinib, but_not_too_similar, tpsa_over_100, logP_scoring])



    return GoalDirectedBenchmark(name='Osimertinib MPO',
                                objective=make_osimertinib_great_again,
                                contribution_specification=specification)
    """
    ,
    
    "fexofenadine_mpo": """
    def hard_fexofenadine(mean_cls=GeometricMeanScoringFunction) -> GoalDirectedBenchmark:
    smiles = 'CC(C)(C(=O)O)c1ccc(cc1)C(O)CCCN2CCC(CC2)C(O)(c3ccccc3)c4ccccc4'
    
    similar_to_fexofenadine = TanimotoScoringFunction(smiles, fp_type='AP')
    tpsa_over_90 = RdkitScoringFunction(descriptor=tpsa,
                                        score_modifier=MaxGaussianModifier(mu=90))
    logP_under_4 = RdkitScoringFunction(descriptor=logP,
                                        score_modifier=MinGaussianModifier(mu=4))
    optimize_fexofenadine = mean_cls(
        [similar_to_fexofenadine, tpsa_over_90, logP_under_4])

    return GoalDirectedBenchmark(name='Fexofenadine MPO',
                                objective=optimize_fexofenadine,
                                contribution_specification=specification)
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
    "perindopril_mpo":"""
    def perindopril_rings() -> GoalDirectedBenchmark:
    # perindopril with two aromatic rings
    perindopril = TanimotoScoringFunction('O=C(OCC)C(NC(C(=O)N1C(C(=O)O)CC2CCCCC12)C)CCC',
                                        fp_type='ECFP4')
    arom_rings = RdkitScoringFunction(descriptor=num_aromatic_rings,
                                    score_modifier=GaussianModifier(mu=2))


    return GoalDirectedBenchmark(name='Perindopril MPO',
                                objective=GeometricMeanScoringFunction([perindopril, arom_rings]),
                                contribution_specification=specification)
    """
    ,
    "amlodipine_mpo":"""
    def amlodipine_rings() -> GoalDirectedBenchmark:
    # amlodipine with 3 rings
    amlodipine = TanimotoScoringFunction(r'Clc1ccccc1C2C(=C(/N/C(=C2/C(=O)OCC)COCCN)C)\C(=O)OC', fp_type='ECFP4')
    rings = RdkitScoringFunction(descriptor=num_rings,
                                score_modifier=GaussianModifier(mu=3))


    return GoalDirectedBenchmark(name='Amlodipine MPO',
                                objective=GeometricMeanScoringFunction([amlodipine, rings]),
                                contribution_specification=specification)
    """
    ,
    "sitagliptin_mpo": """
    def sitagliptin_replacement() -> GoalDirectedBenchmark:
    # Find a molecule dissimilar to sitagliptin, but with the same properties
    smiles = 'Fc1cc(c(F)cc1F)CC(N)CC(=O)N3Cc2nnc(n2CC3)C(F)(F)F'
    sitagliptin = Chem.MolFromSmiles(smiles)
    target_logp = logP(sitagliptin)
    target_tpsa = tpsa(sitagliptin)

    similarity = TanimotoScoringFunction(smiles, fp_type='ECFP4',
                                        score_modifier=GaussianModifier(mu=0))
    lp = RdkitScoringFunction(descriptor=logP,
                            score_modifier=GaussianModifier(mu=target_logp))
    tp = RdkitScoringFunction(descriptor=tpsa,
                            score_modifier=GaussianModifier(mu=target_tpsa))
    isomers = IsomerScoringFunction('C16H15F6N5O')



    return GoalDirectedBenchmark(name='Sitagliptin MPO',
                                objective=GeometricMeanScoringFunction([similarity, lp, tp, isomers]),
                                contribution_specification=specification)
    """
    ,
    "zaleplon_mpo":"""
    def zaleplon_with_other_formula() -> GoalDirectedBenchmark:
    # zaleplon_with_other_formula with other formula
    zaleplon = TanimotoScoringFunction('O=C(C)N(CC)C1=CC=CC(C2=CC=NC3=C(C=NN23)C#N)=C1',
                                    fp_type='ECFP4')
    formula = IsomerScoringFunction('C19H17N3O2')



    return GoalDirectedBenchmark(name='Zaleplon MPO',
                                objective=GeometricMeanScoringFunction([zaleplon, formula]),
                                contribution_specification=specification)
    """
    ,
    'median1':"""  
    def median_camphor_menthol(mean_cls=GeometricMeanScoringFunction) -> GoalDirectedBenchmark:
    t_camphor = TanimotoScoringFunction('CC1(C)C2CCC1(C)C(=O)C2', fp_type='ECFP4')
    t_menthol = TanimotoScoringFunction('CC(C)C1CCC(C)CC1O', fp_type='ECFP4')
    median = mean_cls([t_menthol, t_camphor])


    return GoalDirectedBenchmark(name='Median molecules 1',
                                objective=median,
                                contribution_specification=specification)
    """
    ,
    "median2":"""
    def median_tadalafil_sildenafil() -> GoalDirectedBenchmark:
    # median mol between tadalafil and sildenafil
    m1 = TanimotoScoringFunction('O=C1N(CC(N2C1CC3=C(C2C4=CC5=C(OCO5)C=C4)NC6=C3C=CC=C6)=O)C' , fp_type='ECFP6')
    m2 = TanimotoScoringFunction('CCCC1=NN(C2=C1N=C(NC2=O)C3=C(C=CC(=C3)S(=O)(=O)N4CCN(CC4)C)OCC)C', fp_type='ECFP6')
    median = GeometricMeanScoringFunction([m1, m2])


    return GoalDirectedBenchmark(name='Median molecules 2',
                                objective=median,
                                contribution_specification=specification)
    """
    ,
    'isomers_c7h8n2o2':"""
    def isomers_c7h8n2o2(mean_function='geometric') -> GoalDirectedBenchmark:
    "
    Benchmark to try and get isomers for C7H8N2O2.

    Args:
        mean_function: 'arithmetic' or 'geometric'
    "



    return GoalDirectedBenchmark(name='C7H8N2O2',
                                objective=IsomerScoringFunction('C7H8N2O2', mean_function=mean_function),
                                contribution_specification=specification)
    """
    ,
    'isomers_c9h10n2o2pf2cl':"""
    def isomers_c9h10n2o2pf2cl(mean_function='geometric', n_samples=250) -> GoalDirectedBenchmark:
    "
    Benchmark to try and get isomers for C9H10N2O2PF2Cl.

    Args:
        mean_function: 'arithmetic' or 'geometric'
    "


    return GoalDirectedBenchmark(name='C9H10N2O2PF2Cl',
                                objective=IsomerScoringFunction('C9H10N2O2PF2Cl', mean_function=mean_function),
                                contribution_specification=specification)
    """
    ,
    "valsartan_smarts":"""
    def smarts_with_other_target(smarts: str, other_molecule: str) -> ScoringFunction:
    smarts_scoring_function = SMARTSScoringFunction(target=smarts)
    other_mol = Chem.MolFromSmiles(other_molecule)
    target_logp = logP(other_mol)
    target_tpsa = tpsa(other_mol)
    target_bertz = bertz(other_mol)

    lp = RdkitScoringFunction(descriptor=logP,
                            score_modifier=GaussianModifier(mu=target_logp))
    tp = RdkitScoringFunction(descriptor=tpsa,
                            score_modifier=GaussianModifier(mu=target_tpsa))
    bz = RdkitScoringFunction(descriptor=bertz,
                            score_modifier=GaussianModifier(mu=target_bertz))

    return GeometricMeanScoringFunction([smarts_scoring_function, lp, tp, bz])


    def valsartan_smarts() -> GoalDirectedBenchmark:
    # valsartan smarts with sitagliptin properties
    sitagliptin_smiles = 'NC(CC(=O)N1CCn2c(nnc2C(F)(F)F)C1)Cc1cc(F)c(F)cc1F'
    valsartan_smarts = 'CN(C=O)Cc1ccc(c2ccccc2)cc1'
    return GoalDirectedBenchmark(name='Valsartan SMARTS',
                                objective=smarts_with_other_target(valsartan_smarts, sitagliptin_smiles),
                                contribution_specification=specification)
    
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
    ,
    "scaffold_hop":"""
    def scaffold_hop() -> GoalDirectedBenchmark:
    "
    Keep the decoration, and similarity to start point, but change the scaffold.
    "

    smiles = 'CCCOc1cc2ncnc(Nc3ccc4ncsc4c3)c2cc1S(=O)(=O)C(C)(C)C'

    pharmacophor_sim = TanimotoScoringFunction(smiles, fp_type='PHCO',
                                            )

    deco = SMARTSScoringFunction('[#6]-[#6]-[#6]-[#8]-[#6]~[#6]~[#6]~[#6]~[#6]-[#7]-c1ccc2ncsc2c1', inverse=False)

    # anti scaffold
    scaffold = SMARTSScoringFunction('[#7]-c1n[c;h1]nc2[c;h1]c(-[#8])[c;h0][c;h1]c12', inverse=True)

    scaffold_hop_obj = ArithmeticMeanScoringFunction([pharmacophor_sim, deco, scaffold])



    return GoalDirectedBenchmark(name='Scaffold Hop',
                                objective=scaffold_hop_obj,
                                contribution_specification=specification)
    """
    }


def _extract_smiles_from_output(raw_text: str) -> str:
    if not raw_text:
        return ""
    match = re.search(r"(?:RESULT_SMILES|SMILES)\s*:\s*`?\[?([^\s\]`]+)\]?`?", raw_text)
    if match:
        return match.group(1).strip()
    return ""


class Unicon_Brain:
    def __init__(self, task_info: str, optimize_way: str):
        self.task_info = task_info
        self.optimize_way = optimize_way
        self.source_code = TASK_REGISTRY.get(task_info, f"Design a molecule optimizing {task_info}.")

        print(f"🛠️  Stage 1: Starting MolecularAudit (Identity Mapping) -> {task_info}")
        self.oracle = TC.MolecularAuditOracle(task_source_code=self.source_code)
        self.metalogician = TC.FragmentMetalogician(optimize_way=self.optimize_way)
        self.mission_structure = {}
        self.identity_map_structure = {}
        self.sorted_peroperties_data = {}

    def initialize_strategy(self):
        print(f"🛰️  Stage 2: Parsing chemical intent for task [{self.task_info}]...")
        self.mission_structure = self.oracle.get_structured_json()

    def decompose_requirement(self, decom_requirement):
        property_result = property_auditor.run_properties_audit(decom_requirement)
        self.sorted_peroperties_data = property_result

        structure_result = expert_consensus.execute_molecular_pipeline(
            stage0_input_data=self.sorted_peroperties_data,
            num_experts=10
        )
        self.identity_map_structure = structure_result

    def run_evolution_step(self, current_parent_smiles, all_score, divid_score, current_gen, max_gen, optimize_way):
        global last_correct_smiles, last_total_score, last_break_score

        if optimize_way == "minimum":
            for_system_prompt = "MINIMIZATION (lower values represent better performance)"
        elif optimize_way == "maximum":
            for_system_prompt = "MAXIMIZATION (higher values represent better performance)"
        else:
            raise ValueError(f"wrong optimization: {optimize_way}")

        MUTATION_Universal_SYSTEM_PROMPT = f"""
            You are an expert medicinal chemist specializing in directed molecular evolution, fragment-based drug design (FBDD), and scaffold hopping. Propose a novel, chemically valid, and synthetically accessible molecule (Canonical SMILES) by executing the following workflow on the user's JSON payload:

                1. Target Constraints: Inspect "Original_Task_Constraints" and "Strategic_Optimization_Map". Strictly enforce all mandatory structural laws and hard exclusion zones as invariant baselines.
                2. Gap Analysis (Goal: {for_system_prompt}): Evaluate "Current_Generation_Context" -> "Current_Molecule_Scores". Identify underperforming metrics and cross-reference "Strategic_Optimization_Map" to determine necessary functional group, polar atom, or steric modifications.
                3. Fragment Recombination: Analyze "Current_Generation_Context" -> "BRICS_Prioritized_Positive_Fragments" and "Current_Top_Scoring_Molecules_List". Identify privileged motifs/linkers and graft or mutate them onto the scaffold of "Current_Molecule_SMILES" to rescue weak properties while preserving key features.
                4. Chemical Feasibility & Evaluation Efficiency: Strictly enforce valence rules and avoid reactive or unstable moieties. To minimize downstream oracle evaluation time, practice strict atom economy: avoid redundant heavy atoms, long flexible chains, excessive rotatable bonds, bloated rings, or disconnected counterions that increase computational cost without directly improving the target metrics.
                
                ### Output Constraints
                Before the SMILES, output exactly three compact lines identifying the edits, then the result:
                TARGET_GAP: [metric gap and missing property]
                MODIFICATIONS: [specific fragment/group replacements and retained motifs]
                RESULT_SMILES: [NEW_SMILES]
        """


        if not current_parent_smiles or all_score in (None, "N/A"):
            current_parent_smiles = last_correct_smiles
            all_score = last_total_score if last_total_score is not None else 0.0
            divid_score = last_break_score
        else:
            last_correct_smiles = current_parent_smiles
            last_total_score = all_score
            last_break_score = divid_score

        properties = self.sorted_peroperties_data.get("soft_constrain", {})
        index_list = []
        for key, big_list in properties.items():
            if "similarity" in key:
                for idx, sub_list in enumerate(big_list):
                    if sub_list and sub_list[0] == "!=":
                        index_list.append(idx)

        updated_dict = {}
        target_counter = 0
        safe_divid_score = divid_score if isinstance(divid_score, dict) else {}
        for key, value in safe_divid_score.items():
            if "TanimotoScoringFunction" in key:
                if target_counter in index_list:
                    new_key = "molecular_novelty_score"
                else:
                    new_key = key
                target_counter += 1
            else:
                new_key = key
            updated_dict[new_key] = value

        real_brics_list = self.metalogician.get_reliable_fragments(optimize_way)

        if current_gen % 2 == 0 and current_gen > 0:
            brics_input = real_brics_list if real_brics_list else "N/A"
            top_list_input = elite_pool if elite_pool else "N/A"
            search_mode = 0
            print("📈 [exploitation Mode] This generation provides BRICS and high-scoring templates to guide SAR toward precise convergence.")
        else:
            brics_input, top_list_input = "N/A", "N/A"
            search_mode = 1
            print("🎲 [Exploration Mode] This generation forcibly clears the dominance list to encourage bold, random innovation.")

        if optimize_way == "minimum":
            remarks = "SCORE lower is better, lower means closer to the desired performance."
        else:
            remarks = "SCORE higher is better, higher means closer to the desired performance."
        if "tartarus" not in self.task_info:
            remarks = "SCORE between 0 to 1, closer to 1 means closer to the desired performance."

        mutation_payload = {
            "Current_Generation_Context": {
                "Current_Molecule_SMILES": current_parent_smiles if current_parent_smiles else "N/A",
                "Current_Molecule_Scores": {
                    "Total_Score": all_score,
                    "Score_Details": updated_dict,
                    "remarks": remarks
                },
                "BRICS_Prioritized_Positive_Fragments": brics_input,
                "Current_Top_Scoring_Molecules_List": top_list_input
            },
            "Strategic_Optimization_Map": self.identity_map_structure,
            "Original_Task_Constraints": self.sorted_peroperties_data
        }
        if current_gen == max_gen:
            print(json.dumps(mutation_payload, indent=4, ensure_ascii=False, default=str))

        tempe = 0.8 if search_mode == 1 else 0.6
        raw_output_smiles = LC.run_LLM(
            system_prompt=MUTATION_Universal_SYSTEM_PROMPT,
            user_prompt=json.dumps(mutation_payload, ensure_ascii=False),
            temp=tempe
        )

        new_smiles = _extract_smiles_from_output(raw_output_smiles)
        if new_smiles:
            return new_smiles, ("explore" if search_mode == 1 else "exploit")

        print("No result")
        return "", ("explore" if search_mode == 1 else "exploit")

    def backup_fix_step(self, mode_for_fix, for_fix_smiles, gateway):
        fixed_SMILES_result = ""
        if mode_for_fix == "INVALID_SMILES":
            fix_system_prompt="""
                You are a computational chemist. Given an invalid or malformed SMILES string, do not simply patch the syntax errors. Instead, analyze and extract the intended key structural components (e.g., scaffolds, functional groups, ring systems, or pharmacophores) implied by the input, and design a chemically valid, realistic new molecule incorporating those identified features.

                ### Output Constraints
                - You must write a brief, professional chemical analysis explaining your structural modification rationale first.
                - At the very end of your response, you MUST output the final molecule in the exact format requested, with NO markdown formatting, NO code blocks, and NO extra text on that line.

                FORMAT: RESULT_SMILES: [NEW_SMILES]
            """
            fix_user_prompt=f"""
               Input SMILES: {for_fix_smiles}

                Please analyze the structural motifs, rings, and functional groups implied in this malformed SMILES, 
                and generate a new, chemically valid molecule that captures these structural elements following the output constraints. 
            """
            fixed_SMILES_result = LC.run_LLM(
                system_prompt=fix_system_prompt,
                user_prompt=fix_user_prompt,
                temp=0.4
            )
        elif mode_for_fix == "DUPLICATE_REJECTED":
            avoid_constraint_block = ""
            if hasattr(gateway, "last_duplicate_prompt") and gateway.last_duplicate_prompt:
                avoid_constraint_block = f"""
                ### Negative Constraints (Molecules to AVOID)
                {gateway.last_duplicate_prompt}
                """
                gateway.last_duplicate_prompt = ""

            mission_require_to_follow = f"""
            ### Mission details require to follow
            {self.sorted_peroperties_data}
            """
            fix_system_prompt = """
            You are a medicinal chemist. Given a valid molecule that duplicates an existing entry, make minor structural modifications (e.g., small substituent changes, bioisosteres, or heteroatom swaps) to create a novel, chemically valid analog while keeping the core scaffold intact.
            CRITICAL: You must strictly AVOID regenerating the duplicate molecule and any other listed neighboring explored structures.

            ### Output Constraints
            - You must write a brief, professional chemical analysis explaining your structural modification rationale first.
            - At the very end of your response, you MUST output the final molecule in the exact format requested, with NO markdown formatting, NO code blocks, and NO extra text on that line.

            FORMAT: RESULT_SMILES: [NEW_SMILES]
            """
            fix_user_prompt = f"""
            This molecule is chemically valid but DUPLICATES an existing record:
            Input SMILES: {for_fix_smiles}
            {avoid_constraint_block}
            {mission_require_to_follow}
            Please propose a slight structural tweak to create a novel analog that is NOT in the avoided list, and be sure to follow the mission details. Output the new SMILES following the constraints.
            """
            fixed_SMILES_result = LC.run_LLM(
                system_prompt=fix_system_prompt,
                user_prompt=fix_user_prompt,
                temp=0.8
            )
        else:
            print(f"Warning: Unknown mode_for_fix: {mode_for_fix}")

        new_smiles = _extract_smiles_from_output(fixed_SMILES_result)
        if new_smiles:
            return new_smiles, "middle"

        print("No result")
        return "", "middle"


def run_universal_single_line_evolution(task_info: str, max_gen: int, optimize_way: str, diff_record:int):
    global elite_pool, last_correct_smiles, last_total_score, last_break_score

    LC.reset_token_records()
    elite_pool = []
    last_correct_smiles = None
    last_total_score = None
    last_break_score = {}

    brain = Unicon_Brain(task_info, optimize_way)
    brain.initialize_strategy()
    brain.decompose_requirement(brain.mission_structure)

    evaluator = UniversalEvaluator(task_name=task_info)
    current_parent_smiles = None
    best_smiles_overall = None
    current_gen = 1
    successful_molecules_count = 0
    total_score = None
    break_score = {}
    current_high_score = float("inf") if optimize_way == "minimum" else float("-inf")

    live_csv_filename = f"results_GPT4my_method_{task_info}_{diff_record}.csv"
    token_csv_filename = f"token_GPT4my_method_{task_info}_{diff_record}.csv"

    gateway = Gateway(
        evaluator=evaluator,
        max_generations=max_gen,
        output_csv=live_csv_filename,
        optimize_way=optimize_way
    )

    print(f"🚀 [Pipeline Started] Task: [{task_info}] | Target Generations: {max_gen}")

    while True:
        start_time = time.perf_counter()
        print(f"\n=================== 🧬 Generation {current_gen} ===================")
        try:
            num_fix = 0
            fix_mode = False
            status = "NOT_SMILES"
            validated_smiles = None
            should_stop = False

            while num_fix < 2:
                if fix_mode:
                    raw_mutated_output, for_explore_exploit = brain.backup_fix_step(
                        mode_for_fix=status,
                        for_fix_smiles=raw_mutated_output,
                        gateway=gateway
                    )
                else:
                    raw_mutated_output, for_explore_exploit = brain.run_evolution_step(
                        current_parent_smiles, total_score, break_score, current_gen, max_gen, optimize_way
                    )

                status, validated_smiles, total_score, break_score, should_stop = gateway.register_candidate(
                    raw_smiles=raw_mutated_output,
                    generation_num=current_gen,
                    for_explore_exploit=for_explore_exploit
                )

                if status in ("NOT_SMILES", "INVALID_CHEMISTRY"):
                    break
                elif status in ("INVALID_SMILES", "DUPLICATE_REJECTED"):
                    fix_mode = True
                elif status == "SUCCESS":
                    print(f"Generation {current_gen} successfully generated a novel molecule: {validated_smiles}")
                    current_parent_smiles = validated_smiles
                    successful_molecules_count += 1
                    break
                num_fix += 1

            if status == "SUCCESS":
                new_score = float(total_score)
                elite_pool.append({"smiles": validated_smiles, "score": new_score})
                elite_pool = list({v['smiles']: v for v in elite_pool}.values())

                if optimize_way == "minimum":
                    elite_pool = sorted(elite_pool, key=lambda x: x['score'])[:5]
                    if new_score < current_high_score:
                        current_high_score = new_score
                        best_smiles_overall = validated_smiles
                        brain.metalogician.update_knowledge(current_parent_smiles, new_score)
                        print("Evolution succeeded!")
                    else:
                        print("Score did not improve; will retry in the next round.")
                elif optimize_way == "maximum":
                    elite_pool = sorted(elite_pool, key=lambda x: x['score'], reverse=True)[:5]
                    if new_score > current_high_score:
                        current_high_score = new_score
                        best_smiles_overall = validated_smiles
                        brain.metalogician.update_knowledge(current_parent_smiles, new_score)
                        print("Evolution succeeded！")
                    else:
                        print("Score did not improve; will retry in the next round.")
                print(f"Current Best Score: {current_high_score:.4f} | Current Generation Score: {new_score:.4f}")

            execution_time = time.perf_counter() - start_time
            print(f"this smiles spend {execution_time:.2f} sec")
            print(f"📊 Current Progress: Completed Generations = {current_gen}/{max_gen} | Unique Molecules Captured = {successful_molecules_count}")

            if should_stop:
                break
            current_gen += 1

        except LC.AllKeysExhaustedError:
            print(f"🛑 [Safeguard] All API key quotas exhausted; terminating early at Generation {current_gen} and saving results!")
            break

    LC.export_token_csv(token_csv_filename)

    return {"name": task_info, "best_smiles": best_smiles_overall, "best_score": current_high_score}


def batch_run_tasks(task_list, max_gen, optimize_way,number_to_record):
    summary_results = []
    for task_info in task_list:
        for diff_record in number_to_record:
            print(f"\n{'='*50}\n🔥 Starting task: {task_info}_runs_{diff_record}\n{'='*50}")
            result = run_universal_single_line_evolution(task_info, max_gen, optimize_way,diff_record)
            summary_results.append(result)

    print(f"\n{'='*20} Batch Task Summary {'='*20}")
    for res in summary_results:
        print(f"📌 {res['name']}: Best Score = {res['best_score']:.4f} | SMILES = {res['best_smiles']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Receive tasks, API keys, models, and pricing configurations from a Jobfile")
    parser.add_argument('--api_key', type=str, nargs='+', required=True, help="List of API keys (supports mixing OpenAI and OpenRouter keys)")
    parser.add_argument('--my_tasks', type=str, nargs='+', required=True, help="List of task names")
    parser.add_argument('--optimize_way', type=str, required=True, choices=["maximum", "minimum"], help="Optimization direction (maximum or minimum)")
    parser.add_argument('--max_gen', type=int, default=500, help="Total number of generations per task (default: 500)")
    parser.add_argument('--token_limit_per_key', type=int, nargs='+', default=[500_000], help="Token consumption limit per key, e.g., 1000000 3000000")
    parser.add_argument('--audit_model', type=str, default="gpt-4.1", help="Dedicated model for Stage 1 task parsing")
    parser.add_argument('--evo_model', type=str, default="google/gemma-4-31b-it", help="Model for Stage 2 & 3 expert consensus and evolution")
    parser.add_argument('--audit_in_price', type=float, default=2.00, help="Input cost for Stage 1 parsing model ($/1M tokens)")
    parser.add_argument('--audit_out_price', type=float, default=8.00, help="Output cost for Stage 1 parsing model ($/1M tokens)")
    parser.add_argument('--evo_in_price', type=float, default=0.15, help="Input cost for Stage 2/3 evolution model ($/1M tokens)")
    parser.add_argument('--evo_out_price', type=float, default=0.60, help="Output cost for Stage 2/3 evolution model ($/1M tokens)")
    parser.add_argument('--number_to_record', type=int, nargs="+", default=[0], help="Run index/number to record")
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

    batch_run_tasks(
        task_list=args.my_tasks,
        max_gen=args.max_gen,
        optimize_way=args.optimize_way,
        number_to_record=args.number_to_record
    )
