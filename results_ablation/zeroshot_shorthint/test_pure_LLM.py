import csv
import json
import os
import re
import sys
from openai import OpenAI
from rdkit import Chem

# ==================== TDC Module Import ====================
try:
    from tdc import Oracle
except ImportError:
    Oracle = None

# ==================== Parameter Configuration ====================
# Provider switch: "openai" or "openrouter"
PROVIDER = "openai"

# Enter backup API Keys here (if empty, falls back to OPENAI_API_KEY / OPENROUTER_API_KEY env var)
API_KEYS = [
]

TOKEN_THRESHOLD_PER_KEY = 1_200_000
MODEL_NAME = "gpt-4.1-mini"  #openai: model-name, openrouter: provider/model-name
INCLUDE_TOP_5 = False        # False corresponds to zero-shot mode
NUM_REPEATS = 1              # Number of repeated runs per task (1 ~ 5)
MAX_GENERATIONS = 500        # Number of generations per run
TEMPERATURES = [0.5]         # Set to [None] or [] to omit temperature (e.g., for GPT-5 default behavior)
OUTPUT_DIR = "./benchmark_results_pure_LLM"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== Task Definition Dictionary ====================
TASK = {
    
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



SYSTEM_PROMPT = """You are an expert computational chemist and de novo drug/materials design system.
Your objective is to generate novel, chemically valid small molecules (represented as canonical SMILES) that maximize the specified PMO benchmark target objective.

Output Constraints:
1. Output ONLY a valid JSON object with the following schema:
   {"smiles": ""}
2. Do not wrap the JSON in markdown code blocks.
3. Do not include any explanations, greetings, or conversational text.
4. Ensure the molecule complies with standard chemical valency rules."""


# ==================== Custom Exceptions & API Key Manager ====================
class AllKeysExhaustedError(Exception):
    pass


class APIKeyManager:
    def __init__(self, keys: list, threshold: int, provider: str = "openai"):
        self.provider = provider.strip().lower()
        if self.provider not in ("openai", "openrouter"):
            raise ValueError(f"Unsupported PROVIDER '{provider}'. Must be 'openai' or 'openrouter'.")

        resolved_keys = [k.strip() for k in keys if k and k.strip()]
        if not resolved_keys:
            env_var = "OPENROUTER_API_KEY" if self.provider == "openrouter" else "OPENAI_API_KEY"
            env_val = os.getenv(env_var, "").strip()
            if env_val:
                resolved_keys = [env_val]

        if not resolved_keys:
            raise ValueError(
                f"Please provide at least one API Key in API_KEYS or set the "
                f"{'OPENROUTER_API_KEY' if self.provider == 'openrouter' else 'OPENAI_API_KEY'} environment variable!"
            )

        self.keys = resolved_keys
        self.threshold = threshold
        self.current_index = 0
        self.usage_per_key = {i: 0 for i in range(len(self.keys))}
        self.client = self._build_client(self.keys[self.current_index])

    def _build_client(self, api_key: str) -> OpenAI:
        if self.provider == "openrouter":
            return OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=api_key,
                default_headers={
                    "HTTP-Referer": "https://github.com/pmo-benchmark",
                    "X-Title": "PMO Zero shot Benchmark",
                }
            )
        return OpenAI(api_key=api_key)

    def get_client(self) -> OpenAI:
        return self.client

    def record_usage(self, total_tokens: int):
        self.usage_per_key[self.current_index] += total_tokens
        curr_used = self.usage_per_key[self.current_index]

        if curr_used >= self.threshold:
            print(f"\n⚠️ [Token Warning] Key #{self.current_index + 1} has accumulated {curr_used:,} tokens (limit reached: {self.threshold:,})!")
            self.switch_to_next_key()

    def switch_to_next_key(self):
        if self.current_index + 1 < len(self.keys):
            self.current_index += 1
            self.client = self._build_client(self.keys[self.current_index])
            print(f"🔄 [Switch Success] Activated API Key #{self.current_index + 1}: ...{self.keys[self.current_index][-6:]}\n")
        else:
            print("\n🚨 [Safe Stop] All provided API Keys have exhausted their quota! Saving safely and terminating the program.")
            raise AllKeysExhaustedError("All API keys reached token limit.")


key_manager = APIKeyManager(keys=API_KEYS, threshold=TOKEN_THRESHOLD_PER_KEY, provider=PROVIDER)


# ==================== Utility Functions ====================
def sanitize_model_name(model_name: str) -> str:
    """Extract model name after '/' and replace colons with underscores for valid filenames."""
    short_name = model_name.split("/")[-1]
    return short_name.replace(":", "_")


def is_fixed_temperature_model(model_name: str) -> bool:
    """Detect models (such as OpenAI GPT-5 / o-series) that do not allow custom temperature values."""
    short = model_name.split("/")[-1].lower()
    return bool(re.match(r"^(gpt-5|o1|o3|o4)", short))


def build_user_prompt(task_name: str, task_desc: str, top_molecules: list, include_top: bool) -> str:
    base = f"Task: Propose a novel, chemically valid molecule for the PMO benchmark task: '{task_name}' ({task_desc.strip()}).\n"
    if not include_top or not top_molecules:
        return base + "Generate a diverse and promising candidate."

    context = "\nHere are the top 5 highest-scoring valid molecules discovered so far (ranked by objective score):\n"
    for idx, item in enumerate(top_molecules, 1):
        context += f"{idx}. SMILES: {item['smiles']} | Score: {item['score']:.4f}\n"
    context += "\nAnalyze the molecular scaffolds, electronic/geometric features, hydrogen-bonding patterns, and functional group distributions that confer high scores on this specific oracle, then generate a new, structurally distinct molecule aiming for a higher score."
    return base + context


def parse_smiles_from_response(raw_text: str) -> str:
    # Strip <think>...</think> blocks emitted by reasoning models (e.g., DeepSeek-R1)
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
        return data.get("smiles", "").strip()
    except Exception:
        match = re.search(r'"smiles"\s*:\s*"([^"]+)"', text)
        if match:
            return match.group(1).strip()
    return ""


# ==================== Molecule Evaluator (TDC) ====================
class MoleculeEvaluator:
    def __init__(self, task_name: str):
        self.task_name = task_name.lower()
        if Oracle is None:
            raise ImportError("TDC module (PyTDC) is not installed; cannot execute PMO tasks.")
        self.oracle = Oracle(name=task_name)

    def evaluate(self, smiles: str) -> float:
        """Return calculated total_score (float)"""
        return float(self.oracle(smiles))


# ==================== Single Task Execution ====================
def run_benchmark_task(task_name: str, task_desc: str, evaluator: MoleculeEvaluator, run_idx: int) -> bool:
    safe_model = sanitize_model_name(MODEL_NAME)
    filename = f"results_{safe_model}zero_shot_{task_name}_{run_idx}.csv"
    csv_file = os.path.join(OUTPUT_DIR, filename)

    print(f"\n{'=' * 60}")
    print(f" 🚀 Task: {task_name} | Repeat: {run_idx}/{NUM_REPEATS} | Provider: {PROVIDER} | Model: {MODEL_NAME}")
    print(f" 📄 Output File: {csv_file}")
    print(f"{'=' * 60}")

    abort_all = False
    fixed_temp_model = is_fixed_temperature_model(MODEL_NAME)
    temp_schedule = [None] if (fixed_temp_model or not TEMPERATURES) else TEMPERATURES

    with open(csv_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "temperature", "smiles", "score"])

        for temp in temp_schedule:
            if abort_all:
                break

            active_temp = temp
            temp_label = "default" if active_temp is None else active_temp
            print(f"\n--- [Task: {task_name} | Run {run_idx}] Starting Temperature: {temp_label} ---")
            top_5_records = []
            seen_canonical_smiles = set()

            for gen in range(1, MAX_GENERATIONS + 1):
                user_prompt = build_user_prompt(task_name, task_desc, top_5_records, INCLUDE_TOP_5)
                response = None

                try:
                    for attempt in range(2):
                        try:
                            client = key_manager.get_client()
                            api_kwargs = {
                                "model": MODEL_NAME,
                                "messages": [
                                    {"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": user_prompt}
                                ],
                                "max_completion_tokens": 300 if active_temp is None else 200
                            }
                            if active_temp is not None:
                                api_kwargs["temperature"] = active_temp

                            response = client.chat.completions.create(**api_kwargs)
                            break
                        except Exception as e:
                            err_msg = str(e)
                            err_lower = err_msg.lower()
                            if "temperature" in err_lower and ("unsupported" in err_lower or "400" in err_lower or "not support" in err_lower):
                                print(f"[{task_name}|Run {run_idx}|Gen {gen}] Temperature unsupported by {MODEL_NAME}, retrying with default temperature...")
                                active_temp = None
                                temp_label = "default"
                                continue

                            print(f"[{task_name}|Run {run_idx}|T={temp_label}|Gen {gen}] API call error: {err_msg}")
                            if "429" in err_msg or "spend_limit_exceeded" in err_msg or "insufficient_quota" in err_msg:
                                print("🚨 Quota exhaustion detected, switching to the next API Key...")
                                key_manager.switch_to_next_key()
                            else:
                                break

                    if not response:
                        writer.writerow([gen, temp_label, "INVALID", "NA"])
                        f.flush()
                        os.fsync(f.fileno())
                        continue

                    if hasattr(response, "usage") and response.usage:
                        p_tok = response.usage.prompt_tokens or 0
                        c_tok = response.usage.completion_tokens or 0
                        t_tok = response.usage.total_tokens or (p_tok + c_tok)
                        key_manager.record_usage(t_tok)

                except AllKeysExhaustedError:
                    print(f"🛑 [Task Aborted] All API Key quotas reached limit; terminating task early at generation {gen} and saving safely.")
                    abort_all = True
                    break

                raw_content = response.choices[0].message.content or ""
                raw_smiles = parse_smiles_from_response(raw_content)
                mol = Chem.MolFromSmiles(raw_smiles) if raw_smiles else None

                if mol is None:
                    out_smiles = "INVALID"
                    out_score = "NA"
                else:
                    canonical_smi = Chem.MolToSmiles(mol)
                    if canonical_smi in seen_canonical_smiles:
                        out_smiles = "DUPLICATE"
                        out_score = "NA"
                    else:
                        seen_canonical_smiles.add(canonical_smi)
                        try:
                            calc_score = evaluator.evaluate(canonical_smi)
                            out_score = f"{calc_score:.4f}"
                            out_smiles = canonical_smi

                            top_5_records.append({"smiles": canonical_smi, "score": calc_score})
                            top_5_records = sorted(top_5_records, key=lambda x: x["score"], reverse=True)[:5]
                        except Exception as e:
                            print(f"Evaluation error for {canonical_smi}: {e}")
                            out_smiles = "INVALID"
                            out_score = "NA"

                writer.writerow([gen, temp_label, out_smiles, out_score])
                f.flush()
                os.fsync(f.fileno())
                print(f"[{task_name}|Run {run_idx}|T={temp_label}|Gen {gen:03d}/{MAX_GENERATIONS}] SMILES: {out_smiles:<12} | Score: {out_score}")

    print(f"\n✅ Task [{task_name} | Run {run_idx}] data saved safely to: {csv_file}\n")
    return not abort_all


# ==================== Batch Execution Entry Point ====================
def main():
    for task_name, task_desc in TASKS.items():
        try:
            evaluator = MoleculeEvaluator(task_name=task_name)
        except Exception as e:
            print(f"Failed to initialize evaluator for {task_name}: {e}")
            continue

        for run_idx in range(1, NUM_REPEATS + 1):
            should_continue = run_benchmark_task(task_name, task_desc, evaluator, run_idx)
            if not should_continue:
                print("🛑 All API Keys exhausted, terminating all remaining tasks.")
                sys.exit(0)


if __name__ == "__main__":
    main()


