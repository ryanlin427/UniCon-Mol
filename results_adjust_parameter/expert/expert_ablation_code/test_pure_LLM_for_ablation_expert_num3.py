import argparse
import csv
import json
import os
import re
import sys
from typing import Dict, List, Optional
import pandas as pd
from openai import OpenAI
from rdkit import Chem

try:
    from tdc import Oracle
except ImportError:
    Oracle = None


EXPERT_WORDS = ["one", "three", "five", "ten", "twenty"]

DEFAULT_TASKS = [
    "celecoxib_rediscovery",
    "deco_hop",
    "qed",
    "ranolazine_mpo",
]

SYSTEM_PROMPT = """You are an expert computational chemist and de novo drug/materials design system.
Your objective is to generate novel, chemically valid small molecules (represented as canonical SMILES) that maximize the specified benchmark target objective.

Output Constraints:
1. Output ONLY a valid JSON object with the following schema:
   {"smiles": ""}
2. Do not wrap the JSON in markdown code blocks.
3. Do not include any explanations, greetings, or conversational text.
4. Ensure the molecule complies with standard chemical valency rules."""


class AllKeysExhaustedError(Exception):
    pass


class OpenAIKeyManager:
    def __init__(self, keys: List[str], threshold: int):
        if not keys:
            raise ValueError("Please provide at least one OpenAI API Key.")
        self.keys = keys
        self.threshold = threshold
        self.current_index = 0
        self.usage_per_key: Dict[int, int] = {i: 0 for i in range(len(keys))}
        self.client = OpenAI(api_key=self.keys[self.current_index])

    def get_client(self) -> OpenAI:
        return self.client

    def record_usage(self, total_tokens: int):
        self.usage_per_key[self.current_index] += total_tokens
        curr_used = self.usage_per_key[self.current_index]
        if curr_used >= self.threshold:
            print(
                f"\n[Token Limit] Key #{self.current_index + 1} reached {curr_used:,} tokens "
                f"(threshold: {self.threshold:,})."
            )
            self.switch_to_next_key()

    def switch_to_next_key(self):
        if self.current_index + 1 < len(self.keys):
            self.current_index += 1
            self.client = OpenAI(api_key=self.keys[self.current_index])
            print(
                f"[Key Switch] Activated API Key #{self.current_index + 1}: "
                f"...{self.keys[self.current_index][-6:]}\n"
            )
        else:
            print("\n[Stop] All provided OpenAI API Keys have exhausted their quota.")
            raise AllKeysExhaustedError("All OpenAI API keys reached token limit.")


class MoleculeEvaluator:
    def __init__(self, task_name: str):
        self.task_name = task_name.lower()
        if Oracle is None:
            raise ImportError("TDC module (PyTDC) is not installed.")
        self.oracle = Oracle(name=task_name)

    def evaluate(self, smiles: str) -> float:
        return float(self.oracle(smiles))


def resolve_summary_filepath(task_name: str, expert_word: str, input_dir: str = ".") -> Optional[str]:
    candidates = [
        os.path.join(input_dir, f"{task_name}_{expert_word}_expert.csv"),
        os.path.join(input_dir, f"{task_name}_{expert_word}_expert"),
        os.path.join(input_dir, f"2_{task_name.split('_')[0]}_summary", f"{task_name}_{expert_word}_expert.csv"),
        os.path.join(input_dir, f"2_{task_name.split('_')[0]}_summary", f"{task_name}_{expert_word}_expert"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def build_user_prompt(task_name: str, summary_text: str, top_molecules: list, include_top: bool) -> str:
    base = (
        f"Task: Propose a novel, chemically valid molecule for benchmark task '{task_name}' "
        f"guided by the following consensus summary:\n{str(summary_text).strip()}\n"
    )
    if not include_top or not top_molecules:
        return base + "Generate a diverse and promising candidate."

    context = "\nHere are the top 5 highest-scoring valid molecules discovered in the current temperature stage (ranked by objective score):\n"
    for idx, item in enumerate(top_molecules, 1):
        context += f"{idx}. SMILES: {item['smiles']} | Score: {item['score']:.4f}\n"
    context += "\nAnalyze the molecular scaffolds, electronic/geometric features, and functional group distributions that confer high scores, then generate a new, structurally distinct molecule aiming for a higher score."
    return base + context


def parse_smiles_from_response(raw_text: str) -> str:
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "smiles" in data:
            return str(data["smiles"]).strip()
    except Exception:
        match = re.search(r'"smiles"\s*:\s*"([^"]+)"', text)
        if match:
            return match.group(1).strip()
    return ""


def run_single_row_experiment(
    key_manager: OpenAIKeyManager,
    evaluator: MoleculeEvaluator,
    task_name: str,
    expert_word: str,
    run_id: str,
    summary_text: str,
    output_dir: str,
    model_name: str,
    max_generations: int,
    temperatures: List[float],
    include_top_5: bool,
) -> bool:

    out_filepath = os.path.join(output_dir, f"results_zeroshot_{expert_word}_expert_{task_name}_{run_id}.csv")

    print(f"\n{'=' * 60}")
    print(f"Task: {task_name} | Expert Setting: {expert_word} | run_id: {run_id}")
    print(f"Output File: {out_filepath}")
    print(f"{'=' * 60}")

    abort_all = False
    with open(out_filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "temperature", "smiles", "score"])

        for temp in temperatures:
            if abort_all:
                break

            top_5_records = []
            seen_canonical_smiles = set()

            for gen in range(1, max_generations + 1):
                user_prompt = build_user_prompt(task_name, summary_text, top_5_records, include_top_5)
                response = None

                try:
                    for _ in range(2):
                        try:
                            client = key_manager.get_client()
                            response = client.chat.completions.create(
                                model=model_name,
                                temperature=temp,
                                messages=[
                                    {"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": user_prompt},
                                ],
                                max_completion_tokens=200,
                            )
                            break
                        except Exception as e:
                            err_msg = str(e)
                            print(f"[{task_name}|{expert_word}|run={run_id}|Gen {gen}] API error: {err_msg}")
                            if any(k in err_msg for k in ["429", "spend_limit_exceeded", "insufficient_quota"]):
                                key_manager.switch_to_next_key()
                            else:
                                break

                    if not response:
                        writer.writerow([gen, temp, "INVALID", "NA"])
                        f.flush()
                        continue

                    if hasattr(response, "usage") and response.usage:
                        p_tok = response.usage.prompt_tokens or 0
                        c_tok = response.usage.completion_tokens or 0
                        t_tok = response.usage.total_tokens or (p_tok + c_tok)
                        key_manager.record_usage(t_tok)

                except AllKeysExhaustedError:
                    print(f"[Abort] All API keys exhausted at gen {gen} for {out_filepath}.")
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
                            out_smiles = canonical_smi
                            out_score = f"{calc_score:.4f}"
                            top_5_records.append({"smiles": canonical_smi, "score": calc_score})
                            top_5_records = sorted(top_5_records, key=lambda x: x["score"], reverse=True)[:5]
                        except Exception as e:
                            print(f"Evaluation error for {canonical_smi}: {e}")
                            out_smiles = "INVALID"
                            out_score = "NA"

                writer.writerow([gen, temp, out_smiles, out_score])
                f.flush()

    return not abort_all


def run_batch_experiments(
    api_keys: List[str],
    tasks: List[str],
    expert_words: List[str] = None,
    token_limit_per_key: int = 2_498_000,
    model_name: str = "gpt-4.1-mini",
    max_generations: int = 100,
    temperatures: List[float] = None,
    include_top_5: bool = False,
    input_dir: str = ".",
    output_dir: str = "./results_zeroshot_expert_csv",
):
    if expert_words is None:
        expert_words = EXPERT_WORDS
    if temperatures is None:
        temperatures = [0.5]

    os.makedirs(output_dir, exist_ok=True)
    key_manager = OpenAIKeyManager(keys=api_keys, threshold=token_limit_per_key)

    for task_name in tasks:
        print(f"\n{'#' * 65}")
        print(f"# Starting Task: {task_name}")
        print(f"{'#' * 65}")

        try:
            evaluator = MoleculeEvaluator(task_name=task_name)
        except Exception as e:
            print(f"[Skip Task] Failed to initialize TDC Oracle for '{task_name}': {e}")
            continue

        for expert_word in expert_words:
            src_path = resolve_summary_filepath(task_name, expert_word, input_dir=input_dir)
            if src_path is None:
                print(f"[Warning] Summary file not found for task='{task_name}', expert='{expert_word}'. Skipping.")
                continue

            df = pd.read_csv(src_path, encoding="utf-8-sig")
            if "run_id" not in df.columns or "summary_result" not in df.columns:
                print(f"[Warning] Missing 'run_id' or 'summary_result' in {src_path}. Skipping.")
                continue

            df["run_id"] = df["run_id"].astype(str)
            print(f"[Loaded] {src_path} ({len(df)} rows)")

            for _, row in df.iterrows():
                should_continue = run_single_row_experiment(
                    key_manager=key_manager,
                    evaluator=evaluator,
                    task_name=task_name,
                    expert_word=expert_word,
                    run_id=row["run_id"],
                    summary_text=row["summary_result"],
                    output_dir=output_dir,
                    model_name=model_name,
                    max_generations=max_generations,
                    temperatures=temperatures,
                    include_top_5=include_top_5,
                )
                if not should_continue:
                    print("[Stop] Terminating remaining runs due to exhausted API keys.")
                    return


def main():
    parser = argparse.ArgumentParser(description="Run 100-gen molecule generation per summary CSV row.")
    parser.add_argument("--api_key", type=str, nargs="+", required=True, help="One or more OpenAI API keys")
    parser.add_argument("--my_tasks", type=str, nargs="+", default=DEFAULT_TASKS, help="Task names matching TDC Oracle")
    parser.add_argument("--expert_levels", type=str, nargs="+", default=EXPERT_WORDS, help="Expert levels to run")
    parser.add_argument("--token_limit_per_key", type=int, default=2_498_000, help="Token threshold per key")
    parser.add_argument("--model_name", type=str, default="gpt-4.1-mini", help="OpenAI model name")
    parser.add_argument("--max_gen", type=int, default=100, help="Generations per row")
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.5], help="Sampling temperatures")
    parser.add_argument("--include_top_5", action="store_true", help="Include top-5 molecules in prompt")
    parser.add_argument("--input_dir", type=str, default=".", help="Directory containing stage-2 summary files")
    parser.add_argument("--output_dir", type=str, default="./results_zeroshot_expert_csv", help="Output directory")
    args = parser.parse_args()

    run_batch_experiments(
        api_keys=args.api_key,
        tasks=args.my_tasks,
        expert_words=args.expert_levels,
        token_limit_per_key=args.token_limit_per_key,
        model_name=args.model_name,
        max_generations=args.max_gen,
        temperatures=args.temperatures,
        include_top_5=args.include_top_5,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()