import time
import csv
import os
import shutil
import tempfile
import multiprocessing as mp
import pandas as pd
from typing import Optional, Dict, Tuple
from rdkit import Chem
from tdc import Oracle
from tartarus import pce, tadf, docking
from guacamol.benchmark_suites import goal_directed_benchmark_suite


def run_tadf_target(smiles, work_dir, queue):
    try:
        os.chdir(work_dir)
        from tartarus import tadf
        res = tadf.get_properties(smiles, scratch=work_dir, verbose=False)
        queue.put(("SUCCESS", res))
    except Exception as err:
        queue.put(("ERROR", str(err)))


def _run_pce_worker(smiles, work_dir, queue):
    try:
        os.chdir(work_dir)
        from tartarus import pce
        res = pce.get_properties(smiles, scratch=work_dir, verbose=False)
        queue.put(('SUCCESS', res))
    except Exception as e:
        queue.put(('ERROR', str(e)))


class UniversalEvaluator:

    def __init__(self, task_name: str, **oracle_kwargs):
        self.task_name = task_name
        if "tartarus" not in self.task_name:
            self.oracle = Oracle(name=task_name, **oracle_kwargs)

    def _get_oracle_name(self, fn, index: int) -> str:
        if hasattr(fn, 'name') and fn.name:
            return str(fn.name)
        elif hasattr(fn, '__name__'):
            return str(fn.__name__)
        return f"sub_target_{index}"

    def _get_fn_name(self, fn, index: int) -> str:
        name = getattr(fn, 'name', None)
        if name:
            return name
        if hasattr(fn, 'descriptor'):
            try:
                return f"RDKit_{fn.descriptor.__name__}"
            except Exception:
                pass
        return f"{type(fn).__name__}_{index}"

    def evaluate(self, smiles: str) -> Optional[Tuple[float, Dict[str, float]]]:
        if len(smiles) >= 200:
            return None
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return None

        total_score = 0.0
        sub_scores = {}

        guacamol_tasks = {
            'celecoxib_rediscovery', 'troglitazone_rediscovery', 'thiothixene_rediscovery',
            'albuterol_similarity', 'mestranol_similarity', 
            'isomers_c7h8n2o2', 'isomers_c9h10n2o2pf2cl',
            'osimertinib_mpo', 'fexofenadine_mpo', 'ranolazine_mpo', 'perindopril_mpo',
            'amlodipine_mpo', 'sitagliptin_mpo', 'zaleplon_mpo',
            'median1', 'median2', 'valsartan_smarts', 'deco_hop', 'scaffold_hop'
        }

        if self.task_name in ['qed', 'drd2', 'gsk3b', 'jnk3']:
            try:
                total_score = float(self.oracle(smiles))
            except Exception:
                total_score = 0.0

            sub_oracles = getattr(
                self.oracle, 'oracle_list',
                getattr(self.oracle, 'oracles', getattr(self.oracle, 'metrics', None))
            )
            if sub_oracles and isinstance(sub_oracles, (list, tuple)):
                for i, fn in enumerate(sub_oracles):
                    display_name = self._get_oracle_name(fn, i)
                    try:
                        s = float(fn(smiles))
                    except Exception:
                        s = 0.0
                    sub_scores[display_name] = round(s, 4)
            else:
                sub_scores[self.task_name] = round(total_score, 4)

        elif self.task_name in guacamol_tasks:
            GUACAMOL_NAME_MAP = {
                "celecoxib_rediscovery": "Celecoxib",
                "troglitazone_rediscovery": "Troglitazone",
                "thiothixene_rediscovery": "Thiothixene",
                "albuterol_similarity": "Albuterol",
                "mestranol_similarity": "Mestranol",
                "isomers_c7h8n2o2": "C7H8N2O2",
                "isomers_c9h10n2o2pf2cl": "C9H10N2O2PF2Cl",
                "osimertinib_mpo": "Osimertinib MPO",
                "fexofenadine_mpo": "Fexofenadine MPO",
                "ranolazine_mpo": "Ranolazine MPO",
                "perindopril_mpo": "Perindopril MPO",
                "amlodipine_mpo": "Amlodipine MPO",
                "sitagliptin_mpo": "Sitagliptin MPO",
                "zaleplon_mpo": "Zaleplon MPO",
                "median1": "Median molecules 1",
                "median2": "Median molecules 2",
                "valsartan_smarts": "Valsartan SMARTS",
                "deco_hop": "Deco Hop",
                "scaffold_hop": "Scaffold Hop",
            }
            search_keyword = GUACAMOL_NAME_MAP.get(self.task_name.lower(), self.task_name)
            version = 'v1' if self.task_name in ("isomers_c7h8n2o2") else 'v2'
            all_benchmarks = goal_directed_benchmark_suite(version_name=version)

            target_obj = next((b for b in all_benchmarks if search_keyword in b.name), None)
            if target_obj is None:
                all_benchmarks = goal_directed_benchmark_suite(version_name='v2')
                target_obj = next(b for b in all_benchmarks if search_keyword in b.name)

            objective = target_obj.objective
            total_score = objective.score(smiles)

            target_fns = getattr(objective, 'scoring_functions', getattr(objective, 'objectives', []))
            for i, fn in enumerate(target_fns):
                original_name = self._get_fn_name(fn, i)
                sub_scores[original_name] = round(fn.score(smiles), 4)

        elif "tartarus" in self.task_name:
            scratch_base = os.environ.get("TARTARUS_SCRATCH", "/dev/shm")
            if not os.path.exists(scratch_base):
                scratch_base = tempfile.gettempdir()

            alloc_cpus = os.environ.get("PBS_NUM_PPN") or os.environ.get("NCPUS")
            total_available = int(alloc_cpus) if alloc_cpus else (os.cpu_count() or 4)
            target_threads = str(max(1, min(total_available, 8)))

            os.environ["OMP_NUM_THREADS"] = target_threads
            os.environ["MKL_NUM_THREADS"] = target_threads
            os.environ["XTB_NUM_THREADS"] = target_threads
            os.environ["OPENBLAS_NUM_THREADS"] = target_threads
            os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

            MAX_CALC_TIMEOUT = 86400

            if "pce" in self.task_name:
                work_dir = tempfile.mkdtemp(prefix="pce_run_", dir=scratch_base)
                orig_dir = os.getcwd()
                default_fail = 0.0
                total_score = default_fail

                q = mp.Queue()
                p = mp.Process(target=_run_pce_worker, args=(smiles, work_dir, q))
                p.start()
                p.join(timeout=MAX_CALC_TIMEOUT)

                if p.is_alive():
                    print(f"⏱️ [PCE Calculation Timeout]: Molecule {smiles} exceeded {MAX_CALC_TIMEOUT}s; forcibly aborted.")
                    p.terminate()
                    p.join(timeout=3)
                    if p.is_alive():
                        p.kill()
                        p.join()
                elif not q.empty():
                    status, result = q.get()
                    if status == "SUCCESS":
                        dipm, gap, lumo, combined, pce_pcbm_sas, pce_pcdtbt_sas = result
                        if "pcbm" in self.task_name:
                            total_score = pce_pcbm_sas
                            
                        elif "pcdtbt" in self.task_name:
                            total_score = pce_pcdtbt_sas
                        else:
                            total_score = combined
                        sub_scores = {}
                    else:
                        print(f"⚠️ [PCE Calculation Error]: {result}")

                os.chdir(orig_dir)
                shutil.rmtree(work_dir, ignore_errors=True)

            elif "tadf" in self.task_name:
                work_dir = tempfile.mkdtemp(prefix="tadf_run_", dir=scratch_base)
                orig_dir = os.getcwd()
                default_fail = 999.0 if "st" in self.task_name else 0.0
                total_score = default_fail

                q = mp.Queue()
                p = mp.Process(target=run_tadf_target, args=(smiles, work_dir, q))
                p.start()
                p.join(timeout=MAX_CALC_TIMEOUT)

                if p.is_alive():
                    print(f"⏱️ [TADF Calculation Timeout]: Molecule {smiles} exceeded {MAX_CALC_TIMEOUT}s; forcibly aborted.")
                    p.terminate()
                    p.join(timeout=3)
                    if p.is_alive():
                        p.kill()
                        p.join()
                elif not q.empty():
                    status, result = q.get()
                    if status == "SUCCESS":
                        st, osc, combined = result
                        if "st" in self.task_name:
                            total_score = st
                        elif "osc" in self.task_name:
                            total_score = osc
                        sub_scores = {}
                    else:
                        print(f"⚠️ [TADF Calculation Error]: {result}")

                os.chdir(orig_dir)
                shutil.rmtree(work_dir, ignore_errors=True)

            elif "docking" in self.task_name:
                total_score = docking.perform_calc_single(smiles, self.task_name[-4:], docking_program='qvina')


        else:
            try:
                total_score = float(self.oracle(smiles))
                sub_scores[self.task_name] = round(total_score, 4)
            except Exception as e:
                print(f"⚠️ [Oracle Evaluation Error] ({self.task_name}): {e}")
                return None

        print(round(total_score, 4), sub_scores)
        return round(total_score, 4), sub_scores


class Gateway:

    def __init__(self, evaluator: UniversalEvaluator, max_generations: int = 500, output_csv: str = None, optimize_way: str = "maximum"):
        self.evaluator = evaluator
        self.max_generations = max_generations
        self.optimize_way = optimize_way
        self.last_duplicate_prompt = ""
        self.global_registry = set()
        self.csv_trajectory_log = []
        self.output_csv = output_csv

        if self.output_csv:
            file_exists = os.path.exists(self.output_csv)
            with open(self.output_csv, mode="a", newline="", encoding="utf-8") as f:
                if not file_exists or os.path.getsize(self.output_csv) == 0:
                    writer = csv.writer(f)
                    writer.writerow(["generation", "smiles", "score", "sub_score", "explore/exploit"])
                    f.flush()

    def _append_to_live_csv(self, row_data):
        if not self.output_csv:
            return
        try:
            with open(self.output_csv, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(row_data)
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            print(f"⚠️ Real-time CSV write failed: {e}")


    def _is_max_gen_reached(self, generation_num: int) -> bool:
        if generation_num >= self.max_generations:
            print(f"🛑 [Max Generations Stop] Completed the configured {self.max_generations} generations; terminating task!")
            return True
        return False

    def register_candidate(self, raw_smiles: str, generation_num: int, for_explore_exploit: str):
        should_stop = self._is_max_gen_reached(generation_num)

        if not raw_smiles or raw_smiles == "N/A" or "ERROR" in raw_smiles:
            print(f"🚨 [Gateway Filter] Generation {generation_num} is not a valid molecule; recorded as [NOT_SMILES].")
            row = [generation_num, "NOT_SMILES", "N/A", {}, for_explore_exploit]
            self.csv_trajectory_log.append(row)
            self._append_to_live_csv(row)
            return "NOT_SMILES", None, "N/A", {}, should_stop

        try:
            mol = Chem.MolFromSmiles(raw_smiles)
            if mol is None:
                print(f"🚨 [Gateway Filter] Molecule in Generation {generation_num} cannot be parsed by RDKit; recorded as [INVALID].")
                row = [generation_num, "INVALID", "N/A", {}, for_explore_exploit]
                self.csv_trajectory_log.append(row)
                self._append_to_live_csv(row)
                return "INVALID_SMILES", raw_smiles, "N/A", {}, should_stop

            canonical_smiles = Chem.MolToSmiles(mol, canonical=True)

            if canonical_smiles in self.global_registry:
                print(f"🛑 [Gateway Filter] Molecule in Generation {generation_num} duplicates the global history repository; recorded as [DUPLICATE].")
                valid_history = [
                    r for r in self.csv_trajectory_log
                    if r[1] not in ["DUPLICATE", "INVALID", "NOT_SMILES"] and isinstance(r[2], (int, float))
                ]
                valid_history.sort(key=lambda x: x[2], reverse=(self.optimize_way == "maximum"))

                history_smiles = [r[1] for r in valid_history]
                neighbor_smiles = []
                if canonical_smiles in history_smiles:
                    idx = history_smiles.index(canonical_smiles)
                    start_idx = max(0, idx - 2)
                    end_idx = min(len(history_smiles), idx + 3)
                    neighbor_smiles = [s for i, s in enumerate(history_smiles[start_idx:end_idx], start=start_idx) if i != idx]

                avoid_str = "\n".join([f"- {s}" for s in ([canonical_smiles] + neighbor_smiles)])
                self.last_duplicate_prompt = (
                    f"Warning: The molecule you generated '{canonical_smiles}' is a DUPLICATE of an already evaluated molecule.\n"
                    f"Molecules with similar evaluation scores have already been explored. "
                    f"Please AVOID modifying into or repeating the following structures:\n"
                    f"{avoid_str}\n"
                    f"Please try a significantly different modification or a different functional group."
                )
                row = [generation_num, "DUPLICATE", "N/A", {}, for_explore_exploit]
                self.csv_trajectory_log.append(row)
                self._append_to_live_csv(row)
                return "DUPLICATE_REJECTED", canonical_smiles, "N/A", {}, should_stop

            self.global_registry.add(canonical_smiles)
            eval_res = self.evaluator.evaluate(canonical_smiles)
            if eval_res is None:
                fail_score = 999.0 if (self.optimize_way == "minimum" and "tartarus" in self.evaluator.task_name) else 0.0
                actual_score, break_score = fail_score, {}
            else:
                actual_score, break_score = eval_res

            row = [generation_num, canonical_smiles, actual_score, break_score, for_explore_exploit]
            self.csv_trajectory_log.append(row)
            self._append_to_live_csv(row)
            return "SUCCESS", canonical_smiles, actual_score, break_score, should_stop

        except Exception as e:
            print(f"⚠️ [Gateway Fatal Error]: {e}")
            row = [generation_num, "N/A", "N/A", {}, for_explore_exploit]
            self.csv_trajectory_log.append(row)
            self._append_to_live_csv(row)
            return "INVALID_CHEMISTRY", None, "N/A", {}, should_stop

    def export_to_csv(self, filename="evolution_results.csv"):
        headers = ["generation", "smiles", "score", "sub_score", "explore/exploit"]
        try:
            with open(filename, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                writer.writerows(self.csv_trajectory_log)
            print(f"📊 [CSV Export Succeeded] Optimization trajectory written to: '{filename}'")
        except Exception as e:
            print(f"❌ CSV export failed: {e}")
