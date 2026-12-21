import csv
import json
import random
import re
import threading
import time
from typing import Type, Any, List, Union, Optional, Dict
from openai import OpenAI
from pydantic import BaseModel, ValidationError

# ==================== 1. Global Model and Pricing Configuration (USD per 1M tokens) ====================
# Dedicated model for Stage 1 task parsing (used by test222.py; supports native OpenAI like "gpt-4.1" or OpenRouter like "deepseek/deepseek-v4.1-flash")
STAGE1_AUDIT_MODEL = "gpt-4.1"

# Model for Stage 2 & Stage 3 expert consensus and molecular evolution (switchable between small/medium/large open-source models)
EVOLUTION_MODEL = "google/gemma-4-31b-it"

# 4 Token unit pricing configurations (USD per 1,000,000 tokens)
AUDIT_INPUT_PRICE_PER_M = 2.00     # Stage 1 (4.1) Input cost/M
AUDIT_OUTPUT_PRICE_PER_M = 8.00    # Stage 1 (4.1) Output cost/M
EVO_INPUT_PRICE_PER_M = 0.15       # Other stages (Evolution/Stage 2) Input cost/M
EVO_OUTPUT_PRICE_PER_M = 0.60      # Other stages (Evolution/Stage 2) Output cost/M

def setup_models_and_pricing(
    audit_model: str = None,
    evo_model: str = None,
    audit_in_price: float = None,
    audit_out_price: float = None,
    evo_in_price: float = None,
    evo_out_price: float = None,
):

    global STAGE1_AUDIT_MODEL, EVOLUTION_MODEL
    global AUDIT_INPUT_PRICE_PER_M, AUDIT_OUTPUT_PRICE_PER_M
    global EVO_INPUT_PRICE_PER_M, EVO_OUTPUT_PRICE_PER_M

    if audit_model is not None:
        STAGE1_AUDIT_MODEL = audit_model
    if evo_model is not None:
        EVOLUTION_MODEL = evo_model
    if audit_in_price is not None:
        AUDIT_INPUT_PRICE_PER_M = float(audit_in_price)
    if audit_out_price is not None:
        AUDIT_OUTPUT_PRICE_PER_M = float(audit_out_price)
    if evo_in_price is not None:
        EVO_INPUT_PRICE_PER_M = float(evo_in_price)
    if evo_out_price is not None:
        EVO_OUTPUT_PRICE_PER_M = float(evo_out_price)

    print(f"🤖 [Model Config] Stage 1 Parsing Model: {STAGE1_AUDIT_MODEL} (${AUDIT_INPUT_PRICE_PER_M}/M in, ${AUDIT_OUTPUT_PRICE_PER_M}/M out)")
    print(f"🧬 [Model Config] Stage 2/3 Evolution Model: {EVOLUTION_MODEL} (${EVO_INPUT_PRICE_PER_M}/M in, ${EVO_OUTPUT_PRICE_PER_M}/M out)")


# ==================== 2. Custom Exceptions and Dual-Endpoint Thread-Safe Manager ====================
class AllKeysExhaustedError(Exception):
    """Custom exception raised when all API key quotas for a specified endpoint are exhausted."""
    pass


class ProviderKeyPool:
    """Isolated key pool for a single endpoint (OpenAI or OpenRouter), supporting individual quota limits per key."""
    def __init__(self, provider_name: str, base_url: Optional[str] = None):
        self.provider_name = provider_name
        self.base_url = base_url
        self.keys: List[str] = []
        self.thresholds: List[int] = []
        self.current_index: int = 0
        self.usage_per_key: Dict[int, int] = {}
        self._current_client: Optional[OpenAI] = None

    def configure(self, keys: List[str], thresholds: List[int]):
        self.keys = keys
        self.thresholds = thresholds
        self.current_index = 0
        self.usage_per_key = {i: 0 for i in range(len(keys))}
        if self.keys:
            self._current_client = self._build_client(self.keys[0])
            print(f"🔑 [{self.provider_name} Pool Initialized] Loaded {len(keys)} keys:")
            for idx, (k, lim) in enumerate(zip(self.keys, self.thresholds)):
                print(f"   - Key #{idx + 1} (...{k[-6:]}): Limit {lim:,} tokens")

    def _build_client(self, api_key: str) -> OpenAI:
        if self.base_url:
            return OpenAI(
                base_url=self.base_url,
                api_key=api_key,
                default_headers={
                    "HTTP-Referer": "https://github.com/molecular-optimization",
                    "X-Title": "Unicon-Mol-Evolution",
                },
            )
        return OpenAI(api_key=api_key)

    def get_client(self) -> OpenAI:
        if not self._current_client:
            raise ValueError(f"No API keys configured for {self.provider_name}! Please check the --api_key argument.")
        return self._current_client

    def add_tokens_and_check(self, total_tokens: int):
        if not self.keys:
            return
        self.usage_per_key[self.current_index] += total_tokens
        curr_used = self.usage_per_key[self.current_index]
        curr_limit = self.thresholds[self.current_index]

        if curr_used >= curr_limit:
            print(
                f"\n⚠️ [{self.provider_name} Token Threshold] Key #{self.current_index + 1} "
                f"has accumulated {curr_used:,} tokens (exceeding its dedicated limit of {curr_limit:,})!"

            )
            self.switch_to_next_key()

    def switch_to_next_key(self):
        if self.current_index + 1 < len(self.keys):
            self.current_index += 1
            next_key = self.keys[self.current_index]
            next_limit = self.thresholds[self.current_index]
            self._current_client = self._build_client(next_key)
            print(
                f"🔄 [{self.provider_name} Switch Succeeded] Activated Key #{self.current_index + 1} "
                f"(...{next_key[-6:]}), dedicated limit: {next_limit:,} tokens\n"
            )

        else:
            print(f"\n🚨 [{self.provider_name} Safe Termination] All API key quotas for this endpoint have been exhausted!")
            raise AllKeysExhaustedError(f"All {self.provider_name} API keys reached token limit.")


class DualEndpointKeyManager:
    """Automatically route between native OpenAI and OpenRouter endpoints, and accurately calculate costs across four pricing tiers."""
    def __init__(self):
        self.openai_pool = ProviderKeyPool("OpenAI", base_url=None)
        self.openrouter_pool = ProviderKeyPool("OpenRouter", base_url="https://openrouter.ai/api/v1")
        self.lock = threading.Lock()
        self.token_records = []

    @staticmethod
    def is_openrouter_model(model: str) -> bool:
        # OpenRouter model names must include the publisher prefix (如 google/..., deepseek/..., openai/gpt-oss-120b)
        return "/" in model

    @staticmethod
    def is_openai_reasoning_model(model: str) -> bool:
        # Check whether to disable temperature exclusively for native OpenAI reasoning models (o1/o3/o4/gpt-5)
        if "/" in model:
            return False
        return any(tag in model.lower() for tag in ["o1-", "o1", "o3-", "o3", "o4-", "gpt-5"])

    def configure(self, keys: List[str], thresholds: Union[int, List[int]]):
        if isinstance(thresholds, int):
            threshold_list = [thresholds] * len(keys)
        elif len(thresholds) == 1 and len(keys) > 1:
            threshold_list = thresholds * len(keys)
        elif len(thresholds) == len(keys):
            threshold_list = list(thresholds)
        else:
            raise ValueError(
                f"Number of API keys ({len(keys)}) does not match the number of --token_limit_per_key values ({len(thresholds)})! "
                f"Please pass 1 global limit, or specify an individual limit for each key."
            )

        oa_keys, oa_limits = [], []
        or_keys, or_limits = [], []

        for k, lim in zip(keys, threshold_list):
            if k.startswith("sk-or-"):
                or_keys.append(k)
                or_limits.append(lim)
            else:
                oa_keys.append(k)
                oa_limits.append(lim)

        with self.lock:
            if oa_keys:
                self.openai_pool.configure(oa_keys, oa_limits)
            if or_keys:
                self.openrouter_pool.configure(or_keys, or_limits)

    def get_client_for_model(self, model: str) -> OpenAI:
        with self.lock:
            if self.is_openrouter_model(model):
                return self.openrouter_pool.get_client()
            return self.openai_pool.get_client()

    def record_usage_and_check(self, response, model: str, role_stage: str = "evo"):
        if not (hasattr(response, "usage") and response.usage):
            return

        p_tok = response.usage.prompt_tokens or 0
        c_tok = response.usage.completion_tokens or 0
        t_tok = response.usage.total_tokens or (p_tok + c_tok)

        if role_stage == "audit":
            in_price = AUDIT_INPUT_PRICE_PER_M
            out_price = AUDIT_OUTPUT_PRICE_PER_M
        else:
            in_price = EVO_INPUT_PRICE_PER_M
            out_price = EVO_OUTPUT_PRICE_PER_M

        in_cost = (p_tok / 1_000_000.0) * in_price
        out_cost = (c_tok / 1_000_000.0) * out_price
        tot_cost = in_cost + out_cost

        with self.lock:
            self.token_records.append([
                role_stage,
                model,
                p_tok,
                round(in_cost, 6),
                c_tok,
                round(out_cost, 6),
                t_tok,
                round(tot_cost, 6),
            ])
            pool = self.openrouter_pool if self.is_openrouter_model(model) else self.openai_pool
            pool.add_tokens_and_check(t_tok)

    def handle_rate_limit_or_quota_error(self, model: str, failed_client: Optional[OpenAI] = None):
        """Thread-safe switch: Avoid duplicate index increment if another thread has already switched the client"""
        with self.lock:
            pool = self.openrouter_pool if self.is_openrouter_model(model) else self.openai_pool
            if failed_client is not None and pool._current_client is not failed_client:
                return
            print(f"\n🚨 [{pool.provider_name}] Caught quota or rate limit error; forcibly switching to the next key...")
            pool.switch_to_next_key()

    def reset_records(self):
        with self.lock:
            self.token_records = []

    def export_csv(self, filepath: str):
        with self.lock:
            records = list(self.token_records)

        total_input = sum(row[2] for row in records)
        total_in_cost = sum(row[3] for row in records)
        total_output = sum(row[4] for row in records)
        total_out_cost = sum(row[5] for row in records)
        total_combine = sum(row[6] for row in records)
        total_cost = sum(row[7] for row in records)

        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "stage", "model",
                "input", "input_cost_usd",
                "output", "output_cost_usd",
                "combine", "total_cost_usd"
            ])
            for row in records:
                writer.writerow(row)
            writer.writerow([
                "TOTAL", "ALL",
                total_input, round(total_in_cost, 6),
                total_output, round(total_out_cost, 6),
                total_combine, round(total_cost, 6)
            ])
        print(f"📊 Token and cost report exported to: {filepath} (Total Usage: {total_combine:,} tokens | Total Cost: ${total_cost:.4f} USD)")


# Global manager singleton
_KEY_MANAGER = DualEndpointKeyManager()


def setup_key_manager(api_keys: Union[str, List[str]], threshold: Union[int, List[int]] = 500_000):
    if isinstance(api_keys, str):
        api_keys = [api_keys]
    _KEY_MANAGER.configure(api_keys, threshold)


def reset_token_records():
    _KEY_MANAGER.reset_records()


def export_token_csv(filepath: str):
    _KEY_MANAGER.export_csv(filepath)


def record_token_usage(response, model: str = None, role_stage: str = "evo"):
    used_model = model if model else EVOLUTION_MODEL
    _KEY_MANAGER.record_usage_and_check(response, model=used_model, role_stage=role_stage)


# ==================== 3. General text generation wrapper====================
def run_LLM(
    system_prompt: str,
    user_prompt: str,
    api_key: str = None,
    temp: float = 0.6,
    model: str = None,
    max_retries: int = 3,
    role_stage: str = "evo",
) -> str:
    target_model = model if model is not None else EVOLUTION_MODEL
    is_openrouter = _KEY_MANAGER.is_openrouter_model(target_model)
    is_openai_reasoning = _KEY_MANAGER.is_openai_reasoning_model(target_model)
    rpm_retried = False

    for attempt in range(max_retries):
        client = None
        try:
            client = _KEY_MANAGER.get_client_for_model(target_model)
            system_role = "developer" if is_openai_reasoning else "system"

            kwargs = {
                "model": target_model,
                "messages": [
                    {"role": system_role, "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }

            if is_openrouter:
                kwargs["max_tokens"] = 3000  # Prevent open-source reasoning models' chain-of-thought from truncating SMILES
                kwargs["extra_body"] = {"provider": {"require_parameters": True}}
            else:
                kwargs["max_completion_tokens"] = 1500

            if not is_openai_reasoning:
                kwargs["temperature"] = temp

            response = client.chat.completions.create(**kwargs)
            _KEY_MANAGER.record_usage_and_check(response, model=target_model, role_stage=role_stage)
            return (response.choices[0].message.content or "").strip()

        except AllKeysExhaustedError:
            raise
        except Exception as e:
            err_msg = str(e)
            if any(k in err_msg.lower() for k in ["429", "spend_limit_exceeded", "insufficient_quota", "rate_limit"]):
                # Distinguish between transient concurrency rate limits (RPM) and permanent quota exhaustion (Quota/Spend Limit)
                is_hard_quota = any(k in err_msg.lower() for k in ["spend_limit_exceeded", "insufficient_quota"])
                if not is_hard_quota and not rpm_retried:
                    rpm_retried = True
                    wait_s = random.uniform(1.5, 3.0)
                    print(f"⏳ [RPM Rate Limit Backoff] Model {target_model} temporarily rate-limited; retrying in {wait_s:.1f}s...")
                    time.sleep(wait_s)
                    continue
                try:
                    _KEY_MANAGER.handle_rate_limit_or_quota_error(target_model, failed_client=client)
                    rpm_retried = False
                except AllKeysExhaustedError:
                    raise
                continue
            else:
                print(f"❌ Failed to call model {target_model} (Attempt {attempt + 1}/{max_retries}): {e}")
                time.sleep(1.0 * (attempt + 1))
    return ""


def run_LLM2(system_prompt: str, user_prompt: str, api_key: str = None, temp: float = 0.4) -> str:
    return run_LLM(system_prompt=system_prompt, user_prompt=user_prompt, temp=temp, role_stage="evo")


def run_LLM3(system_prompt: str, user_prompt: str, api_key: str = None, temp: float = 0.6) -> str:
    return run_LLM(system_prompt=system_prompt, user_prompt=user_prompt, temp=temp, role_stage="evo")


# ==================== 4. Structured output wrapper (anti-accidental fallback + 3-tier fallback protection) ====================
def _extract_json_object(raw_text: str) -> str:
    """Accurately extract the outermost JSON object from text that may contain surrounding conversational filler or Markdown code blocks."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw_text.strip(), flags=re.MULTILINE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def run_LLM_parse(
    system_prompt: str,
    user_prompt: str,
    response_format: Type[BaseModel],
    api_key: str = None,
    temp: float = 0.0,
    model: str = None,
    max_retries: int = 3,
    role_stage: str = "evo",
) -> Any:
    target_model = model if model is not None else EVOLUTION_MODEL
    is_openrouter = _KEY_MANAGER.is_openrouter_model(target_model)
    is_openai_reasoning = _KEY_MANAGER.is_openai_reasoning_model(target_model)
    use_fallback = False
    last_error_feedback = ""
    rpm_retried = False

    for attempt in range(max_retries):
        client = None
        try:
            client = _KEY_MANAGER.get_client_for_model(target_model)

            # ------------------------------------------------------------------
            # Path A: Native structured output (prioritize this path to avoid triggering fallback)
            # ------------------------------------------------------------------
            if not use_fallback:
                if not is_openrouter:
                    system_role = "developer" if is_openai_reasoning else "system"
                    parse_kwargs = {
                        "model": target_model,
                        "messages": [
                            {"role": system_role, "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "response_format": response_format,
                    }
                    if not is_openai_reasoning:
                        parse_kwargs["temperature"] = temp

                    response = client.beta.chat.completions.parse(**parse_kwargs)
                    _KEY_MANAGER.record_usage_and_check(response, model=target_model, role_stage=role_stage)
                    parsed_obj = response.choices[0].message.parsed
                    if parsed_obj is None:
                        raise ValueError("Native OpenAI parse returned an empty object。")
                    return parsed_obj
                else:
                    schema_dict = response_format.model_json_schema()
                    response = client.chat.completions.create(
                        model=target_model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=temp,
                        max_tokens=3000,
                        response_format={
                            "type": "json_schema",
                            "json_schema": {
                                "name": response_format.__name__,
                                "strict": True,
                                "schema": schema_dict,
                            },
                        },
                        extra_body={
                            "provider": {"require_parameters": True},
                            "plugins": [{"id": "response-healing"}],
                        },
                    )
                    _KEY_MANAGER.record_usage_and_check(response, model=target_model, role_stage=role_stage)
                    raw_content = response.choices[0].message.content or ""
                    json_str = _extract_json_object(raw_content)
                    return response_format.model_validate_json(json_str)

            # ------------------------------------------------------------------
            # # Path B: 3-tier fallback protection mechanism (including error-feedback retry, JSON boundary extraction, and Pydantic validation)
            # ------------------------------------------------------------------
            schema_json = json.dumps(response_format.model_json_schema(), ensure_ascii=False)
            retry_hint = (
                f"\n\n[PREVIOUS ATTEMPT FAILED VALIDATION]: {last_error_feedback}\n"
                f"Fix all missing fields, type mismatches, or syntax errors strictly."
                if last_error_feedback
                else ""
            )
            fallback_sys_prompt = (
                f"{system_prompt}\n\n"
                f"CRITICAL OUTPUT INSTRUCTION:\n"
                f"You must output a single valid JSON object strictly adhering to this JSON Schema:\n"
                f"{schema_json}\n"
                f"Output RAW JSON ONLY. Do NOT include markdown fences (```), explanations, or extra text."
                f"{retry_hint}"
            )

            raw_text = run_LLM(
                system_prompt=fallback_sys_prompt,
                user_prompt=user_prompt,
                temp=temp,
                model=target_model,
                max_retries=2,
                role_stage=role_stage,
            )
            if not raw_text:
                raise ValueError("Model returned an empty string in fallback mode。")

            cleaned_json_str = _extract_json_object(raw_text)
            data_dict = json.loads(cleaned_json_str)
            return response_format.model_validate(data_dict)

        except AllKeysExhaustedError:
            raise
        except Exception as e:
            err_msg = str(e)
            if any(k in err_msg.lower() for k in ["429", "spend_limit_exceeded", "insufficient_quota", "rate_limit"]):
                is_hard_quota = any(k in err_msg.lower() for k in ["spend_limit_exceeded", "insufficient_quota"])
                if not is_hard_quota and not rpm_retried:
                    rpm_retried = True
                    wait_s = random.uniform(1.5, 3.0)
                    print(f"⏳ [RPM Rate Limit Backoff] Structured parsing temporarily rate-limited; retrying in {wait_s:.1f}s...")
                    time.sleep(wait_s)
                    continue
                try:
                    _KEY_MANAGER.handle_rate_limit_or_quota_error(target_model, failed_client=client)
                    rpm_retried = False
                except AllKeysExhaustedError:
                    raise
                continue

            if not use_fallback and any(
                k in err_msg.lower() for k in ["response_format", "json_schema", "400", "unsupported"]
            ):
                print(f"⚠️ Model {target_model} endpoint does not support native json_schema; switching to protected prompt fallback mode...")
                use_fallback = True
                continue

            if isinstance(e, (json.JSONDecodeError, ValidationError)):
                last_error_feedback = str(e)[:400]

            print(f"⚠️ Structured parsing error (Attempt {attempt + 1}/{max_retries} | Fallback={use_fallback}): {e}")
            time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"❌ Model {target_model} failed to produce valid structured data after {max_retries} native and fallback retries.")
