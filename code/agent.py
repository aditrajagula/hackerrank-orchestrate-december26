"""Multi-provider tool-calling LLM Agent, multimodal media analyzer, trace recorder, and token/cost tracker."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from metrics import (
    build_default_evidence_refs,
    check_test_feasibility,
    compute_candidate_metrics,
    solve_allocations,
    summarize_completed_ab_tests,
    verify_and_format_plan,
)
from prompts import CAMPAIGN_AGENT_SYSTEM_PROMPT, MEDIA_INSPECTOR_PROMPT
from tools import AGENT_TOOL_SCHEMAS, DatasetStore, encode_media_base64


# Approximate USD per 1M tokens (input, output) for common models; overridable via env vars.
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gemini-3.8-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3-flash": (0.30, 2.50),
    "gemini-flash-lite": (0.10, 0.40),
    "gemini-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "llama-3.3-70b": (0.59, 0.79),
    "llama-3.1-8b": (0.05, 0.08),
    "qwen": (0.20, 0.60),
    "deepseek-chat": (0.27, 1.10),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-7-sonnet": (3.00, 15.00),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    env_in = os.environ.get("LLM_INPUT_COST_PER_1M")
    env_out = os.environ.get("LLM_OUTPUT_COST_PER_1M")
    if env_in is not None and env_out is not None:
        in_rate, out_rate = float(env_in), float(env_out)
    else:
        in_rate, out_rate = (0.30, 1.50)
        m_low = model.lower()
        for key, rates in MODEL_PRICING_PER_1M.items():
            if key in m_low:
                in_rate, out_rate = rates
                break
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 8)


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse JSON object from LLM text output, stripping markdown code fences if present."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(cleaned[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("Could not parse JSON object from model output")


class UsageTracker:
    """Thread-safe aggregator for LLM calls, tokens, and estimated USD cost."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: List[Dict[str, Any]] = []

    def record(
        self,
        provider: str,
        model: str,
        case_id: str,
        purpose: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
    ) -> Dict[str, Any]:
        cost = estimate_cost_usd(model, input_tokens, output_tokens)
        entry = {
            "provider": provider,
            "model": model,
            "case_id": case_id,
            "purpose": purpose,
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "total_tokens": int(input_tokens) + int(output_tokens),
            "estimated_cost_usd": cost,
            "latency_ms": int(latency_ms),
        }
        with self._lock:
            self.calls.append(entry)
        return entry

    def load_from_traces(self, traces: List[Dict[str, Any]]) -> None:
        with self._lock:
            self.calls = []
            for tr in traces:
                for call in tr.get("llm_calls", []):
                    self.calls.append(call)


class ProviderSwitchSignal(RuntimeError):
    """Raised when failover switches across wire protocols (e.g. Gemini -> OpenAI-compat) so the case restarts cleanly."""


def _collect_env_keys(*prefixes: str) -> List[str]:
    """Collect distinct API keys from `PREFIX`, `PREFIX_1..9`, and comma-separated `PREFIXS`."""
    found: List[str] = []
    for pref in prefixes:
        plural = f"{pref}S" if not pref.endswith("S") else pref
        for raw in [os.environ.get(pref, ""), os.environ.get(plural, "")]:
            for part in raw.split(","):
                k = part.strip()
                if k and k not in found:
                    found.append(k)
        for idx in range(1, 10):
            v = (os.environ.get(f"{pref}_{idx}") or "").strip()
            if v and v not in found:
                found.append(v)
    return found


class LLMClient:
    """Multi-key, multi-provider REST client supporting Gemini, Groq, OpenRouter, DeepSeek, Cerebras, and OpenAI."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = 120,
        rpm_limit: Optional[int] = None,
        fallback_models: Optional[List[str]] = None,
    ) -> None:
        self.timeout_sec = timeout_sec
        env_rpm = os.environ.get("LLM_RPM")
        self.rpm_limit = rpm_limit if rpm_limit is not None else (int(env_rpm) if env_rpm else 0)
        self._rate_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._next_allowed_ts = 0.0

        # Build ordered endpoint pool: each slot is {provider_label, wire, base_url, api_key, model}
        slots: List[Dict[str, str]] = []
        all_secrets: List[str] = []

        gemini_keys = _collect_env_keys("GEMINI_API_KEY", "GOOGLE_API_KEY")
        gemini_base = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        env_fb = os.environ.get("LLM_FALLBACK_MODELS")
        default_gem_models = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite-preview", "gemini-3-flash-preview"]
        gem_primary = (
            model
            if (model and (provider in (None, "gemini")))
            else (os.environ.get("GEMINI_MODEL") or os.environ.get("LLM_MODEL") or "gemini-3.5-flash-lite")
        )
        raw_fb = (
            fallback_models
            if fallback_models is not None
            else ([x.strip() for x in env_fb.split(",") if x.strip()] if env_fb else default_gem_models)
        )
        # Only include Gemini model names in Gemini slots
        gem_chain = [m for m in ([gem_primary] + [x for x in raw_fb if x != gem_primary]) if "gemini" in m.lower()]
        if not gem_chain:
            gem_chain = default_gem_models
        for gk in gemini_keys:
            all_secrets.append(gk)
            for gm in gem_chain:
                slots.append({"provider": "gemini", "wire": "gemini", "base_url": gemini_base, "api_key": gk, "model": gm})

        # OpenAI-compatible providers (Groq, OpenRouter, DeepSeek, Cerebras, generic OpenAI / Ollama)
        compat_specs = [
            ("groq", _collect_env_keys("GROQ_API_KEY"), "https://api.groq.com/openai/v1", os.environ.get("GROQ_MODEL") or "llama-3.3-70b-versatile"),
            ("openrouter", _collect_env_keys("OPENROUTER_API_KEY"), "https://openrouter.ai/api/v1", os.environ.get("OPENROUTER_MODEL") or "google/gemini-2.5-flash-lite"),
            ("deepseek", _collect_env_keys("DEEPSEEK_API_KEY"), "https://api.deepseek.com/v1", os.environ.get("DEEPSEEK_MODEL") or "deepseek-chat"),
            ("cerebras", _collect_env_keys("CEREBRAS_API_KEY"), "https://api.cerebras.ai/v1", os.environ.get("CEREBRAS_MODEL") or "llama-3.3-70b"),
            (
                "openai",
                _collect_env_keys("OPENAI_API_KEY"),
                os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
                os.environ.get("OPENAI_MODEL")
                or (os.environ.get("LLM_MODEL") if not (os.environ.get("LLM_MODEL") or "").lower().startswith("gemini-") else None)
                or "gpt-4o-mini",
            ),
        ]
        for p_label, p_keys, p_base, p_default_model in compat_specs:
            p_model = model if (model and provider in (p_label, "openai")) else p_default_model
            for pk in p_keys:
                all_secrets.append(pk)
                slots.append({"provider": p_label, "wire": "openai", "base_url": p_base, "api_key": pk, "model": p_model})

        if provider:
            req_p = provider.lower()
            preferred = [s for s in slots if s["provider"] == req_p or (req_p == "openai" and s["wire"] == "openai")]
            others = [s for s in slots if s not in preferred]
            slots = preferred + others

        self._all_secrets = all_secrets
        self.slots = slots
        self._slot_idx = 0

        if slots:
            self._apply_slot(slots[0])
            self.model_chain = [s["model"] for s in slots]
        else:
            self.provider = "none"
            self.wire = "none"
            self.api_key = ""
            self.model = model or "offline-deterministic-fallback"
            self.base_url = ""
            self.model_chain = [self.model]

    def _apply_slot(self, slot: Dict[str, str]) -> None:
        self.provider = slot["provider"]
        self.wire = slot["wire"]
        self.base_url = slot["base_url"]
        self.api_key = slot["api_key"]
        self.model = slot["model"]

    @property
    def is_configured(self) -> bool:
        return self.wire in ("gemini", "openai") and bool(self.api_key)

    def _pace_request(self) -> None:
        if self.rpm_limit and self.rpm_limit > 0:
            min_interval = 60.0 / float(self.rpm_limit)
            with self._rate_lock:
                now = time.monotonic()
                wait = self._next_allowed_ts - now
                if wait > 0:
                    time.sleep(wait)
                    now = time.monotonic()
                self._next_allowed_ts = now + min_interval

    def _scrub_secret(self, text: str) -> str:
        out = text or ""
        for sec in getattr(self, "_all_secrets", []) + ([self.api_key] if self.api_key else []):
            if sec:
                out = out.replace(sec, "[REDACTED]")
        return re.sub(r"(key=)[A-Za-z0-9._-]+", r"\1[REDACTED]", out)

    @staticmethod
    def _parse_retry_wait(resp: requests.Response, attempt: int) -> float:
        ra = resp.headers.get("Retry-After")
        if ra:
            try:
                return min(90.0, max(2.0, float(ra) + 1.0))
            except ValueError:
                pass
        try:
            body_text = resp.text or ""
            m = re.search(r'"retryDelay"\s*:\s*"([0-9.]+)s"', body_text)
            if m:
                return min(90.0, max(2.0, float(m.group(1)) + 1.5))
        except Exception:
            pass
        if resp.status_code == 429:
            return min(65.0, 5.0 * (2**attempt))
        return min(30.0, 2.0 * (2**attempt))

    def _post_with_retry(self, url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Dict[str, Any]:
        last_msg = "unknown error"
        max_attempts = 5
        for attempt in range(max_attempts):
            self._pace_request()
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
                if resp.status_code == 429:
                    body_raw = resp.text or ""
                    err_snippet = self._scrub_secret(body_raw[:450]).replace("\n", " ")
                    last_msg = f"HTTP 429: {err_snippet}"
                    # Fail fast & rotate only on daily/zero/billing quota exhaustion; wait out transient per-minute (RPM) limits
                    low_body = body_raw.lower()
                    is_daily_or_zero = (
                        "PerDay" in body_raw
                        or "limit: 0" in body_raw
                        or "insufficient_quota" in low_body
                        or "tokens per day" in low_body
                        or "requests per day" in low_body
                        or ("PerMinute" not in body_raw and "free_tier_requests" in body_raw and attempt >= 2)
                    )
                    if is_daily_or_zero:
                        raise RuntimeError(
                            f"Quota exhausted on model '{self.model}' ({err_snippet}). "
                            "Switch LLM_MODEL to a model with available quota or enable Tier-1 billing."
                        )
                    if attempt < max_attempts - 1:
                        time.sleep(self._parse_retry_wait(resp, attempt))
                        continue
                if resp.status_code in (500, 502, 503, 504):
                    err_snippet = self._scrub_secret((resp.text or "")[:300]).replace("\n", " ")
                    last_msg = f"HTTP {resp.status_code}: {err_snippet}"
                    if attempt < max_attempts - 1:
                        time.sleep(self._parse_retry_wait(resp, attempt))
                        continue
                if resp.status_code in (401, 402, 403):
                    err_snippet = self._scrub_secret((resp.text or "")[:450]).replace("\n", " ")
                    raise RuntimeError(f"Quota exhausted or auth/credits error on model '{self.model}' (HTTP {resp.status_code}): {err_snippet}")
                if resp.status_code >= 400:
                    err_snippet = self._scrub_secret((resp.text or "")[:450]).replace("\n", " ")
                    raise RuntimeError(f"HTTP {resp.status_code} from {self._scrub_secret(url)}: {err_snippet}")
                return resp.json()
            except RuntimeError:
                raise
            except Exception as exc:
                last_msg = f"{type(exc).__name__}: {self._scrub_secret(str(exc))}"
                if attempt < max_attempts - 1:
                    time.sleep(min(20.0, 2.0 * (2**attempt)))
        raise RuntimeError(f"LLM request failed after {max_attempts} attempts ({last_msg})")

    def _rotate_slot(self, failed_slot_idx: int) -> Optional[Dict[str, str]]:
        """Thread-safely advance to the next `(provider, api_key, model)` slot in `self.slots`."""
        with self._model_lock:
            if self._slot_idx != failed_slot_idx and self._slot_idx < len(self.slots):
                return self.slots[self._slot_idx]
            if failed_slot_idx + 1 < len(self.slots):
                self._slot_idx = failed_slot_idx + 1
                nxt = self.slots[self._slot_idx]
                self._apply_slot(nxt)
                return nxt
            return None

    def chat_step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.1,
        expected_wire: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run one assistant turn with automatic multi-key and multi-provider failover."""
        t0 = time.perf_counter()
        while True:
            cur_idx = self._slot_idx
            active_wire = getattr(self, "wire", self.provider)
            active_provider = self.provider
            active_model = self.model
            if expected_wire and active_wire != expected_wire:
                raise ProviderSwitchSignal(f"Wire protocol switched from {expected_wire} to {active_wire}")
            try:
                if active_wire == "gemini":
                    res = self._gemini_step(system_prompt, messages, tools, temperature, model_name=active_model)
                elif active_wire == "openai":
                    res = self._openai_step(system_prompt, messages, tools, temperature, model_name=active_model)
                else:
                    raise RuntimeError(
                        "No LLM API key configured. Set GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, DEEPSEEK_API_KEY, or OPENAI_API_KEY."
                    )
                res["provider"] = active_provider
                res["model"] = active_model
                res["latency_ms"] = int((time.perf_counter() - t0) * 1000)
                return res
            except RuntimeError as exc:
                if "Quota exhausted" in str(exc):
                    nxt = self._rotate_slot(cur_idx)
                    if nxt:
                        print(
                            f"  [Failover] {active_provider}/{active_model} exhausted -> switching to "
                            f"{nxt['provider']}/{nxt['model']} (slot {self._slot_idx + 1}/{len(self.slots)})..."
                        )
                        if expected_wire and nxt["wire"] != expected_wire:
                            raise ProviderSwitchSignal(f"Switched wire protocol to {nxt['wire']}")
                        continue
                raise

    def _gemini_step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: float,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        active_m = model_name or self.model
        url = f"{self.base_url}/models/{active_m}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": messages,
            "generationConfig": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = [{"functionDeclarations": tools}]
        else:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        data = self._post_with_retry(url, headers, payload)
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))

        candidates = data.get("candidates") or []
        parts = (candidates[0].get("content") or {}).get("parts", []) if candidates else []
        text_chunks: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for idx, p in enumerate(parts):
            if "text" in p and not p.get("thought"):
                text_chunks.append(p["text"])
            if "functionCall" in p:
                fc = p["functionCall"]
                tool_calls.append(
                    {
                        "id": f"call_{idx}_{fc['name']}",
                        "name": fc["name"],
                        "arguments": fc.get("args") or {},
                    }
                )
        return {
            "text": "\n".join(text_chunks).strip(),
            "tool_calls": tool_calls,
            "raw_assistant_msg": {"role": "model", "parts": parts},
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }

    def _openai_step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: float,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        active_m = model_name or self.model
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        full_msgs = [{"role": "system", "content": system_prompt}] + messages
        payload: Dict[str, Any] = {
            "model": active_m,
            "messages": full_msgs,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
        data = self._post_with_retry(url, headers, payload)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))

        msg = (data.get("choices") or [{}])[0].get("message") or {}
        tool_calls: List[Dict[str, Any]] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append({"id": tc.get("id", fn.get("name", "call")), "name": fn.get("name"), "arguments": args})

        clean_assistant_msg: Dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            clean_assistant_msg["tool_calls"] = msg["tool_calls"]

        return {
            "text": (msg.get("content") or "").strip(),
            "tool_calls": tool_calls,
            "raw_assistant_msg": clean_assistant_msg,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }

    def analyze_media(self, media_path: Path, mime_type: str, ad_meta: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
        """Multimodal inspection of `.jpg` or `.mp4` creative asset."""
        b64 = encode_media_base64(media_path)
        if not b64:
            return {"error": "media_too_large_or_missing"}, {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0}

        prompt_text = (
            f"Brand: {ad_meta.get('brand')} | Ad ID: {ad_meta.get('ad_id')} | Source: {ad_meta.get('ad_source')}\n"
            f"Ad Copy: {ad_meta.get('ad_copy')}\nCTA: {ad_meta.get('cta')}\n"
            f"{MEDIA_INSPECTOR_PROMPT}"
        )

        active_wire = getattr(self, "wire", self.provider)
        if active_wire == "gemini":
            messages = [
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": mime_type, "data": b64}},
                        {"text": prompt_text},
                    ],
                }
            ]
            res = self.chat_step("You are a precise multimodal ad creative analyst.", messages, tools=None, temperature=0.0)
        elif active_wire == "openai":
            if mime_type.startswith("video/"):
                return (
                    {
                        "summary": f"Video asset ({media_path.name}) paired with copy: {ad_meta.get('ad_copy')}",
                        "note": "Use video_segment_metrics timestamps alongside copy metadata.",
                    },
                    {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0},
                )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    ],
                }
            ]
            try:
                res = self.chat_step("You are a precise multimodal ad creative analyst.", messages, tools=None, temperature=0.0)
            except RuntimeError as exc:
                # Graceful fallback when a text-only OpenAI-compatible model (e.g. Llama-3.3-70B / DeepSeek) rejects image_url
                if "HTTP 400" in str(exc) or "HTTP 422" in str(exc):
                    return (
                        {
                            "summary": f"Still image asset ({media_path.name}) paired with copy: {ad_meta.get('ad_copy')} (CTA: {ad_meta.get('cta')})",
                            "note": "Text-only endpoint active; visual analysis deferred to catalog/test metadata.",
                        },
                        {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0},
                    )
                raise
        else:
            return {"error": "no_llm_configured"}, {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0}

        try:
            parsed = extract_json_object(res["text"])
        except Exception:
            parsed = {"summary": res["text"]}
        stats = {
            "provider": res.get("provider", self.provider),
            "model": res.get("model", self.model),
            "input_tokens": res["input_tokens"],
            "output_tokens": res["output_tokens"],
            "latency_ms": res["latency_ms"],
        }
        return parsed, stats


class CampaignAgent:
    """Orchestrates tool-calling LLM reasoning with deterministic metric calculation and guardrail verification."""

    def __init__(
        self,
        store: DatasetStore,
        llm: LLMClient,
        usage: UsageTracker,
        traces_dir: str | Path = "code/traces",
        max_turns: int = 6,
        offline_fallback: bool = False,
    ) -> None:
        self.store = store
        self.llm = llm
        self.usage = usage
        self.traces_dir = Path(traces_dir)
        self.max_turns = max_turns
        self.offline_fallback = offline_fallback

    def solve_case(self, request: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, Any]]:
        """Solve one marketing request and return `(formatted_csv_row, trace_dict)`."""
        case_id = request["case_id"]
        as_of = request["as_of"]
        deadline = request.get("decision_deadline") or as_of

        brief = self.store.get_campaign_brief(request["campaign_id"])
        case_evidence = self.store.get_case_evidence(case_id, as_of, deadline)
        candidates = compute_candidate_metrics(request, case_evidence)
        baseline_solve = solve_allocations(request, case_evidence, candidates)
        active_solve: Dict[str, Any] = baseline_solve
        last_feasibility: Optional[Dict[str, Any]] = None
        ab_summaries = summarize_completed_ab_tests(request, case_evidence)
        valid_source_ids, _ = self.store.get_valid_source_index(request)

        trace: Dict[str, Any] = {
            "case_id": case_id,
            "campaign_id": request["campaign_id"],
            "as_of": as_of,
            "decision_deadline": deadline,
            "budget_usd": float(request["budget_usd"]),
            "objective": request["objective"],
            "mode": "llm_agent" if self.llm.is_configured else "offline_fallback",
            "tool_calls": [],
            "llm_calls": [],
            "verifier_issues": [],
        }

        def _exec_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal active_solve, last_feasibility
            if name == "get_case_overview":
                ab_media_inspections: Dict[str, Any] = {}
                if self.llm.is_configured and ab_summaries:
                    ab_ad_ids = sorted({aid for ab in ab_summaries for arm in ab["arms"] for aid in arm["ad_ids"]})
                    for ab_aid in ab_ad_ids:
                        ad_row = self.store.ads_by_id.get(ab_aid, {})
                        if ad_row.get("media_path"):
                            ab_media_inspections[ab_aid] = _exec_tool("inspect_creative_media", {"ad_id": ab_aid})
                            trace["tool_calls"].append(
                                {"turn": 0, "tool": "inspect_creative_media", "args": {"ad_id": ab_aid}, "status": "ok"}
                            )
                return {
                    "request": request,
                    "campaign_brief": brief,
                    "scopes": case_evidence["scopes"],
                    "ads_catalog": [
                        {
                            "ad_id": a["ad_id"],
                            "brand": a["brand"],
                            "ad_source": a["ad_source"],
                            "ad_copy": a["ad_copy"],
                            "cta": a["cta"],
                            "media_path": a["media_path"],
                        }
                        for a in self.store.get_campaign_catalog(request["campaign_id"])
                        if a.get("ad_source") == "campaign"
                    ],
                    "candidate_metrics": [
                        {
                            "ad_id": c["ad_id"],
                            "scope_id": c["scope_id"],
                            "region": c["region"],
                            "audience": c["audience"],
                            "age_band": c["age_band"],
                            "channel": c["channel"],
                            "language": c["language"],
                            "scope_eligible": c["scope_eligible"],
                            "scope_max_spend_usd": c["scope_max_spend_usd"],
                            "ad_max_spend_usd": c["ad_max_spend_usd"],
                            "limit_unit_value_usd": c["limit_unit_value_usd"],
                            "upcoming_limit": c["upcoming_limit"],
                            "active_limit": c["active_limit"],
                            "hard_fundable": c["hard_fundable"],
                            "fundable": c["fundable"],
                            "blocked_reasons": c["blocked_reasons"],
                            "efficiency_per_usd": c["efficiency_per_usd"],
                            "decision_metric": c["decision_metric"],
                            "secondary_counts": {
                                "numerator": c["secondary_numerator"],
                                "denominator": c["secondary_denominator"],
                                "window_days": c["secondary_window_days"],
                            },
                            "delivery_ids": c["delivery_ids"],
                            "outcome_report_ids": c["outcome_report_ids"],
                            "all_outcome_snapshots": c["all_outcome_snapshots"],
                            "secondary_report_ids": c["secondary_report_ids"],
                            "outcome_notes": c["outcome_notes"],
                        }
                        for c in candidates
                    ],
                    "completed_ab_tests": ab_summaries,
                    "completed_ab_media_inspections": ab_media_inspections,
                    "baseline_optimal_allocation": baseline_solve,
                }
            if name == "get_peer_benchmarks":
                return self.store.get_peer_evidence(request["campaign_id"], as_of)
            if name == "inspect_creative_media":
                aid = str(args.get("ad_id", ""))

                def _mm_cb(p: Path, mime: str, ad_m: Dict[str, Any]) -> Dict[str, Any]:
                    parsed, st = self.llm.analyze_media(p, mime, ad_m)
                    if st["input_tokens"] or st["output_tokens"]:
                        rec = self.usage.record(
                            str(st.get("provider") or self.llm.provider),
                            str(st.get("model") or self.llm.model),
                            case_id,
                            f"inspect_media:{aid}",
                            st["input_tokens"],
                            st["output_tokens"],
                            st["latency_ms"],
                        )
                        trace["llm_calls"].append(rec)
                    return parsed

                return self.store.inspect_creative_media(
                    aid,
                    as_of=as_of,
                    allowed_scope_ids=set(case_evidence["scope_map"].keys()),
                    multimodal_analyzer=_mm_cb if self.llm.is_configured else None,
                )
            if name == "simulate_budget_allocation":
                active_solve = solve_allocations(
                    request,
                    case_evidence,
                    candidates,
                    booking_mode=str(args.get("booking_mode") or "fractional"),
                    per_ad_unit_value_usd=args.get("per_ad_unit_value_usd"),
                    excluded_ad_ids=args.get("excluded_ad_ids"),
                    excluded_scope_ids=args.get("excluded_scope_ids"),
                    priority_scope_ids=args.get("priority_scope_ids"),
                    max_total_spend_usd=args.get("max_total_spend_usd"),
                )
                return active_solve
            if name == "check_test_feasibility":
                last_feasibility = check_test_feasibility(
                    arm_cost_usd=float(args["arm_cost_usd"]),
                    available_for_test_usd=float(args["available_for_test_usd"]),
                    num_arms=int(args.get("num_arms", 2)),
                    one_time_fee_usd=float(args.get("one_time_fee_usd", 0.0)),
                    required_people_per_arm=args.get("required_people_per_arm"),
                    available_people_per_arm=args.get("available_people_per_arm"),
                    daily_assignable_per_arm=args.get("daily_assignable_per_arm"),
                    start_date=args.get("start_date"),
                    delivery_days=args.get("delivery_days"),
                    reporting_days=args.get("reporting_days"),
                    result_deadline=args.get("result_deadline"),
                )
                return last_feasibility
            return {"error": f"Unknown tool: {name}"}

        raw_plan: Dict[str, Any] = {}
        if not self.llm.is_configured:
            if not self.offline_fallback:
                raise RuntimeError(
                    "LLM API key is required for agent execution. Set GEMINI_API_KEY or OPENAI_API_KEY "
                    "(or pass --offline-fallback for local solver verification)."
                )
            # Record baseline deterministic tool trace in offline fallback test mode
            overview = _exec_tool("get_case_overview", {})
            trace["tool_calls"].append({"turn": 0, "tool": "get_case_overview", "args": {}, "status": "ok"})
            raw_plan = self._build_fallback_plan(request, case_evidence, candidates, baseline_solve, ab_summaries)
            _ = overview
        else:
            # Pre-execute get_case_overview at Turn 0 to save 1 round-trip API call on every case
            trace["tool_calls"].append({"turn": 0, "tool": "get_case_overview", "args": {}, "status": "ok"})
            overview = _exec_tool("get_case_overview", {})
            followup_tools = [t for t in AGENT_TOOL_SCHEMAS if t["name"] != "get_case_overview"]

            user_msg_text = (
                f"Solve marketing request `{case_id}`.\n\n"
                f"Client Question:\n{request['question']}\n\n"
                f"Case Overview (`get_case_overview` result, bounded by as_of `{as_of}`):\n"
                f"{json.dumps(overview, ensure_ascii=False)}\n\n"
                "If the question asks about video openings/timestamps, visual creative details, competitor/peer ads, "
                "custom allocation constraints, or A/B test pricing/timing feasibility, call the appropriate tool(s) "
                "(`inspect_creative_media`, `get_peer_benchmarks`, `simulate_budget_allocation`, `check_test_feasibility`) first. "
                "Otherwise, return the final JSON plan directly."
            )

            needs_unit_values = (
                request["objective"] == "net_value"
                and not str(request.get("outcome_value_usd") or "").strip()
                and any(c["hard_fundable"] and c["limit_unit_value_usd"] is None for c in candidates)
            )
            ql_prompt = (request.get("question") or "").lower()
            expects_test_pricing = any(
                kw in ql_prompt
                for kw in ("per arm", "each arm", "setup fee", "setup charge", "one-time", "production note")
            )
            expects_creative_or_test = any(
                kw in ql_prompt
                for kw in (
                    "testable sentence",
                    "propose a test",
                    "propose a single",
                    "draft a controlled test",
                    "design a test",
                    "design a comparison",
                    "recommend a text-only a/b test",
                    "recommend a test",
                    "follow-up that can isolate",
                    "sketch the two-arm",
                    "new creative",
                )
            )

            for _wire_attempt in range(3):
                case_wire = getattr(self.llm, "wire", self.llm.provider)
                messages: List[Dict[str, Any]] = (
                    [{"role": "user", "parts": [{"text": user_msg_text}]}]
                    if case_wire == "gemini"
                    else [{"role": "user", "content": user_msg_text}]
                )
                nudged_creative = False
                nudged_values = False
                turn = 0
                effective_max_turns = self.max_turns

                def _append_user_text(txt: str) -> None:
                    if case_wire == "gemini":
                        messages.append({"role": "user", "parts": [{"text": txt}]})
                    else:
                        messages.append({"role": "user", "content": txt})

                try:
                    while turn < effective_max_turns:
                        turn += 1
                        use_tools = followup_tools if turn < effective_max_turns else None
                        step = self.llm.chat_step(
                            CAMPAIGN_AGENT_SYSTEM_PROMPT,
                            messages,
                            tools=use_tools,
                            temperature=0.1,
                            expected_wire=case_wire,
                        )
                        call_rec = self.usage.record(
                            str(step.get("provider") or self.llm.provider),
                            str(step.get("model") or self.llm.model),
                            case_id,
                            f"agent_turn_{turn}",
                            step["input_tokens"],
                            step["output_tokens"],
                            step["latency_ms"],
                        )
                        trace["llm_calls"].append(call_rec)
                        messages.append(step["raw_assistant_msg"])

                        if not step["tool_calls"]:
                            try:
                                raw_plan = extract_json_object(step["text"])
                                comps_out = raw_plan.get("comparisons") or raw_plan.get("comparisons_json") or []
                                creats_out = (
                                    raw_plan.get("creative_recommendations")
                                    or raw_plan.get("creative_recommendations_json")
                                    or []
                                )
                                has_proposed = any(isinstance(c, dict) and c.get("status") == "proposed" for c in comps_out)
                                has_est_cost = any(
                                    isinstance(c, dict) and c.get("estimated_cost_usd") is not None for c in comps_out
                                )
                                simulated_with_values = any(
                                    t["tool"] == "simulate_budget_allocation" and t["args"].get("per_ad_unit_value_usd")
                                    for t in trace["tool_calls"]
                                )
                                if needs_unit_values and not simulated_with_values and not nudged_values:
                                    nudged_values = True
                                    effective_max_turns = max(effective_max_turns, turn + 2)
                                    _append_user_text(
                                        "This is a net_value request with per-ad signed contribution values in the question text. "
                                        "Call `simulate_budget_allocation` with `per_ad_unit_value_usd` (and `booking_mode` as required) "
                                        "and base your allocation on its result. Leave the budget unallocated only if no option has positive net value."
                                    )
                                    continue
                                if not nudged_creative:
                                    needs_tool_for_price = expects_test_pricing and not has_est_cost and last_feasibility is None
                                    if has_proposed and (not creats_out or needs_tool_for_price):
                                        nudged_creative = True
                                        effective_max_turns = max(effective_max_turns, turn + (2 if needs_tool_for_price else 1))
                                        _append_user_text(
                                            "Complete your proposed experiment fields: ensure `creative_recommendations` has the concrete "
                                            "creative brief (`ad_variant_id`, `element`, `proposed_change`, `reference`), and if test pricing "
                                            "was specified, call `check_test_feasibility` or include `estimated_cost_usd`, "
                                            "`available_for_test_usd`, and `fits_budget` in the proposed `comparisons` entry. "
                                            "Return the complete JSON object."
                                        )
                                        continue
                                    if expects_creative_or_test and not creats_out and not comps_out:
                                        nudged_creative = True
                                        effective_max_turns = max(effective_max_turns, turn + 1)
                                        _append_user_text(
                                            "Re-read every sentence of the client's question: in addition to budget allocation, "
                                            "it asks for a concrete creative edit/testable sentence/brief and/or a proposed A/B comparison. "
                                            "Populate `creative_recommendations` and `comparisons` accordingly and return the complete JSON object."
                                        )
                                        continue
                                break
                            except Exception as parse_err:
                                if turn >= effective_max_turns:
                                    trace["parse_error"] = str(parse_err)
                                    raw_plan = self._build_fallback_plan(
                                        request, case_evidence, candidates, baseline_solve, ab_summaries
                                    )
                                    break
                                _append_user_text(
                                    "Your response was not valid JSON. Return ONLY the final JSON object matching the schema."
                                )
                                continue

                        # Execute requested tools and append tool responses
                        if case_wire == "gemini":
                            fn_parts = []
                            for tc in step["tool_calls"]:
                                res_obj = _exec_tool(tc["name"], tc["arguments"])
                                trace["tool_calls"].append(
                                    {"turn": turn, "tool": tc["name"], "args": tc["arguments"], "status": "ok"}
                                )
                                fn_parts.append({"functionResponse": {"name": tc["name"], "response": res_obj}})
                            messages.append({"role": "user", "parts": fn_parts})
                        else:
                            for tc in step["tool_calls"]:
                                res_obj = _exec_tool(tc["name"], tc["arguments"])
                                trace["tool_calls"].append(
                                    {"turn": turn, "tool": tc["name"], "args": tc["arguments"], "status": "ok"}
                                )
                                messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tc["id"],
                                        "content": json.dumps(res_obj, ensure_ascii=False),
                                    }
                                )
                    break
                except ProviderSwitchSignal:
                    continue

            if not raw_plan:
                raw_plan = self._build_fallback_plan(request, case_evidence, candidates, baseline_solve, ab_summaries)

        trace["raw_plan"] = raw_plan  # LLM output before deterministic verification/repair (for audit)
        row, issues = verify_and_format_plan(
            request,
            raw_plan,
            case_evidence,
            candidates,
            fallback_solve=active_solve,
            last_feasibility=last_feasibility,
            valid_source_ids=valid_source_ids,
            auto_repair=True,
        )
        trace["verifier_issues"] = issues
        trace["final_row"] = row
        self._save_trace(case_id, trace)
        return row, trace

    @staticmethod
    def _build_fallback_plan(
        request: Dict[str, Any],
        case_evidence: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        baseline_solve: Dict[str, Any],
        ab_summaries: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        comparisons = []
        for ab in ab_summaries:
            arm_notes = []
            for a in ab["arms"]:
                p_val = a["primary"]["value"]
                s_val = a["secondary"]["value"]
                arm_notes.append(
                    f"{a['arm_id']} ({'/'.join(a['ad_ids'])}) primary={p_val} {a['primary']['unit']}, "
                    f"secondary={s_val}% (meets_limit={a['secondary']['meets_limit']})"
                )
            comparisons.append(
                {
                    "status": "analyzed",
                    "comparison_id": ab["comparison_id"],
                    "arms": [a["arm_id"] for a in ab["arms"]],
                    "varied": [ab["arms"][-1].get("changed_element") or "creative variant"],
                    "held_fixed": [ab["arms"][0].get("held_fixed") or "audience, placement, and spend"],
                    "finding": "; ".join(arm_notes),
                }
            )
        return {
            "allocations": baseline_solve["allocations"],
            "unallocated_budget_usd": baseline_solve["unallocated_budget_usd"],
            "decision_metrics": [c["decision_metric"] for c in candidates],
            "creative_recommendations": [],
            "comparisons": comparisons,
            "evidence_refs": build_default_evidence_refs(request, case_evidence, candidates, ab_summaries),
            "rationale": "",
        }

    def _save_trace(self, case_id: str, trace: Dict[str, Any]) -> None:
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.traces_dir / f"{case_id}.json"
        out_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
