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
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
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


class LLMClient:
    """Lightweight REST client supporting Gemini API and OpenAI-compatible Chat Completions with tool calling."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = 120,
    ) -> None:
        self.timeout_sec = timeout_sec
        gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        openai_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")

        if provider:
            self.provider = provider.lower()
        elif gemini_key and not os.environ.get("OPENAI_BASE_URL"):
            self.provider = "gemini"
        elif openai_key:
            self.provider = "openai"
        else:
            self.provider = "none"

        if self.provider == "gemini":
            self.api_key = gemini_key or ""
            self.model = model or os.environ.get("LLM_MODEL") or "gemini-2.5-flash"
            self.base_url = os.environ.get(
                "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
            ).rstrip("/")
        elif self.provider == "openai":
            self.api_key = openai_key or ""
            self.model = model or os.environ.get("LLM_MODEL") or "gpt-4o-mini"
            default_base = (
                "https://openrouter.ai/api/v1"
                if os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("OPENAI_API_KEY")
                else "https://api.openai.com/v1"
            )
            self.base_url = os.environ.get("OPENAI_BASE_URL", default_base).rstrip("/")
        else:
            self.api_key = ""
            self.model = model or "offline-deterministic-fallback"
            self.base_url = ""

    @property
    def is_configured(self) -> bool:
        return self.provider in ("gemini", "openai") and bool(self.api_key)

    def _post_with_retry(self, url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(1.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(1.5 * (2**attempt))
        raise RuntimeError(f"LLM request failed after retries: {type(last_err).__name__}: {last_err}")

    def chat_step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """Run one assistant turn and return `{text, tool_calls, raw_assistant_msg, input_tokens, output_tokens, latency_ms}`."""
        t0 = time.perf_counter()
        if self.provider == "gemini":
            res = self._gemini_step(system_prompt, messages, tools, temperature)
        elif self.provider == "openai":
            res = self._openai_step(system_prompt, messages, tools, temperature)
        else:
            raise RuntimeError(
                "No LLM API key configured. Set GEMINI_API_KEY or OPENAI_API_KEY (or pass --offline-fallback for local smoke tests)."
            )
        res["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        return res

    def _gemini_step(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: float,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": messages,
            "generationConfig": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = [{"functionDeclarations": tools}]
        else:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        data = self._post_with_retry(url, {"Content-Type": "application/json"}, payload)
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
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        full_msgs = [{"role": "system", "content": system_prompt}] + messages
        payload: Dict[str, Any] = {
            "model": self.model,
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

        return {
            "text": (msg.get("content") or "").strip(),
            "tool_calls": tool_calls,
            "raw_assistant_msg": msg,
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

        if self.provider == "gemini":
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
        elif self.provider == "openai":
            if mime_type.startswith("video/"):
                # ponytail: standard OpenAI Chat Completions inline image_url rejects raw mp4 on some endpoints;
                # extract metadata/copy context unless Gemini or video-capable endpoint is used.
                return (
                    {
                        "summary": f"Video asset ({media_path.name}) paired with copy: {ad_meta.get('ad_copy')}",
                        "note": "Use video_segment_metrics timestamps alongside Gemini multimodal for frame-level video inspection.",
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
            res = self.chat_step("You are a precise multimodal ad creative analyst.", messages, tools=None, temperature=0.0)
        else:
            return {"error": "no_llm_configured"}, {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0}

        try:
            parsed = extract_json_object(res["text"])
        except Exception:
            parsed = {"summary": res["text"]}
        stats = {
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
        ab_summaries = summarize_completed_ab_tests(request, case_evidence)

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
            if name == "get_case_overview":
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
                            "channel": c["channel"],
                            "language": c["language"],
                            "scope_eligible": c["scope_eligible"],
                            "scope_max_spend_usd": c["scope_max_spend_usd"],
                            "ad_max_spend_usd": c["ad_max_spend_usd"],
                            "upcoming_limit": c["upcoming_limit"],
                            "active_limit": c["active_limit"],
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
                            "secondary_report_ids": c["secondary_report_ids"],
                            "outcome_notes": c["outcome_notes"],
                        }
                        for c in candidates
                    ],
                    "completed_ab_tests": ab_summaries,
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
                            self.llm.provider,
                            self.llm.model,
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
                return solve_allocations(
                    request,
                    case_evidence,
                    candidates,
                    excluded_ad_ids=args.get("excluded_ad_ids"),
                    excluded_scope_ids=args.get("excluded_scope_ids"),
                    priority_scope_ids=args.get("priority_scope_ids"),
                    max_total_spend_usd=args.get("max_total_spend_usd"),
                )
            if name == "check_test_feasibility":
                return check_test_feasibility(
                    arm_cost_usd=float(args["arm_cost_usd"]),
                    available_for_test_usd=float(args["available_for_test_usd"]),
                    num_arms=int(args.get("num_arms", 2)),
                    one_time_fee_usd=float(args.get("one_time_fee_usd", 0.0)),
                    start_date=args.get("start_date"),
                    delivery_days=args.get("delivery_days"),
                    reporting_days=args.get("reporting_days"),
                    result_deadline=args.get("result_deadline"),
                )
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
            user_msg_text = (
                f"Solve marketing request `{case_id}` (campaign `{request['campaign_id']}`, as_of `{as_of}`, "
                f"decision_deadline `{deadline}`, budget `${request['budget_usd']}`, objective `{request['objective']}`, "
                f"success_event `{request['success_event']}`, secondary `{request['secondary_metric']} "
                f"{request['secondary_operator']} {request['secondary_limit_pct']}%`, "
                f"outcome_value_usd `{request.get('outcome_value_usd')}`, incentive_cost_usd `{request.get('incentive_cost_usd')}`).\n\n"
                f"Client Question:\n{request['question']}\n\n"
                "Use the available tools starting with `get_case_overview`, inspect creatives or peers if relevant to the question, "
                "and output the final JSON plan."
            )

            messages: List[Dict[str, Any]] = (
                [{"role": "user", "parts": [{"text": user_msg_text}]}]
                if self.llm.provider == "gemini"
                else [{"role": "user", "content": user_msg_text}]
            )

            for turn in range(1, self.max_turns + 1):
                use_tools = AGENT_TOOL_SCHEMAS if turn < self.max_turns else None
                step = self.llm.chat_step(CAMPAIGN_AGENT_SYSTEM_PROMPT, messages, tools=use_tools, temperature=0.1)
                call_rec = self.usage.record(
                    self.llm.provider,
                    self.llm.model,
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
                        break
                    except Exception as parse_err:
                        if turn == self.max_turns:
                            trace["parse_error"] = str(parse_err)
                            raw_plan = self._build_fallback_plan(
                                request, case_evidence, candidates, baseline_solve, ab_summaries
                            )
                            break
                        err_prompt = "Your response was not valid JSON. Return ONLY the final JSON object matching the schema."
                        if self.llm.provider == "gemini":
                            messages.append({"role": "user", "parts": [{"text": err_prompt}]})
                        else:
                            messages.append({"role": "user", "content": err_prompt})
                        continue

                # Execute requested tools and append tool responses
                if self.llm.provider == "gemini":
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

            if not raw_plan:
                raw_plan = self._build_fallback_plan(request, case_evidence, candidates, baseline_solve, ab_summaries)

        row, issues = verify_and_format_plan(
            request,
            raw_plan,
            case_evidence,
            candidates,
            fallback_solve=baseline_solve,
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
