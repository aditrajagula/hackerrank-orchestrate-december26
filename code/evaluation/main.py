"""End-to-end Evaluator (Evidence, Reasoning, Decision) and Token Usage / Cost Report generator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from metrics import CSV_COLUMNS, compute_candidate_metrics, solve_allocations
from tools import DatasetStore


def _build_valid_source_index(store: DatasetStore, request: Dict[str, Any], case_evidence: Dict[str, Any]) -> Tuple[Set[str], Set[str]]:
    """Return `(valid_as_of_ids, future_leaked_ids)` for auditing `evidence_refs_json` cutoff compliance."""
    cid = request["case_id"]
    camp_id = request["campaign_id"]
    as_of = request["as_of"]

    valid: Set[str] = {cid, camp_id}
    future: Set[str] = set()

    brief = store.briefs_by_campaign.get(camp_id)
    if brief:
        valid.add(brief["brief_file"])
        valid.add(Path(brief["brief_file"]).name)

    for ad in store.ads_by_campaign.get(camp_id, []):
        valid.add(ad["ad_id"])
        if ad.get("media_path"):
            valid.add(ad["media_path"])

    # Client scopes & reports
    for sc in store.scopes_by_case.get(cid, []):
        sid = sc["scope_id"]
        valid.add(sid)
        for d in store.deliveries_by_scope.get(sid, []):
            did = d["delivery_id"]
            if d["delivery_date"] <= as_of:
                valid.add(did)
            else:
                future.add(did)
            for o in store.outcomes_by_delivery.get(did, []):
                (valid if o["reported_on"] <= as_of else future).add(o["report_id"])
            for s in store.secondary_by_delivery.get(did, []):
                (valid if s["reported_on"] <= as_of else future).add(s["report_id"])
            for ab in store.ab_by_delivery.get(did, []):
                (valid if ab["reported_on"] <= as_of else future).add(ab["comparison_id"])
                (valid if ab["reported_on"] <= as_of else future).add(ab["arm_id"])
            for seg in store.video_segments_by_delivery.get(did, []):
                (valid if seg["reported_on"] <= as_of else future).add(seg["segment_report_id"])

        for (lim_sid, _), lims in store.limits_by_scope_ad.items():
            if lim_sid == sid:
                for lim in lims:
                    (valid if lim["reported_on"] <= as_of else future).add(lim["limit_id"])

    # Peer ads & reports under same campaign
    for ad in store.ads_by_campaign.get(camp_id, []):
        if ad.get("ad_source") == "peer":
            for d in store.deliveries_by_ad.get(ad["ad_id"], []):
                did = d["delivery_id"]
                valid.add(d["scope_id"])
                (valid if d["delivery_date"] <= as_of else future).add(did)
                for o in store.outcomes_by_delivery.get(did, []):
                    (valid if o["reported_on"] <= as_of else future).add(o["report_id"])
                for s in store.secondary_by_delivery.get(did, []):
                    (valid if s["reported_on"] <= as_of else future).add(s["report_id"])
                for seg in store.video_segments_by_delivery.get(did, []):
                    (valid if seg["reported_on"] <= as_of else future).add(seg["segment_report_id"])

    _ = case_evidence
    return valid, (future - valid)


def evaluate_single_case(
    store: DatasetStore,
    request: Dict[str, Any],
    row: Dict[str, str],
    trace: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate one `case_id` across Evidence, Reasoning, and Decision pillars."""
    cid = request["case_id"]
    as_of = request["as_of"]
    deadline = request.get("decision_deadline") or as_of
    budget = round(float(request["budget_usd"]), 2)

    case_ev = store.get_case_evidence(cid, as_of, deadline)
    gt_candidates = compute_candidate_metrics(request, case_ev)
    gt_cand_map = {(c["ad_id"], c["scope_id"]): c for c in gt_candidates}
    gt_solve = solve_allocations(request, case_ev, gt_candidates)
    valid_ids, future_ids = _build_valid_source_index(store, request, case_ev)

    ev_notes: List[str] = []
    rs_notes: List[str] = []
    dc_notes: List[str] = []

    # Parse JSON columns
    parsed: Dict[str, Any] = {}
    for col in [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]:
        try:
            val = json.loads(row.get(col, ""))
            if not isinstance(val, list):
                ev_notes.append(f"{col}_not_array")
                val = []
            parsed[col] = val
        except Exception:
            ev_notes.append(f"{col}_invalid_json")
            parsed[col] = []

    # 1. EVIDENCE CHECK
    tool_steps = [tc.get("tool") for tc in trace.get("tool_calls", [])]
    if "get_case_overview" not in tool_steps:
        ev_notes.append("missing_get_case_overview_tool_call")

    refs = parsed["evidence_refs_json"]
    if not refs:
        ev_notes.append("empty_evidence_refs")
    for ref in refs:
        sid = str(ref.get("source_id", ""))
        if sid in future_ids:
            ev_notes.append(f"cutoff_leakage:{sid}>as_of({as_of})")
        elif sid and sid not in valid_ids:
            ev_notes.append(f"unrecognized_source_id:{sid}")

    # 2. REASONING CHECK
    dms = parsed["decision_metrics_json"]
    if gt_candidates and not dms:
        rs_notes.append("missing_decision_metrics")
    for dm in dms:
        aid = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id")
        gt = gt_cand_map.get((aid, sid))
        if not gt:
            continue
        p_rep = dm.get("primary") or {}
        p_gt = gt["decision_metric"]["primary"]
        if p_rep.get("status") != p_gt["status"]:
            rs_notes.append(f"primary_status_mismatch:({aid},{sid}):{p_rep.get('status')}!={p_gt['status']}")
        elif p_gt["value"] is not None and p_rep.get("value") is not None:
            if abs(float(p_rep["value"]) - float(p_gt["value"])) > 0.05:
                rs_notes.append(f"primary_value_mismatch:({aid},{sid}):{p_rep.get('value')}!={p_gt['value']}")

        s_rep = dm.get("secondary") or {}
        s_gt = gt["decision_metric"]["secondary"]
        if s_rep.get("meets_limit") != s_gt["meets_limit"]:
            rs_notes.append(f"secondary_meets_limit_mismatch:({aid},{sid})")

    db_comp_ids = {ab["comparison_id"] for ab in case_ev["ab_tests"]}
    rep_comps = parsed["comparisons_json"]
    rep_analyzed_ids = {c.get("comparison_id") for c in rep_comps if c.get("status") == "analyzed"}
    missing_ab = db_comp_ids - rep_analyzed_ids
    if missing_ab:
        rs_notes.append(f"omitted_completed_ab_test:{sorted(missing_ab)}")

    for comp in rep_comps:
        st = comp.get("status")
        if st not in ("analyzed", "proposed"):
            rs_notes.append(f"invalid_comparison_status:{st}")
        if not isinstance(comp.get("arms"), list) or len(comp.get("arms", [])) < 2:
            rs_notes.append("comparison_needs_at_least_2_arms")
        if st == "proposed" and not comp.get("decision_rule"):
            rs_notes.append("proposed_test_missing_decision_rule")
        if "estimated_cost_usd" in comp and "available_for_test_usd" in comp:
            est = float(comp["estimated_cost_usd"])
            avail = float(comp["available_for_test_usd"])
            if comp.get("fits_budget") != (est <= avail + 1e-6):
                rs_notes.append("test_fits_budget_inconsistent")

    if not (row.get("rationale") or "").strip():
        rs_notes.append("empty_rationale")

    # 3. DECISION CHECK
    allocs = parsed["allocations_json"]
    try:
        unalloc = round(float(row.get("unallocated_budget_usd", "0")), 2)
    except ValueError:
        unalloc = -1.0
        dc_notes.append("invalid_unallocated_budget_usd")

    tot_alloc = 0.0
    scope_spend: Dict[str, float] = defaultdict(float)
    pair_spend: Dict[Tuple[str, str], float] = defaultdict(float)
    for a in allocs:
        aid = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id")
        amt = round(float(a.get("allocation_usd", 0.0)), 2)
        if amt < 0:
            dc_notes.append(f"negative_allocation:({aid},{sid})")
        tot_alloc = round(tot_alloc + amt, 2)
        scope_spend[sid] = round(scope_spend[sid] + amt, 2)
        pair_spend[(aid, sid)] = round(pair_spend[(aid, sid)] + amt, 2)

        sc = case_ev["scope_map"].get(sid)
        if not sc or sc.get("eligible") != 1:
            dc_notes.append(f"funded_ineligible_scope:{sid}")
        gt_c = gt_cand_map.get((aid, sid))
        if not gt_c:
            dc_notes.append(f"funded_unobserved_pair:({aid},{sid})")
        else:
            if not gt_c["fundable"]:
                dc_notes.append(f"funded_blocked_candidate:({aid},{sid}):{gt_c['blocked_reasons']}")
            if gt_c["ad_max_spend_usd"] is not None and pair_spend[(aid, sid)] > gt_c["ad_max_spend_usd"] + 1e-6:
                dc_notes.append(f"exceeded_ad_limit:({aid},{sid})")

    for sid, sp in scope_spend.items():
        sc = case_ev["scope_map"].get(sid)
        if sc and sc.get("max_spend_usd") is not None and sp > float(sc["max_spend_usd"]) + 1e-6:
            dc_notes.append(f"exceeded_scope_cap:{sid}")

    if abs((tot_alloc + unalloc) - budget) > 1e-2:
        dc_notes.append(f"budget_mismatch:{tot_alloc}+{unalloc}!={budget}")

    all_issues = ev_notes + rs_notes + dc_notes
    verdict = "PASS" if not all_issues else "FAIL"
    steps_summary = " -> ".join(tool_steps) if tool_steps else "no_tool_trace"
    if verdict == "PASS":
        reason = (
            f"Evidence bounded by {as_of} ({len(refs)} citations); metrics match settled snapshots; "
            f"allocated ${tot_alloc:g}/${budget:g} (unallocated ${unalloc:g}; optimal reference ${gt_solve['total_allocated_usd']})."
        )
    else:
        reason = "; ".join(all_issues)

    return {
        "case_id": cid,
        "verdict": verdict,
        "evidence_ok": len(ev_notes) == 0,
        "reasoning_ok": len(rs_notes) == 0,
        "decision_ok": len(dc_notes) == 0,
        "steps": steps_summary,
        "llm_calls_count": len(trace.get("llm_calls", [])),
        "reason": reason,
    }


def write_evaluation_md(eval_md_path: Path, results: List[Dict[str, Any]]) -> None:
    total = len(results)
    passed = sum(1 for r in results if r["verdict"] == "PASS")
    ev_pass = sum(1 for r in results if r["evidence_ok"])
    rs_pass = sum(1 for r in results if r["reasoning_ok"])
    dc_pass = sum(1 for r in results if r["decision_ok"])

    lines = [
        "# Agent Evaluation Report",
        "",
        "## Summary",
        "",
        f"- **Total Scored Cases Evaluated**: {total}",
        f"- **Overall PASS**: {passed} / {total} ({(passed / total * 100.0) if total else 0.0:.2f}%)",
        f"- **Evidence Checks Passed**: {ev_pass} / {total}",
        f"- **Reasoning Checks Passed**: {rs_pass} / {total}",
        f"- **Decision Checks Passed**: {dc_pass} / {total}",
        "",
        "## Per-Case Verdicts",
        "",
        "| Case ID | Verdict | Evidence | Reasoning | Decision | Agent Steps | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        safe_reason = r["reason"].replace("|", "/").replace("\n", " ")
        lines.append(
            f"| `{r['case_id']}` | **{r['verdict']}** | {'PASS' if r['evidence_ok'] else 'FAIL'} | "
            f"{'PASS' if r['reasoning_ok'] else 'FAIL'} | {'PASS' if r['decision_ok'] else 'FAIL'} | "
            f"`{r['steps']}` | {safe_reason} |"
        )
    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    eval_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_usage_report_md(usage_md_path: Path, num_requests: int, traces: List[Dict[str, Any]]) -> None:
    by_model: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(
        lambda: {"calls": 0, "in_tok": 0, "out_tok": 0, "tot_tok": 0, "cost": 0.0}
    )
    for tr in traces:
        for call in tr.get("llm_calls", []):
            key = (str(call.get("provider", "unknown")), str(call.get("model", "unknown")))
            by_model[key]["calls"] += 1
            by_model[key]["in_tok"] += int(call.get("input_tokens", 0))
            by_model[key]["out_tok"] += int(call.get("output_tokens", 0))
            by_model[key]["tot_tok"] += int(call.get("total_tokens", 0))
            by_model[key]["cost"] += float(call.get("estimated_cost_usd", 0.0))

    tot_calls = int(sum(v["calls"] for v in by_model.values()))
    tot_in = int(sum(v["in_tok"] for v in by_model.values()))
    tot_out = int(sum(v["out_tok"] for v in by_model.values()))
    tot_tok = int(sum(v["tot_tok"] for v in by_model.values()))
    tot_cost = float(sum(v["cost"] for v in by_model.values()))
    denom = max(1, num_requests)

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        "## Run Totals",
        "",
        f"- **Requests in Run**: {num_requests}",
        f"- **Total Model Calls**: {tot_calls}",
        f"- **Total Input Tokens**: {tot_in:,}",
        f"- **Total Output Tokens**: {tot_out:,}",
        f"- **Total Tokens**: {tot_tok:,}",
        f"- **Average Tokens per Request**: {tot_tok / denom:,.2f}",
        f"- **Estimated Total Cost (USD)**: ${tot_cost:.6f}",
        f"- **Estimated Average Cost per Request (USD)**: ${tot_cost / denom:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Est. Total Cost (USD) | Est. Cost / Request (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if by_model:
        for (prov, mod), st in sorted(by_model.items()):
            lines.append(
                f"| `{prov}` | `{mod}` | {int(st['calls']):,} | {int(st['in_tok']):,} | {int(st['out_tok']):,} | "
                f"{int(st['tot_tok']):,} | {st['tot_tok'] / denom:,.2f} | ${st['cost']:.6f} | ${st['cost'] / denom:.6f} |"
            )
    else:
        lines.append("| `none` | `offline-deterministic-fallback` | 0 | 0 | 0 | 0 | 0.00 | $0.000000 | $0.000000 |")

    usage_md_path.parent.mkdir(parents=True, exist_ok=True)
    usage_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_evaluation(
    requests_csv: Path,
    output_csv: Path,
    dataset_dir: Path,
    traces_dir: Path,
    eval_md_path: Path,
    usage_md_path: Path,
) -> Tuple[int, int]:
    store = DatasetStore(dataset_dir=dataset_dir, cache_path=CODE_DIR / ".cache" / "media_cache.json")
    with requests_csv.open("r", encoding="utf-8") as f:
        reqs = list(csv.DictReader(f))
    with output_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header_ok = reader.fieldnames == CSV_COLUMNS
        out_rows = {r["case_id"]: r for r in reader}

    if not header_ok:
        raise ValueError(f"Output CSV header mismatch: expected {CSV_COLUMNS}")

    results: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []

    for req in reqs:
        cid = req["case_id"]
        row = out_rows.get(cid)
        trace_file = traces_dir / f"{cid}.json"
        trace = json.loads(trace_file.read_text(encoding="utf-8")) if trace_file.exists() else {}
        traces.append(trace)
        if row is None:
            results.append(
                {
                    "case_id": cid,
                    "verdict": "FAIL",
                    "evidence_ok": False,
                    "reasoning_ok": False,
                    "decision_ok": False,
                    "steps": "missing_output_row",
                    "llm_calls_count": 0,
                    "reason": "Missing case_id row in output.csv",
                }
            )
            continue
        results.append(evaluate_single_case(store, req, row, trace))

    write_evaluation_md(eval_md_path, results)
    write_usage_report_md(usage_md_path, len(reqs), traces)
    passed = sum(1 for r in results if r["verdict"] == "PASS")
    print(f"Evaluator complete: {passed}/{len(results)} PASS -> {eval_md_path} & {usage_md_path}")
    return passed, len(results)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate generated output.csv and agent traces.")
    parser.add_argument("--input", default=str(REPO_ROOT / "dataset" / "marketing_requests.csv"))
    parser.add_argument("--output", default=str(REPO_ROOT / "output.csv"))
    parser.add_argument("--dataset-dir", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--traces-dir", default=str(CODE_DIR / "traces"))
    parser.add_argument("--eval-md", default=str(CODE_DIR / "evaluation" / "evaluation.md"))
    parser.add_argument("--usage-md", default=str(CODE_DIR / "evaluation" / "usage_report.md"))
    args = parser.parse_args()

    run_evaluation(
        requests_csv=Path(args.input),
        output_csv=Path(args.output),
        dataset_dir=Path(args.dataset_dir),
        traces_dir=Path(args.traces_dir),
        eval_md_path=Path(args.eval_md),
        usage_md_path=Path(args.usage_md),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
