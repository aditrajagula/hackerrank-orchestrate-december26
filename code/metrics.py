"""Deterministic metric calculator, Laminar-Cap Fractional Knapsack / LP solver, and output verifier."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
    from scipy.optimize import linprog
except ImportError:  # pragma: no cover
    np = None
    linprog = None


CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def clean_num(val: Optional[float], ndigits: int = 2) -> Optional[int | float]:
    if val is None:
        return None
    r = round(float(val), ndigits)
    if abs(r - round(r)) < 1e-9:
        return int(round(r))
    return r


def fmt_usd_str(val: float) -> str:
    n = clean_num(val, 2)
    return str(n if n is not None else 0)


def _eval_limit(value: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    if operator == "<":
        return value < limit - 1e-9
    if operator == ">":
        return value > limit + 1e-9
    return False


def _evaluate_delivery_outcomes(
    bundles: List[Dict[str, Any]],
    success_event: str,
    as_of: str,
) -> Tuple[Optional[int], str, List[str], List[str]]:
    """Pool latest qualifying outcome snapshots across deliveries for a single (ad, scope) or arm."""
    total_count = 0
    settled_n = 0
    pending_n = 0
    missing_n = 0
    partial_flag = False
    report_ids: List[str] = []
    notes: List[str] = []

    for b in bundles:
        matches = [o for o in b["latest_outcomes"] if o["event"] == success_event]
        if not matches:
            missing_n += 1
            continue
        rep = matches[-1]
        report_ids.append(rep["report_id"])
        mdef = (rep.get("measurement_definition") or "").lower()
        if "partial export" in mdef or "final day is incomplete" in mdef:
            partial_flag = True
        if rep.get("measurement_definition"):
            notes.append(f"{rep['report_id']}: {rep['measurement_definition']}")

        is_pending = (
            rep["count"] is None
            or (rep["settles_on"] is not None and rep["settles_on"] > as_of)
            or "pending" in mdef
            or "review still open" in mdef
        )
        if is_pending:
            pending_n += 1
        else:
            settled_n += 1
            total_count += int(rep["count"])

    if settled_n == len(bundles) and len(bundles) > 0:
        return total_count, ("partial_window" if partial_flag else "confirmed"), report_ids, notes
    if settled_n > 0 and (pending_n > 0 or missing_n > 0):
        return total_count, "partial_window", report_ids, notes
    if pending_n > 0:
        return None, "pending", report_ids, notes
    return None, "unavailable", report_ids, notes


def _evaluate_delivery_secondary(
    bundles: List[Dict[str, Any]],
    secondary_metric: str,
    as_of: str,
) -> Tuple[Optional[float], Optional[int], Optional[int], str, List[str], Optional[int]]:
    """Pool latest secondary metric numerator/denominator snapshots across deliveries."""
    total_num = 0
    total_den = 0
    settled_n = 0
    pending_n = 0
    missing_n = 0
    report_ids: List[str] = []
    max_window_days: Optional[int] = None

    for b in bundles:
        matches = [s for s in b["latest_secondary"] if s["metric"] == secondary_metric]
        if not matches:
            missing_n += 1
            continue
        rep = matches[-1]
        report_ids.append(rep["report_id"])
        if rep.get("window_days") is not None:
            max_window_days = max(max_window_days or 0, int(rep["window_days"]))

        is_pending = rep["numerator"] is None or (rep["settles_on"] is not None and rep["settles_on"] > as_of)
        if is_pending:
            pending_n += 1
            if rep["denominator"]:
                total_den += int(rep["denominator"])
        else:
            settled_n += 1
            total_num += int(rep["numerator"])
            total_den += int(rep["denominator"] or 0)

    if settled_n == len(bundles) and len(bundles) > 0:
        if total_den <= 0:
            return None, total_num, total_den, "unavailable", report_ids, max_window_days
        pct = round((total_num / total_den) * 100.0, 2)
        return pct, total_num, total_den, "confirmed", report_ids, max_window_days
    if settled_n > 0 and (pending_n > 0 or missing_n > 0):
        pct = round((total_num / total_den) * 100.0, 2) if total_den > 0 else None
        return pct, total_num, total_den, "partial_window", report_ids, max_window_days
    if pending_n > 0:
        return None, None, (total_den or None), "pending", report_ids, max_window_days
    return None, None, None, "unavailable", report_ids, max_window_days


def _compute_primary_metric_obj(
    objective: str,
    spend_usd: float,
    outcomes: Optional[int],
    out_status: str,
    outcome_value_usd: float,
    incentive_cost_usd: float,
) -> Tuple[Dict[str, Any], Optional[float]]:
    """Build the `primary` object for `decision_metrics_json` and return `(primary_dict, efficiency_per_usd)`."""
    unit_map = {
        "cost_per_outcome": "USD",
        "max_confirmed_outcomes": "count",
        "net_value": "USD",
    }
    unit = unit_map.get(objective, "USD")

    if outcomes is None or out_status in ("pending", "unavailable"):
        return {"name": objective, "value": None, "unit": unit, "status": out_status}, None

    if objective == "cost_per_outcome":
        if outcomes <= 0 or spend_usd <= 0:
            return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}, None
        cpo = round(spend_usd / outcomes, 2)
        eff = (outcomes / spend_usd) if out_status == "confirmed" else None
        return {"name": objective, "value": clean_num(cpo, 2), "unit": "USD", "status": out_status}, eff

    if objective == "max_confirmed_outcomes":
        eff = (outcomes / spend_usd) if (out_status == "confirmed" and spend_usd > 0 and outcomes > 0) else None
        return {"name": objective, "value": int(outcomes), "unit": unit, "status": out_status}, eff

    # net_value
    unit_margin = outcome_value_usd - incentive_cost_usd
    net_val = round(outcomes * unit_margin - spend_usd, 2)
    eff = (net_val / spend_usd) if (out_status == "confirmed" and spend_usd > 0 and net_val > 0) else None
    return {"name": objective, "value": clean_num(net_val, 2), "unit": "USD", "status": out_status}, eff


def compute_candidate_metrics(request: Dict[str, Any], case_evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Compute exact `as_of`-bounded metrics, eligibility, limits, and efficiency for all client (ad, scope) pairs."""
    as_of = request["as_of"]
    objective = request["objective"]
    success_event = request["success_event"]
    sec_metric = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])
    val_usd = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else 0.0
    inc_usd = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else 0.0

    scope_map = case_evidence["scope_map"]
    active_lim_map = {(l["scope_id"], l["ad_id"]): l for l in case_evidence["active_ad_limits"]}
    upcoming_lim_map = {(l["scope_id"], l["ad_id"]): l for l in case_evidence["upcoming_ad_limits"]}

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for b in case_evidence["deliveries"]:
        if b["ad"].get("ad_source") == "campaign":
            grouped[(b["delivery"]["ad_id"], b["delivery"]["scope_id"])].append(b)

    candidates: List[Dict[str, Any]] = []
    for (ad_id, scope_id), bundles in sorted(grouped.items(), key=lambda x: (x[0][1], x[0][0])):
        sc = scope_map.get(scope_id, {})
        spend_usd = round(sum(float(b["delivery"]["spend_usd"] or 0.0) for b in bundles), 2)
        impressions = sum(int(b["delivery"]["impressions"] or 0) for b in bundles)
        clicks = sum(int(b["delivery"]["clicks"] or 0) for b in bundles)

        outcomes, out_status, out_rep_ids, out_notes = _evaluate_delivery_outcomes(bundles, success_event, as_of)
        primary_obj, eff_per_usd = _compute_primary_metric_obj(
            objective, spend_usd, outcomes, out_status, val_usd, inc_usd
        )

        sec_pct, sec_num, sec_den, sec_status, sec_rep_ids, sec_win_days = _evaluate_delivery_secondary(
            bundles, sec_metric, as_of
        )
        meets_limit: Optional[bool] = None
        if sec_status == "confirmed" and sec_pct is not None:
            meets_limit = _eval_limit(sec_pct, sec_op, sec_limit)

        secondary_obj = {
            "name": sec_metric,
            "value": clean_num(sec_pct, 2),
            "unit": "percent",
            "status": sec_status,
            "operator": sec_op,
            "limit": clean_num(sec_limit, 2),
            "meets_limit": meets_limit,
        }

        act_lim = active_lim_map.get((scope_id, ad_id))
        up_lim = upcoming_lim_map.get((scope_id, ad_id))
        ad_cap_usd: Optional[float] = None
        if act_lim is not None:
            if act_lim["max_spend_usd"] is not None:
                ad_cap_usd = float(act_lim["max_spend_usd"])
            if act_lim["remaining_capacity"] is not None:
                if act_lim["remaining_capacity"] <= 0:
                    ad_cap_usd = 0.0
                elif outcomes and outcomes > 0 and spend_usd > 0:
                    cap_by_units = round(act_lim["remaining_capacity"] * (spend_usd / outcomes), 2)
                    ad_cap_usd = min(ad_cap_usd, cap_by_units) if ad_cap_usd is not None else cap_by_units

        reasons_blocked: List[str] = []
        if sc.get("eligible") != 1:
            reasons_blocked.append("scope_ineligible")
        if primary_obj["status"] != "confirmed" or eff_per_usd is None or eff_per_usd <= 0:
            reasons_blocked.append(f"primary_{primary_obj['status']}_or_nonpositive_efficiency")
        if secondary_obj["status"] != "confirmed":
            reasons_blocked.append(f"secondary_{secondary_obj['status']}")
        elif meets_limit is not True:
            reasons_blocked.append("secondary_limit_failed")
        if ad_cap_usd is not None and ad_cap_usd <= 0:
            reasons_blocked.append(f"ad_limit_zero ({act_lim['limit_id']})")
        if sc.get("max_spend_usd") is not None and float(sc["max_spend_usd"]) <= 0:
            reasons_blocked.append("scope_max_spend_zero")

        dm_entry: Dict[str, Any] = {
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "spend_usd": clean_num(spend_usd, 2),
            "qualifying_outcomes": outcomes,
            "primary": primary_obj,
            "secondary": secondary_obj,
        }

        candidates.append(
            {
                "ad_id": ad_id,
                "scope_id": scope_id,
                "region": sc.get("region"),
                "country": sc.get("country"),
                "audience": sc.get("audience"),
                "channel": sc.get("channel"),
                "language": sc.get("language"),
                "scope_eligible": sc.get("eligible") == 1,
                "scope_max_spend_usd": float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else None,
                "ad_max_spend_usd": ad_cap_usd,
                "active_limit": act_lim,
                "upcoming_limit": up_lim,
                "impressions": impressions,
                "clicks": clicks,
                "spend_usd": spend_usd,
                "qualifying_outcomes": outcomes,
                "secondary_numerator": sec_num,
                "secondary_denominator": sec_den,
                "secondary_window_days": sec_win_days,
                "efficiency_per_usd": round(eff_per_usd, 6) if eff_per_usd is not None else None,
                "fundable": len(reasons_blocked) == 0,
                "blocked_reasons": reasons_blocked,
                "decision_metric": dm_entry,
                "delivery_ids": [b["delivery"]["delivery_id"] for b in bundles],
                "outcome_report_ids": out_rep_ids,
                "secondary_report_ids": sec_rep_ids,
                "outcome_notes": out_notes,
            }
        )

    return candidates


def solve_allocations(
    request: Dict[str, Any],
    case_evidence: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    excluded_ad_ids: Optional[List[str]] = None,
    excluded_scope_ids: Optional[List[str]] = None,
    priority_scope_ids: Optional[List[str]] = None,
    max_total_spend_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Laminar-Cap Fractional Knapsack (Dual-Cap Greedy Water-Filling) with LP consistency check.
    Mathematically optimal for maximizing linear return / minimizing cost per outcome under nested ad + scope + total caps.
    """
    budget = float(request["budget_usd"])
    spend_ceiling = min(budget, float(max_total_spend_usd)) if max_total_spend_usd is not None else budget
    ex_ads = set(excluded_ad_ids or [])
    ex_scopes = set(excluded_scope_ids or [])
    prio_scopes = list(priority_scope_ids or [])
    prio_rank = {sid: idx for idx, sid in enumerate(prio_scopes)}

    fundable = [
        c
        for c in candidates
        if c["fundable"]
        and c["ad_id"] not in ex_ads
        and c["scope_id"] not in ex_scopes
        and (c["efficiency_per_usd"] or 0.0) > 0
    ]

    # Sort by explicit priority tier (if any), then descending marginal efficiency per USD
    fundable.sort(
        key=lambda c: (
            prio_rank.get(c["scope_id"], len(prio_scopes)),
            -(c["efficiency_per_usd"] or 0.0),
            c["scope_id"],
            c["ad_id"],
        )
    )

    rem_scope: Dict[str, float] = {}
    for sid, sc in case_evidence["scope_map"].items():
        rem_scope[sid] = float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else float("inf")

    rem_pool = spend_ceiling
    allocations: List[Dict[str, Any]] = []
    steps: List[str] = []

    for c in fundable:
        if rem_pool <= 1e-9:
            break
        sid = c["scope_id"]
        aid = c["ad_id"]
        ad_cap = c["ad_max_spend_usd"] if c["ad_max_spend_usd"] is not None else float("inf")
        amt = min(rem_pool, rem_scope.get(sid, float("inf")), ad_cap)
        amt = round(amt, 2)
        if amt > 0:
            allocations.append(
                {
                    "ad_variant_id": aid,
                    "scope": {"scope_id": sid},
                    "allocation_usd": clean_num(amt, 2),
                }
            )
            rem_pool = round(rem_pool - amt, 2)
            if rem_scope.get(sid, float("inf")) != float("inf"):
                rem_scope[sid] = round(rem_scope[sid] - amt, 2)
            steps.append(
                f"Allocated ${clean_num(amt, 2)} to ({aid}, {sid}) [eff={c['efficiency_per_usd']:.4f}/USD]"
            )

    total_allocated = round(sum(float(a["allocation_usd"]) for a in allocations), 2)
    unallocated = round(budget - total_allocated, 2)

    # Optional scipy.optimize.linprog verification when no custom priority ordering overrides pure objective
    lp_verified = None
    if linprog is not None and np is not None and not prio_scopes and len(fundable) > 1:
        n = len(fundable)
        c_vec = np.array([-(c["efficiency_per_usd"] or 0.0) for c in fundable], dtype=float)
        bounds = [
            (0.0, float(c["ad_max_spend_usd"]) if c["ad_max_spend_usd"] is not None else spend_ceiling)
            for c in fundable
        ]
        a_rows = [np.ones(n, dtype=float)]
        b_vals = [spend_ceiling]
        by_scope: Dict[str, List[int]] = defaultdict(list)
        for i, c in enumerate(fundable):
            by_scope[c["scope_id"]].append(i)
        for sid, idxs in by_scope.items():
            sc_cap = case_evidence["scope_map"][sid].get("max_spend_usd")
            if sc_cap is not None:
                row = np.zeros(n, dtype=float)
                for idx in idxs:
                    row[idx] = 1.0
                a_rows.append(row)
                b_vals.append(float(sc_cap))
        res = linprog(c_vec, A_ub=np.vstack(a_rows), b_ub=np.array(b_vals, dtype=float), bounds=bounds, method="highs")
        if res.success:
            greedy_obj = sum(
                float(a["allocation_usd"])
                * next(
                    c["efficiency_per_usd"]
                    for c in fundable
                    if c["ad_id"] == a["ad_variant_id"] and c["scope_id"] == a["scope"]["scope_id"]
                )
                for a in allocations
            )
            lp_obj = float(-res.fun)
            lp_verified = abs(greedy_obj - lp_obj) <= 1e-4

    return {
        "allocations": allocations,
        "total_allocated_usd": clean_num(total_allocated, 2),
        "unallocated_budget_usd": clean_num(unallocated, 2),
        "allocation_steps": steps,
        "lp_optimality_verified": lp_verified,
    }


def summarize_completed_ab_tests(request: Dict[str, Any], case_evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Deterministically summarize each completed `ab_tests` comparison visible by `as_of`."""
    as_of = request["as_of"]
    objective = request["objective"]
    success_event = request["success_event"]
    sec_metric = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])
    val_usd = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else 0.0
    inc_usd = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else 0.0

    deliv_bundle_map = {b["delivery"]["delivery_id"]: b for b in case_evidence["deliveries"]}
    summaries: List[Dict[str, Any]] = []

    for comp in case_evidence["ab_tests"]:
        arms_by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        arm_meta: Dict[str, Dict[str, Any]] = {}
        for row in comp["arms"]:
            arms_by_id[row["arm_id"]].append(row)
            arm_meta[row["arm_id"]] = row

        arm_details = []
        for arm_id in sorted(arms_by_id.keys()):
            rows = arms_by_id[arm_id]
            bundles = [deliv_bundle_map[r["delivery_id"]] for r in rows if r["delivery_id"] in deliv_bundle_map]
            spend = round(sum(float(b["delivery"]["spend_usd"] or 0.0) for b in bundles), 2)
            outcomes, out_status, out_rids, _ = _evaluate_delivery_outcomes(bundles, success_event, as_of)
            prim, _ = _compute_primary_metric_obj(objective, spend, outcomes, out_status, val_usd, inc_usd)
            sec_pct, sec_num, sec_den, sec_status, sec_rids, _ = _evaluate_delivery_secondary(bundles, sec_metric, as_of)
            meets = _eval_limit(sec_pct, sec_op, sec_limit) if (sec_status == "confirmed" and sec_pct is not None) else None
            meta = arm_meta[arm_id]
            arm_details.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": sorted({b["delivery"]["ad_id"] for b in bundles}),
                    "scope_ids": sorted({b["delivery"]["scope_id"] for b in bundles}),
                    "delivery_ids": [r["delivery_id"] for r in rows],
                    "spend_usd": clean_num(spend, 2),
                    "qualifying_outcomes": outcomes,
                    "primary": prim,
                    "secondary": {
                        "name": sec_metric,
                        "value": clean_num(sec_pct, 2),
                        "numerator": sec_num,
                        "denominator": sec_den,
                        "status": sec_status,
                        "operator": sec_op,
                        "limit": clean_num(sec_limit, 2),
                        "meets_limit": meets,
                    },
                    "assignment_method": meta.get("assignment_method"),
                    "changed_element": meta.get("changed_element"),
                    "held_fixed": meta.get("held_fixed"),
                    "outcome_report_ids": out_rids,
                    "secondary_report_ids": sec_rids,
                }
            )
        summaries.append({"comparison_id": comp["comparison_id"], "arms": arm_details})
    return summaries


def check_test_feasibility(
    arm_cost_usd: float,
    available_for_test_usd: float,
    num_arms: int = 2,
    one_time_fee_usd: float = 0.0,
    start_date: Optional[str] = None,
    delivery_days: Optional[int] = None,
    reporting_days: Optional[int] = None,
    result_deadline: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute proposed A/B test cost and schedule feasibility."""
    est_cost = round(float(arm_cost_usd) * int(num_arms) + float(one_time_fee_usd), 2)
    avail = round(float(available_for_test_usd), 2)
    out: Dict[str, Any] = {
        "estimated_cost_usd": clean_num(est_cost, 2),
        "available_for_test_usd": clean_num(avail, 2),
        "fits_budget": est_cost <= avail + 1e-9,
    }
    if result_deadline and start_date and (delivery_days is not None or reporting_days is not None):
        total_days = int(delivery_days or 0) + int(reporting_days or 0)
        finish_dt = date.fromisoformat(start_date) + timedelta(days=total_days)
        deadline_dt = date.fromisoformat(result_deadline)
        out["total_duration_days"] = total_days
        out["projected_settle_date"] = finish_dt.isoformat()
        out["result_deadline"] = result_deadline
        out["fits_deadline"] = finish_dt <= deadline_dt
    return out


def build_default_evidence_refs(
    request: Dict[str, Any],
    case_evidence: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    ab_summaries: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Construct verified baseline evidence citations (`source_id`, `detail`) for all records used."""
    refs: List[Dict[str, str]] = [
        {
            "source_id": request["case_id"],
            "detail": (
                f"${clean_num(float(request['budget_usd']), 2)} budget, objective {request['objective']}, "
                f"and {request['secondary_metric']} {request['secondary_operator']} {clean_num(float(request['secondary_limit_pct']), 2)}% as of {request['as_of']}."
            ),
        }
    ]
    for ab in ab_summaries:
        arm_str = ", ".join(f"{a['arm_id']} ({'/'.join(a['ad_ids'])})" for a in ab["arms"])
        refs.append({"source_id": ab["comparison_id"], "detail": f"Completed comparison across {arm_str}."})

    for c in candidates:
        for did in c["delivery_ids"]:
            refs.append(
                {
                    "source_id": did,
                    "detail": f"{c['ad_id']} in {c['scope_id']} spent ${clean_num(c['spend_usd'], 2)}.",
                }
            )
        for orid in c["outcome_report_ids"]:
            refs.append(
                {
                    "source_id": orid,
                    "detail": (
                        f"{c['ad_id']} in {c['scope_id']} recorded {c['qualifying_outcomes']} "
                        f"{request['success_event']} ({c['decision_metric']['primary']['status']})."
                    ),
                }
            )
        for srid in c["secondary_report_ids"]:
            sec = c["decision_metric"]["secondary"]
            refs.append(
                {
                    "source_id": srid,
                    "detail": (
                        f"{c['ad_id']} in {c['scope_id']} {sec['name']} status={sec['status']}, "
                        f"value={sec['value']}% ({c['secondary_numerator']}/{c['secondary_denominator']})."
                    ),
                }
            )
        if c["active_limit"]:
            lim = c["active_limit"]
            refs.append(
                {
                    "source_id": lim["limit_id"],
                    "detail": f"Active spend cap ${clean_num(lim['max_spend_usd'], 2)} for {c['ad_id']} in {c['scope_id']}.",
                }
            )
        if c["upcoming_limit"]:
            ulim = c["upcoming_limit"]
            refs.append(
                {
                    "source_id": ulim["limit_id"],
                    "detail": (
                        f"Next release for {c['ad_id']} in {c['scope_id']} takes effect {ulim['effective_on']}, "
                        f"after decision deadline {request['decision_deadline']}."
                    ),
                }
            )
    # Deduplicate by source_id preserving first occurrence
    deduped: List[Dict[str, str]] = []
    seen = set()
    for r in refs:
        sid = r.get("source_id")
        if sid and sid not in seen:
            seen.add(sid)
            deduped.append({"source_id": str(sid), "detail": str(r.get("detail", "")).strip()})
    return deduped


def verify_and_format_plan(
    request: Dict[str, Any],
    plan: Dict[str, Any],
    case_evidence: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    fallback_solve: Optional[Dict[str, Any]] = None,
    auto_repair: bool = True,
) -> Tuple[Dict[str, str], List[str]]:
    """
    Deterministic guardrail verifier. Checks budget conservation, eligibility, spend limits,
    secondary constraints, and JSON contract compliance; repairs invalid allocations if `auto_repair=True`.
    """
    issues: List[str] = []
    budget = round(float(request["budget_usd"]), 2)
    scope_map = case_evidence["scope_map"]
    cand_map = {(c["ad_id"], c["scope_id"]): c for c in candidates}

    raw_allocs = plan.get("allocations_json") if "allocations_json" in plan else plan.get("allocations", [])
    if not isinstance(raw_allocs, list):
        issues.append("allocations_not_list")
        raw_allocs = []

    norm_allocs: List[Dict[str, Any]] = []
    scope_totals: Dict[str, float] = defaultdict(float)
    ad_scope_totals: Dict[Tuple[str, str], float] = defaultdict(float)

    for item in raw_allocs:
        if not isinstance(item, dict):
            issues.append("allocation_item_not_dict")
            continue
        aid = item.get("ad_variant_id") or item.get("ad_id")
        sc_field = item.get("scope")
        sid = sc_field.get("scope_id") if isinstance(sc_field, dict) else item.get("scope_id")
        try:
            amt = round(float(item.get("allocation_usd", 0.0)), 2)
        except (TypeError, ValueError):
            issues.append(f"invalid_allocation_amount:{item}")
            continue
        if amt <= 0:
            continue
        sc = scope_map.get(sid)
        if not sc or sc.get("eligible") != 1:
            issues.append(f"ineligible_or_unknown_scope:{sid}")
        cand = cand_map.get((aid, sid))
        if not cand:
            issues.append(f"unobserved_candidate:({aid},{sid})")
        else:
            if not cand["fundable"]:
                issues.append(f"non_fundable_candidate:({aid},{sid}):{cand['blocked_reasons']}")
            if cand["ad_max_spend_usd"] is not None and ad_scope_totals[(aid, sid)] + amt > cand["ad_max_spend_usd"] + 1e-6:
                issues.append(f"exceeds_ad_limit:({aid},{sid})")
        scope_totals[sid] += amt
        ad_scope_totals[(aid, sid)] += amt
        if sc and sc.get("max_spend_usd") is not None and scope_totals[sid] > float(sc["max_spend_usd"]) + 1e-6:
            issues.append(f"exceeds_scope_cap:{sid}")
        norm_allocs.append({"ad_variant_id": str(aid), "scope": {"scope_id": str(sid)}, "allocation_usd": clean_num(amt, 2)})

    tot_alloc = round(sum(float(a["allocation_usd"]) for a in norm_allocs), 2)
    if tot_alloc > budget + 1e-6:
        issues.append(f"total_allocation_exceeds_budget:{tot_alloc}>{budget}")

    raw_unalloc = plan.get("unallocated_budget_usd")
    if raw_unalloc is None:
        unalloc = round(budget - tot_alloc, 2)
    else:
        try:
            unalloc = round(float(raw_unalloc), 2)
        except (TypeError, ValueError):
            issues.append("invalid_unallocated_budget")
            unalloc = round(budget - tot_alloc, 2)

    if abs((tot_alloc + unalloc) - budget) > 1e-2:
        issues.append(f"budget_reconciliation_mismatch:{tot_alloc}+{unalloc}!={budget}")

    # Auto-repair allocations to certified solver output if hard allocation constraint failed
    if issues and auto_repair and fallback_solve is not None:
        hard_prefixes = (
            "ineligible_or_unknown_scope",
            "unobserved_candidate",
            "non_fundable_candidate",
            "exceeds_ad_limit",
            "exceeds_scope_cap",
            "total_allocation_exceeds_budget",
            "budget_reconciliation_mismatch",
            "allocations_not_list",
        )
        if any(iss.startswith(hard_prefixes) for iss in issues):
            norm_allocs = fallback_solve["allocations"]
            unalloc = float(fallback_solve["unallocated_budget_usd"])
            issues.append("auto_repaired_to_certified_solver_allocation")

    # Always emit complete ground-truth decision_metrics_json if agent omitted or malformed it
    dms = plan.get("decision_metrics_json") if "decision_metrics_json" in plan else plan.get("decision_metrics")
    if not isinstance(dms, list) or not dms:
        dms = [c["decision_metric"] for c in candidates]

    creatives = (
        plan.get("creative_recommendations_json")
        if "creative_recommendations_json" in plan
        else plan.get("creative_recommendations", [])
    )
    if not isinstance(creatives, list):
        creatives = []

    comparisons = plan.get("comparisons_json") if "comparisons_json" in plan else plan.get("comparisons", [])
    if not isinstance(comparisons, list):
        comparisons = []

    ev_refs = plan.get("evidence_refs_json") if "evidence_refs_json" in plan else plan.get("evidence_refs", [])
    if not isinstance(ev_refs, list) or not ev_refs:
        ev_refs = build_default_evidence_refs(
            request, case_evidence, candidates, summarize_completed_ab_tests(request, case_evidence)
        )
    else:
        # Ensure case_id is cited and deduplicate
        seen_ids = set()
        cleaned_refs = []
        for r in ev_refs:
            if isinstance(r, dict) and r.get("source_id"):
                sid = str(r["source_id"])
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    cleaned_refs.append({"source_id": sid, "detail": str(r.get("detail", "")).strip()})
        ev_refs = cleaned_refs

    rationale = str(plan.get("rationale") or "").strip()
    rationale = " ".join(rationale.split())  # single-line clean prose
    if not rationale:
        if norm_allocs:
            parts = [f"${a['allocation_usd']} to {a['ad_variant_id']} in {a['scope']['scope_id']}" for a in norm_allocs]
            rationale = (
                f"Allocate {', '.join(parts)} based on confirmed {request['objective']} within the "
                f"{request['secondary_metric']} limit ({request['secondary_operator']} {clean_num(float(request['secondary_limit_pct']), 2)}%) "
                f"as of {request['as_of']}, leaving ${fmt_usd_str(unalloc)} unallocated."
            )
        else:
            rationale = (
                f"Leave ${fmt_usd_str(unalloc)} unallocated as of {request['as_of']} because no eligible placement "
                f"has confirmed outcomes meeting {request['secondary_metric']} {request['secondary_operator']} "
                f"{clean_num(float(request['secondary_limit_pct']), 2)}%."
            )

    def _compact(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    row = {
        "case_id": request["case_id"],
        "allocations_json": _compact(norm_allocs),
        "unallocated_budget_usd": fmt_usd_str(unalloc),
        "decision_metrics_json": _compact(dms),
        "creative_recommendations_json": _compact(creatives),
        "comparisons_json": _compact(comparisons),
        "evidence_refs_json": _compact(ev_refs),
        "rationale": rationale,
    }
    return row, issues
