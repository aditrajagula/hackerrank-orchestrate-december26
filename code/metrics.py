"""Deterministic metric calculator, Laminar-Cap / Single-Block solver, test feasibility, and output verifier."""

from __future__ import annotations

import json
import math
import re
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

CONTRIB_RE = re.compile(r"contribution\s+is\s+\$([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)

ALLOWED_COMPARISON_KEYS = {
    "status",
    "comparison_id",
    "arms",
    "varied",
    "held_fixed",
    "finding",
    "decision_rule",
    "estimated_cost_usd",
    "available_for_test_usd",
    "fits_budget",
    "fits_deadline",
}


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
    outcome_value_usd: Optional[float],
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
    if outcome_value_usd is None:
        # Per-ad unit contribution must come from signed terms in prompt or ad_limits.reason
        return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}, None
    unit_margin = outcome_value_usd - incentive_cost_usd
    net_val = round(outcomes * unit_margin - spend_usd, 2)
    eff = (net_val / spend_usd) if (out_status == "confirmed" and spend_usd > 0 and net_val > 0) else None
    return {"name": objective, "value": clean_num(net_val, 2), "unit": "USD", "status": out_status}, eff


def compute_candidate_metrics(request: Dict[str, Any], case_evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Compute exact `as_of`-bounded metrics, eligibility, limits, funnel snapshots, and efficiency for client (ad, scope) pairs."""
    as_of = request["as_of"]
    objective = request["objective"]
    success_event = request["success_event"]
    sec_metric = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])
    has_csv_val = bool(str(request.get("outcome_value_usd") or "").strip())
    csv_val_usd: Optional[float] = float(request["outcome_value_usd"]) if has_csv_val else None
    inc_usd = float(request["incentive_cost_usd"]) if str(request.get("incentive_cost_usd") or "").strip() else 0.0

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

        act_lim = active_lim_map.get((scope_id, ad_id))
        up_lim = upcoming_lim_map.get((scope_id, ad_id))

        limit_unit_value_usd: Optional[float] = None
        if act_lim and act_lim.get("reason"):
            m_val = CONTRIB_RE.search(act_lim["reason"])
            if m_val:
                limit_unit_value_usd = float(m_val.group(1))

        effective_unit_val = csv_val_usd if csv_val_usd is not None else limit_unit_value_usd

        outcomes, out_status, out_rep_ids, out_notes = _evaluate_delivery_outcomes(bundles, success_event, as_of)
        primary_obj, eff_per_usd = _compute_primary_metric_obj(
            objective, spend_usd, outcomes, out_status, effective_unit_val, inc_usd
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

        # Separate hard safety/compliance eligibility from economic positivity (which may depend on prompt per-ad terms)
        hard_blocked: List[str] = []
        if sc.get("eligible") != 1:
            hard_blocked.append("scope_ineligible")
        if out_status != "confirmed" or outcomes is None or outcomes <= 0 or spend_usd <= 0:
            hard_blocked.append(f"outcomes_{out_status}_or_zero")
        if secondary_obj["status"] != "confirmed":
            hard_blocked.append(f"secondary_{secondary_obj['status']}")
        elif meets_limit is not True:
            hard_blocked.append("secondary_limit_failed")
        if ad_cap_usd is not None and ad_cap_usd <= 0:
            hard_blocked.append(f"ad_limit_zero ({act_lim['limit_id']})")
        if sc.get("max_spend_usd") is not None and float(sc["max_spend_usd"]) <= 0:
            hard_blocked.append("scope_max_spend_zero")

        reasons_blocked = list(hard_blocked)
        if not hard_blocked and (eff_per_usd is None or eff_per_usd <= 0):
            if objective == "net_value" and effective_unit_val is None:
                reasons_blocked.append("awaiting_per_ad_signed_unit_value_from_prompt")
            else:
                reasons_blocked.append("nonpositive_economic_return")

        # Collect all visible funnel & reconciliation outcome snapshots up to as_of
        all_snapshots: List[Dict[str, Any]] = []
        for b in bundles:
            for snap in b.get("all_outcome_snapshots_up_to_cutoff", []):
                all_snapshots.append(
                    {
                        "report_id": snap["report_id"],
                        "delivery_id": snap["delivery_id"],
                        "event": snap["event"],
                        "stage": snap["stage"],
                        "count": snap["count"],
                        "reported_on": snap["reported_on"],
                        "settles_on": snap["settles_on"],
                        "measurement_definition": snap["measurement_definition"],
                    }
                )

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
                "age_band": sc.get("age_band"),
                "scope_eligible": sc.get("eligible") == 1,
                "scope_max_spend_usd": float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else None,
                "ad_max_spend_usd": ad_cap_usd,
                "limit_unit_value_usd": limit_unit_value_usd,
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
                "hard_fundable": len(hard_blocked) == 0,
                "fundable": len(reasons_blocked) == 0,
                "hard_blocked_reasons": hard_blocked,
                "blocked_reasons": reasons_blocked,
                "decision_metric": dm_entry,
                "delivery_ids": [b["delivery"]["delivery_id"] for b in bundles],
                "outcome_report_ids": out_rep_ids,
                "all_outcome_snapshots": all_snapshots,
                "secondary_report_ids": sec_rep_ids,
                "outcome_notes": out_notes,
            }
        )

    return candidates


def solve_allocations(
    request: Dict[str, Any],
    case_evidence: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    booking_mode: str = "fractional",
    per_ad_unit_value_usd: Optional[Dict[str, float]] = None,
    excluded_ad_ids: Optional[List[str]] = None,
    excluded_scope_ids: Optional[List[str]] = None,
    priority_scope_ids: Optional[List[str]] = None,
    max_total_spend_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Budget allocation solver supporting:
    - `booking_mode='fractional'`: Laminar-Cap Fractional Knapsack (Dual-Cap Greedy Water-Filling + SciPy LP check).
    - `booking_mode='single_block'`: 0-1 Single Complete Block reservation selector with floored projected outcomes
      and optional per-ad signed contribution terms (`per_ad_unit_value_usd`).
    """
    budget = float(request["budget_usd"])
    objective = request["objective"]
    spend_ceiling = min(budget, float(max_total_spend_usd)) if max_total_spend_usd is not None else budget
    ex_ads = set(excluded_ad_ids or [])
    ex_scopes = set(excluded_scope_ids or [])
    prio_scopes = list(priority_scope_ids or [])
    prio_rank = {sid: idx for idx, sid in enumerate(prio_scopes)}

    has_csv_val = bool(str(request.get("outcome_value_usd") or "").strip())
    csv_val_usd: Optional[float] = float(request["outcome_value_usd"]) if has_csv_val else None
    inc_usd = float(request["incentive_cost_usd"]) if str(request.get("incentive_cost_usd") or "").strip() else 0.0
    per_ad_vals: Dict[str, float] = {str(k): float(v) for k, v in (per_ad_unit_value_usd or {}).items()}

    def _unit_val_for(c: Dict[str, Any]) -> Optional[float]:
        if c["ad_id"] in per_ad_vals:
            return per_ad_vals[c["ad_id"]]
        if c.get("limit_unit_value_usd") is not None:
            return float(c["limit_unit_value_usd"])
        return csv_val_usd

    # Recompute decision_metrics when per_ad_unit_value_usd supplies unit values
    updated_dms: List[Dict[str, Any]] = []
    cand_eff: Dict[Tuple[str, str], Optional[float]] = {}
    for c in candidates:
        uval = _unit_val_for(c)
        out_st = (
            "confirmed"
            if (c["qualifying_outcomes"] is not None and not any(r.startswith("outcomes_") for r in c["hard_blocked_reasons"]))
            else c["decision_metric"]["primary"]["status"]
        )
        prim_obj, eff = _compute_primary_metric_obj(
            objective, c["spend_usd"], c["qualifying_outcomes"], out_st, uval, inc_usd
        )
        cand_eff[(c["ad_id"], c["scope_id"])] = eff
        dm_copy = dict(c["decision_metric"])
        dm_copy["primary"] = prim_obj
        updated_dms.append(dm_copy)

    if booking_mode == "single_block":
        block_evals: List[Dict[str, Any]] = []
        best_choice: Optional[Tuple[float, float, Dict[str, Any], float, int, Optional[float]]] = None

        for idx, c in enumerate(candidates):
            aid, sid = c["ad_id"], c["scope_id"]
            if not c["hard_fundable"] or aid in ex_ads or sid in ex_scopes:
                continue
            sc_cap = c["scope_max_spend_usd"]
            ad_cap = c["ad_max_spend_usd"]
            if ad_cap is not None:
                block_usd = round(float(ad_cap), 2)
                if block_usd > spend_ceiling + 1e-6 or (sc_cap is not None and block_usd > sc_cap + 1e-6):
                    block_evals.append(
                        {"ad_id": aid, "scope_id": sid, "block_usd": block_usd, "fits_caps": False, "reason": "exceeds_budget_or_scope_cap"}
                    )
                    continue
            elif sc_cap is not None:
                block_usd = round(min(spend_ceiling, float(sc_cap)), 2)
            else:
                block_usd = round(spend_ceiling, 2)

            if block_usd <= 0 or not c["qualifying_outcomes"] or c["spend_usd"] <= 0:
                continue

            proj_outcomes = int(math.floor((block_usd / c["spend_usd"]) * c["qualifying_outcomes"] + 1e-9))
            uval = _unit_val_for(c)
            proj_net_val: Optional[float] = None
            if objective == "net_value":
                if uval is None:
                    continue
                proj_net_val = round(proj_outcomes * (uval - inc_usd) - block_usd, 2)
                score = proj_net_val
                is_positive = proj_net_val > 0
                # Reflect projected net_value on decision_metrics when evaluated as a block reservation
                updated_dms[idx] = {
                    **updated_dms[idx],
                    "primary": {"name": "net_value", "value": clean_num(proj_net_val, 2), "unit": "USD", "status": "projected"},
                }
            elif objective == "max_confirmed_outcomes":
                score = float(proj_outcomes)
                is_positive = proj_outcomes > 0
                updated_dms[idx] = {
                    **updated_dms[idx],
                    "primary": {"name": "max_confirmed_outcomes", "value": proj_outcomes, "unit": "count", "status": "projected"},
                }
            else:
                if proj_outcomes <= 0:
                    continue
                proj_cpo = round(block_usd / proj_outcomes, 2)
                score = -proj_cpo
                is_positive = True

            block_evals.append(
                {
                    "ad_id": aid,
                    "scope_id": sid,
                    "block_usd": clean_num(block_usd, 2),
                    "fits_caps": True,
                    "projected_whole_outcomes": proj_outcomes,
                    "projected_net_value_usd": clean_num(proj_net_val, 2) if proj_net_val is not None else None,
                }
            )
            if is_positive:
                tie_eff = cand_eff.get((aid, sid)) or (c["qualifying_outcomes"] / c["spend_usd"])
                cand_tuple = (score, tie_eff, c, block_usd, proj_outcomes, proj_net_val)
                if best_choice is None or (cand_tuple[0], cand_tuple[1]) > (best_choice[0], best_choice[1]):
                    best_choice = cand_tuple

        allocations: List[Dict[str, Any]] = []
        steps: List[str] = []
        if best_choice is not None:
            _, _, win_c, win_amt, win_proj, win_net = best_choice
            allocations.append(
                {
                    "ad_variant_id": win_c["ad_id"],
                    "scope": {"scope_id": win_c["scope_id"]},
                    "allocation_usd": clean_num(win_amt, 2),
                }
            )
            steps.append(
                f"Single-block winner ({win_c['ad_id']}, {win_c['scope_id']}) at ${clean_num(win_amt, 2)} "
                f"[projected_whole_outcomes={win_proj}, projected_net_value={clean_num(win_net, 2)}]"
            )
        else:
            steps.append("No single complete block offered positive net return / valid outcomes within caps.")

        tot_alloc = round(sum(float(a["allocation_usd"]) for a in allocations), 2)
        unalloc = round(budget - tot_alloc, 2)
        return {
            "booking_mode": "single_block",
            "allocations": allocations,
            "total_allocated_usd": clean_num(tot_alloc, 2),
            "unallocated_budget_usd": clean_num(unalloc, 2),
            "block_evaluations": block_evals,
            "updated_decision_metrics": updated_dms,
            "allocation_steps": steps,
            "lp_optimality_verified": True,
        }

    # Standard fractional mode (Dual-Cap Greedy Water-Filling)
    fundable = [
        c
        for c in candidates
        if c["hard_fundable"]
        and c["ad_id"] not in ex_ads
        and c["scope_id"] not in ex_scopes
        and (cand_eff.get((c["ad_id"], c["scope_id"])) or 0.0) > 0
    ]

    fundable.sort(
        key=lambda c: (
            prio_rank.get(c["scope_id"], len(prio_scopes)),
            -(cand_eff.get((c["ad_id"], c["scope_id"])) or 0.0),
            c["scope_id"],
            c["ad_id"],
        )
    )

    rem_scope: Dict[str, float] = {}
    for sid, sc in case_evidence["scope_map"].items():
        rem_scope[sid] = float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else float("inf")

    rem_pool = spend_ceiling
    allocations = []
    steps = []

    for c in fundable:
        if rem_pool <= 1e-9:
            break
        sid = c["scope_id"]
        aid = c["ad_id"]
        eff_val = cand_eff[(aid, sid)] or 0.0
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
            steps.append(f"Allocated ${clean_num(amt, 2)} to ({aid}, {sid}) [eff={eff_val:.4f}/USD]")

    total_allocated = round(sum(float(a["allocation_usd"]) for a in allocations), 2)
    unallocated = round(budget - total_allocated, 2)

    lp_verified = None
    if linprog is not None and np is not None and not prio_scopes and len(fundable) > 1:
        n = len(fundable)
        c_vec = np.array([-(cand_eff[(c["ad_id"], c["scope_id"])] or 0.0) for c in fundable], dtype=float)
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
                float(a["allocation_usd"]) * (cand_eff[(a["ad_variant_id"], a["scope"]["scope_id"])] or 0.0)
                for a in allocations
            )
            lp_obj = float(-res.fun)
            lp_verified = abs(greedy_obj - lp_obj) <= 1e-4

    return {
        "booking_mode": "fractional",
        "allocations": allocations,
        "total_allocated_usd": clean_num(total_allocated, 2),
        "unallocated_budget_usd": clean_num(unallocated, 2),
        "updated_decision_metrics": updated_dms,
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
    has_csv_val = bool(str(request.get("outcome_value_usd") or "").strip())
    val_usd: Optional[float] = float(request["outcome_value_usd"]) if has_csv_val else None
    inc_usd = float(request["incentive_cost_usd"]) if str(request.get("incentive_cost_usd") or "").strip() else 0.0

    deliv_bundle_map = {b["delivery"]["delivery_id"]: b for b in case_evidence["deliveries"]}
    scope_map = case_evidence.get("scope_map", {})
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

            per_delivery: List[Dict[str, Any]] = []
            if len(bundles) > 1:
                for b in bundles:
                    d_row = b["delivery"]
                    sc_row = scope_map.get(d_row["scope_id"], {})
                    d_sp = round(float(d_row["spend_usd"] or 0.0), 2)
                    d_out, d_ost, _, _ = _evaluate_delivery_outcomes([b], success_event, as_of)
                    d_prim, _ = _compute_primary_metric_obj(objective, d_sp, d_out, d_ost, val_usd, inc_usd)
                    d_sec_pct, _, _, d_sst, _, _ = _evaluate_delivery_secondary([b], sec_metric, as_of)
                    per_delivery.append(
                        {
                            "delivery_id": d_row["delivery_id"],
                            "scope_id": d_row["scope_id"],
                            "scope_eligible": sc_row.get("eligible") == 1,
                            "audience": sc_row.get("audience"),
                            "assignment_method": next(
                                (r.get("assignment_method") for r in rows if r["delivery_id"] == d_row["delivery_id"]),
                                None,
                            ),
                            "spend_usd": clean_num(d_sp, 2),
                            "qualifying_outcomes": d_out,
                            "primary": d_prim,
                            "secondary_value": clean_num(d_sec_pct, 2),
                            "secondary_status": d_sst,
                        }
                    )

            arm_details.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": sorted({b["delivery"]["ad_id"] for b in bundles}),
                    "scope_ids": sorted({b["delivery"]["scope_id"] for b in bundles}),
                    "delivery_ids": [r["delivery_id"] for r in rows],
                    "per_delivery_breakdown": per_delivery,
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
    required_people_per_arm: Optional[int] = None,
    available_people_per_arm: Optional[int] = None,
    daily_assignable_per_arm: Optional[int] = None,
    start_date: Optional[str] = None,
    delivery_days: Optional[int] = None,
    reporting_days: Optional[int] = None,
    result_deadline: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute proposed A/B test cost, sample-pool/daily schedule, surplus/shortfall, and deadline feasibility."""
    arms_n = max(1, int(num_arms))
    fee = float(one_time_fee_usd)
    est_cost = round(float(arm_cost_usd) * arms_n + fee, 2)
    avail = round(float(available_for_test_usd), 2)
    fits_b = est_cost <= avail + 1e-9
    delta = round(avail - est_cost, 2)
    max_per_arm = round(max(0.0, (avail - fee) / arms_n), 2)

    pool_ok = True
    if required_people_per_arm is not None and available_people_per_arm is not None:
        pool_ok = int(available_people_per_arm) >= int(required_people_per_arm)

    eff_delivery_days = delivery_days
    if eff_delivery_days is None and required_people_per_arm is not None and daily_assignable_per_arm:
        eff_delivery_days = int(math.ceil(int(required_people_per_arm) / float(daily_assignable_per_arm)))

    out: Dict[str, Any] = {
        "estimated_cost_usd": clean_num(est_cost, 2),
        "available_for_test_usd": clean_num(avail, 2),
        "fits_budget": fits_b,
        "rationale_helper": {
            "surplus_above_minimum_usd": clean_num(max(0.0, delta), 2),
            "shortfall_against_minimum_usd": clean_num(max(0.0, -delta), 2),
            "max_affordable_media_per_arm_usd": clean_num(max_per_arm, 2),
            "sample_pool_sufficient": pool_ok,
            "computed_delivery_days": eff_delivery_days,
        },
    }
    if result_deadline:
        out["requested_result_deadline"] = result_deadline
        if start_date and (eff_delivery_days is not None or reporting_days is not None):
            total_days = int(eff_delivery_days or 0) + int(reporting_days or 0)
            finish_dt = date.fromisoformat(start_date) + timedelta(days=total_days)
            deadline_dt = date.fromisoformat(result_deadline)
            out["fits_deadline"] = (finish_dt <= deadline_dt) and pool_ok
            out["rationale_helper"]["total_duration_days"] = total_days
            out["rationale_helper"]["projected_settle_date"] = finish_dt.isoformat()
        elif not pool_ok:
            out["fits_deadline"] = False
    return out


def build_default_evidence_refs(
    request: Dict[str, Any],
    case_evidence: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    ab_summaries: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Construct verified audit citations (`source_id`, `detail`) covering scopes, deliveries, reports, limits, and tests."""
    refs: List[Dict[str, str]] = [
        {
            "source_id": request["case_id"],
            "detail": (
                f"${clean_num(float(request['budget_usd']), 2)} budget, objective {request['objective']}, "
                f"and {request['secondary_metric']} {request['secondary_operator']} {clean_num(float(request['secondary_limit_pct']), 2)}% as of {request['as_of']}."
            ),
        }
    ]
    for sc in case_evidence.get("scopes", []):
        elig_txt = "Eligible" if sc.get("eligible") == 1 else "Ineligible"
        cap_txt = f", cap ${clean_num(sc['max_spend_usd'], 2)}" if sc.get("max_spend_usd") is not None else ""
        refs.append(
            {
                "source_id": sc["scope_id"],
                "detail": f"{elig_txt} scope in {sc.get('region')} ({sc.get('channel')}, {sc.get('audience')}{cap_txt}).",
            }
        )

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
        for snap in c.get("all_outcome_snapshots", []):
            refs.append(
                {
                    "source_id": snap["report_id"],
                    "detail": (
                        f"{c['ad_id']} in {c['scope_id']} {snap['stage']} event {snap['event']}="
                        f"{snap['count']} (reported {snap['reported_on']})."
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
                    "detail": f"Active limit ${clean_num(lim['max_spend_usd'], 2)} for {c['ad_id']} in {c['scope_id']}: {lim.get('reason', '')}".strip(),
                }
            )
        if c["upcoming_limit"]:
            ulim = c["upcoming_limit"]
            refs.append(
                {
                    "source_id": ulim["limit_id"],
                    "detail": (
                        f"Upcoming limit for {c['ad_id']} in {c['scope_id']} effective {ulim['effective_on']} "
                        f"(after decision deadline {request['decision_deadline']})."
                    ),
                }
            )

    deduped: List[Dict[str, str]] = []
    seen = set()
    for r in refs:
        sid = r.get("source_id")
        if sid and sid not in seen:
            seen.add(sid)
            deduped.append({"source_id": str(sid), "detail": str(r.get("detail", "")).strip()})
    return deduped


def _question_has_explicit_test_deadline(request: Dict[str, Any], last_feasibility: Optional[Dict[str, Any]]) -> bool:
    """Return True only when the client specifies a settlement/review deadline for the proposed test result."""
    ql = (request.get("question") or "").lower()
    explicit_phrases = (
        "settle by",
        "settled result by",
        "result by",
        "results by",
        "review is on",
        "settle in time",
        "settle before",
    )
    if any(p in ql for p in explicit_phrases):
        return True
    if last_feasibility and last_feasibility.get("requested_result_deadline"):
        req_ddl = str(last_feasibility["requested_result_deadline"])
        # Ignore when the model merely echoed the CSV rollout decision_deadline without a prompt test-deadline phrase
        if req_ddl != str(request.get("decision_deadline") or ""):
            return True
    return False


def verify_and_format_plan(
    request: Dict[str, Any],
    plan: Dict[str, Any],
    case_evidence: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    fallback_solve: Optional[Dict[str, Any]] = None,
    last_feasibility: Optional[Dict[str, Any]] = None,
    valid_source_ids: Optional[set[str]] = None,
    auto_repair: bool = True,
) -> Tuple[Dict[str, str], List[str]]:
    """
    Deterministic guardrail verifier. Checks hard safety rules (budget conservation, scope eligibility,
    spend caps, settled primary/secondary & meets_limit == True), merges full audit citations, and enforces output_json.md schemas.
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
            # Check hard_fundable (never block valid single-block or prompt-supplied per-ad unit value winners!)
            if not cand["hard_fundable"]:
                issues.append(f"non_fundable_candidate:({aid},{sid}):{cand['hard_blocked_reasons']}")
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
        # Reconcile unallocated directly from valid rollout allocations if tot_alloc <= budget
        if tot_alloc <= budget + 1e-6 and not any(
            iss.startswith(("ineligible_", "unobserved_", "non_fundable_", "exceeds_")) for iss in issues
        ):
            unalloc = round(budget - tot_alloc, 2)
            issues.append("reconciled_unallocated_to_rollout_balance")
        else:
            issues.append(f"budget_reconciliation_mismatch:{tot_alloc}+{unalloc}!={budget}")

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

    # Always use certified solver-computed decision_metrics so multi-scope LLM copy-paste typos cannot corrupt settled/projected figures
    dms = (
        fallback_solve["updated_decision_metrics"]
        if (fallback_solve and fallback_solve.get("updated_decision_metrics"))
        else [c["decision_metric"] for c in candidates]
    )

    raw_creatives = (
        plan.get("creative_recommendations_json")
        if "creative_recommendations_json" in plan
        else plan.get("creative_recommendations", [])
    )
    creatives: List[Dict[str, Any]] = []
    if isinstance(raw_creatives, list):
        for cr in raw_creatives:
            if not isinstance(cr, dict):
                continue
            cr_copy = dict(cr)
            if cr_copy.get("ad_variant_id") in ("", "null", "None"):
                cr_copy["ad_variant_id"] = None
            creatives.append(cr_copy)

    raw_comparisons = plan.get("comparisons_json") if "comparisons_json" in plan else plan.get("comparisons", [])
    comparisons: List[Dict[str, Any]] = []
    if isinstance(raw_comparisons, list):
        for comp in raw_comparisons:
            if not isinstance(comp, dict):
                continue
            # Keep only schema-compliant keys per dataset/output_json.md
            c_copy = {k: v for k, v in comp.items() if k in ALLOWED_COMPARISON_KEYS}
            for list_key in ("arms", "varied", "held_fixed"):
                val = c_copy.get(list_key, [])
                if isinstance(val, str):
                    c_copy[list_key] = [val] if val.strip() else []
                elif isinstance(val, list):
                    norm_list: List[str] = []
                    for elem in val:
                        if isinstance(elem, str):
                            norm_list.append(elem)
                        elif isinstance(elem, dict):
                            label = elem.get("arm_id") or elem.get("name") or elem.get("id") or json.dumps(elem)
                            norm_list.append(str(label))
                        elif elem is not None:
                            norm_list.append(str(elem))
                    c_copy[list_key] = norm_list
                else:
                    c_copy[list_key] = []
            if c_copy.get("status") == "analyzed" and not c_copy.get("finding"):
                c_copy["finding"] = str(comp.get("summary") or comp.get("result") or "Analyzed completed A/B test arms.")
            if c_copy.get("status") == "proposed":
                c_copy["comparison_id"] = None
                if not c_copy.get("decision_rule"):
                    c_copy["decision_rule"] = (
                        f"Adopt if {request['objective']} improves and {request['secondary_metric']} "
                        f"stays {request['secondary_operator']} {clean_num(float(request['secondary_limit_pct']), 2)}%."
                    )
                # Auto-attach & synchronize budget feasibility fields when check_test_feasibility was invoked or priced
                if last_feasibility is not None and "estimated_cost_usd" not in c_copy:
                    c_copy["estimated_cost_usd"] = last_feasibility["estimated_cost_usd"]
                if "estimated_cost_usd" in c_copy and c_copy["estimated_cost_usd"] is not None:
                    est_val = round(float(c_copy["estimated_cost_usd"]), 2)
                    c_copy["estimated_cost_usd"] = clean_num(est_val, 2)
                    c_copy["available_for_test_usd"] = clean_num(unalloc, 2)
                    c_copy["fits_budget"] = est_val <= unalloc + 1e-9

                allow_test_ddl = _question_has_explicit_test_deadline(request, last_feasibility)
                if allow_test_ddl:
                    if "fits_deadline" not in c_copy and last_feasibility and "fits_deadline" in last_feasibility:
                        c_copy["fits_deadline"] = bool(last_feasibility["fits_deadline"])
                else:
                    c_copy.pop("fits_deadline", None)
            comparisons.append(c_copy)

    # Auto-merge LLM-specific citations (first) with complete deterministic audit citations
    ab_summaries = summarize_completed_ab_tests(request, case_evidence)
    baseline_refs = build_default_evidence_refs(request, case_evidence, candidates, ab_summaries)
    raw_refs = plan.get("evidence_refs_json") if "evidence_refs_json" in plan else plan.get("evidence_refs", [])

    merged_refs: List[Dict[str, str]] = []
    seen_ids: set[str] = set()
    if isinstance(raw_refs, list):
        for r in raw_refs:
            if isinstance(r, dict) and r.get("source_id"):
                sid = str(r["source_id"]).strip()
                if valid_source_ids is not None and sid not in valid_source_ids:
                    continue
                if sid and sid not in seen_ids:
                    seen_ids.add(sid)
                    merged_refs.append({"source_id": sid, "detail": str(r.get("detail", "")).strip()})
    for r in baseline_refs:
        sid = r["source_id"]
        if sid not in seen_ids:
            seen_ids.add(sid)
            merged_refs.append(r)

    rationale = str(plan.get("rationale") or "").strip()
    rationale = " ".join(rationale.split())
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
        "evidence_refs_json": _compact(merged_refs),
        "rationale": rationale,
    }
    return row, issues
