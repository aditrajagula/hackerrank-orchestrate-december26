"""Data retrieval and multimodal inspection tools bounded by the request `as_of` cutoff."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import sqlite3
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


CAMPAIGN_ID_RE = re.compile(r"`(campaign_\d+)`")


def _fmt_ms_range(start_ms: int, end_ms: int) -> str:
    def _to_mmss(ms: int) -> str:
        ms_clamped = max(0, int(ms))
        mins = ms_clamped // 60000
        rem_ms = ms_clamped % 60000
        whole_s = rem_ms // 1000
        sub_ms = rem_ms % 1000
        if sub_ms == 0:
            return f"{mins:02d}:{whole_s:02d}"
        frac = f"{sub_ms / 1000.0:.3f}"[1:].rstrip("0")
        return f"{mins:02d}:{whole_s:02d}{frac}"

    return f"{_to_mmss(start_ms)}–{_to_mmss(end_ms)}"


class DatasetStore:
    """Read-only in-memory index over `dataset/` SQLite tables, briefs, and media."""

    def __init__(self, dataset_dir: str | Path = "dataset", cache_path: str | Path = "code/.cache/media_cache.json") -> None:
        self.dataset_dir = Path(dataset_dir)
        self.cache_path = Path(cache_path)
        self._cache_lock = threading.Lock()
        self._media_inflight_locks: Dict[str, threading.Lock] = {}
        self.media_cache: Dict[str, Dict[str, Any]] = self._load_media_cache()

        self.briefs_by_campaign: Dict[str, Dict[str, str]] = self._load_briefs()
        self.ads_by_id: Dict[str, Dict[str, Any]] = {r["ad_id"]: r for r in self._read_table("ads")}
        self.ads_by_campaign: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for ad in self.ads_by_id.values():
            self.ads_by_campaign[ad["campaign_id"]].append(ad)

        self.scopes_by_id: Dict[str, Dict[str, Any]] = {}
        self.scopes_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for sc in self._read_table("case_scopes"):
            self.scopes_by_id[sc["scope_id"]] = sc
            if sc["case_id"]:
                self.scopes_by_case[sc["case_id"]].append(sc)

        self.deliveries_by_id: Dict[str, Dict[str, Any]] = {}
        self.deliveries_by_scope: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.deliveries_by_ad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for d in self._read_table("delivery_report"):
            self.deliveries_by_id[d["delivery_id"]] = d
            self.deliveries_by_scope[d["scope_id"]].append(d)
            self.deliveries_by_ad[d["ad_id"]].append(d)

        self.outcomes_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for o in self._read_table("outcome_reports"):
            self.outcomes_by_delivery[o["delivery_id"]].append(o)

        self.secondary_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in self._read_table("secondary_reports"):
            self.secondary_by_delivery[s["delivery_id"]].append(s)

        self.limits_by_scope_ad: Dict[tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for lim in self._read_table("ad_limits"):
            self.limits_by_scope_ad[(lim["scope_id"], lim["ad_id"])].append(lim)

        self.ab_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.ab_by_comparison: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for ab in self._read_table("ab_tests"):
            self.ab_by_delivery[ab["delivery_id"]].append(ab)
            self.ab_by_comparison[ab["comparison_id"]].append(ab)

        self.video_segments_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for seg in self._read_table("video_segment_metrics"):
            self.video_segments_by_delivery[seg["delivery_id"]].append(seg)

    def _read_table(self, name: str) -> List[Dict[str, Any]]:
        db_file = self.dataset_dir / f"{name}.sqlite"
        uri = f"file:{db_file.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(f'SELECT * FROM "{name}"').fetchall()]
        finally:
            conn.close()

    def _load_briefs(self) -> Dict[str, Dict[str, str]]:
        briefs: Dict[str, Dict[str, str]] = {}
        brief_dir = self.dataset_dir / "campaign_briefs"
        if not brief_dir.exists():
            return briefs
        for md_file in sorted(brief_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            m = CAMPAIGN_ID_RE.search(text)
            if m:
                cid = m.group(1)
                title_line = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("# ")), md_file.stem)
                briefs[cid] = {
                    "campaign_id": cid,
                    "brief_file": f"campaign_briefs/{md_file.name}",
                    "title": title_line,
                    "content": text.strip(),
                }
        return briefs

    def _load_media_cache(self) -> Dict[str, Dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def save_media_cache(self) -> None:
        with self._cache_lock:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self.media_cache, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    def get_campaign_brief(self, campaign_id: str) -> Dict[str, Any]:
        brief = self.briefs_by_campaign.get(campaign_id)
        if not brief:
            return {"campaign_id": campaign_id, "error": "Brief not found"}
        return brief

    def _collect_delivery_bundle(self, delivery: Dict[str, Any], as_of: str) -> Dict[str, Any]:
        did = delivery["delivery_id"]
        ad = self.ads_by_id.get(delivery["ad_id"], {})
        outcomes = [o for o in self.outcomes_by_delivery.get(did, []) if o["reported_on"] <= as_of]
        outcomes.sort(key=lambda x: (x["reported_on"], x["report_id"]))

        latest_outcomes_by_event: Dict[str, Dict[str, Any]] = {}
        for o in outcomes:
            latest_outcomes_by_event[o["event"]] = o

        secondaries = [s for s in self.secondary_by_delivery.get(did, []) if s["reported_on"] <= as_of]
        secondaries.sort(key=lambda x: (x["reported_on"], x["report_id"]))
        latest_secondary_by_metric: Dict[str, Dict[str, Any]] = {}
        for s in secondaries:
            latest_secondary_by_metric[s["metric"]] = s

        segments = [
            {
                **seg,
                "timestamp_window": _fmt_ms_range(seg["segment_start_ms"], seg["segment_end_ms"]),
                "cta_clicks_per_100_start_playbacks": round((seg["cta_clicks"] / seg["playbacks_at_start"]) * 100.0, 2)
                if seg["playbacks_at_start"]
                else None,
            }
            for seg in self.video_segments_by_delivery.get(did, [])
            if seg["reported_on"] <= as_of
        ]
        segments.sort(key=lambda x: x["segment_start_ms"])

        return {
            "delivery": delivery,
            "ad": ad,
            "latest_outcomes": list(latest_outcomes_by_event.values()),
            "all_outcome_snapshots_up_to_cutoff": outcomes,
            "latest_secondary": list(latest_secondary_by_metric.values()),
            "video_segments": segments,
        }

    def get_case_evidence(self, case_id: str, as_of: str, decision_deadline: Optional[str] = None) -> Dict[str, Any]:
        """Retrieve all `as_of`-bounded client scopes, deliveries, reports, limits, and A/B tests for a case."""
        cutoff_eff = decision_deadline or as_of
        scopes = sorted(self.scopes_by_case.get(case_id, []), key=lambda s: s["scope_id"])
        scope_map = {s["scope_id"]: s for s in scopes}

        deliveries_bundle: List[Dict[str, Any]] = []
        seen_comparisons: set[str] = set()
        seen_ads: Dict[str, Dict[str, Any]] = {}
        active_limits: List[Dict[str, Any]] = []
        upcoming_limits: List[Dict[str, Any]] = []

        for sc in scopes:
            sid = sc["scope_id"]
            sc_dels = [d for d in self.deliveries_by_scope.get(sid, []) if d["delivery_date"] <= as_of]
            sc_dels.sort(key=lambda d: (d["delivery_date"], d["delivery_id"]))
            ad_ids_in_scope = set()
            for d in sc_dels:
                ad = self.ads_by_id.get(d["ad_id"], {})
                seen_ads[d["ad_id"]] = ad
                ad_ids_in_scope.add(d["ad_id"])
                deliveries_bundle.append(self._collect_delivery_bundle(d, as_of))
                for ab in self.ab_by_delivery.get(d["delivery_id"], []):
                    if ab["reported_on"] <= as_of:
                        seen_comparisons.add(ab["comparison_id"])

            # Also check any ad_limits attached to this scope even if no delivery yet
            for (lim_sid, lim_aid), lim_rows in self.limits_by_scope_ad.items():
                if lim_sid != sid:
                    continue
                visible = [l for l in lim_rows if l["reported_on"] <= as_of]
                if not visible:
                    continue
                visible.sort(key=lambda l: (l["reported_on"], l["effective_on"], l["limit_id"]))
                eff_now = [l for l in visible if l["effective_on"] <= cutoff_eff]
                if eff_now:
                    active_limits.append(eff_now[-1])
                future = [l for l in visible if l["effective_on"] > cutoff_eff]
                if future:
                    upcoming_limits.append(future[-1])

        ab_comparisons: List[Dict[str, Any]] = []
        for comp_id in sorted(seen_comparisons):
            arms = [
                ab for ab in self.ab_by_comparison.get(comp_id, [])
                if ab["reported_on"] <= as_of
            ]
            arms.sort(key=lambda a: a["arm_id"])
            ab_comparisons.append({"comparison_id": comp_id, "arms": arms})

        return {
            "case_id": case_id,
            "as_of": as_of,
            "decision_deadline": cutoff_eff,
            "scopes": scopes,
            "scope_map": scope_map,
            "ads": list(seen_ads.values()),
            "deliveries": deliveries_bundle,
            "active_ad_limits": active_limits,
            "upcoming_ad_limits": upcoming_limits,
            "ab_tests": ab_comparisons,
        }

    def get_peer_evidence(self, campaign_id: str, as_of: str) -> Dict[str, Any]:
        """Retrieve competitor (`ad_source == 'peer'`) ads, deliveries, and segment metrics up to `as_of`."""
        peer_ads = [a for a in self.ads_by_campaign.get(campaign_id, []) if a.get("ad_source") == "peer"]
        peer_ads.sort(key=lambda a: a["ad_id"])
        peer_deliveries: List[Dict[str, Any]] = []
        for ad in peer_ads:
            dels = [d for d in self.deliveries_by_ad.get(ad["ad_id"], []) if d["delivery_date"] <= as_of]
            dels.sort(key=lambda d: (d["delivery_date"], d["delivery_id"]))
            for d in dels:
                bundle = self._collect_delivery_bundle(d, as_of)
                bundle["scope"] = self.scopes_by_id.get(d["scope_id"], {"scope_id": d["scope_id"]})
                peer_deliveries.append(bundle)
        return {
            "campaign_id": campaign_id,
            "as_of": as_of,
            "peer_ads": peer_ads,
            "peer_deliveries": peer_deliveries,
        }

    def get_campaign_catalog(self, campaign_id: str) -> List[Dict[str, Any]]:
        """Return all ads (client campaign + peer) registered under `campaign_id`."""
        return sorted(self.ads_by_campaign.get(campaign_id, []), key=lambda a: (a["ad_source"], a["ad_id"]))

    def get_valid_source_index(self, request: Dict[str, Any]) -> tuple[set[str], set[str]]:
        """Return `(valid_as_of_ids, future_leaked_ids)` for verifying `evidence_refs_json` citations."""
        cid = request["case_id"]
        camp_id = request["campaign_id"]
        as_of = request["as_of"]

        valid: set[str] = {cid, camp_id}
        future: set[str] = set()

        brief = self.briefs_by_campaign.get(camp_id)
        if brief:
            valid.add(brief["brief_file"])
            valid.add(Path(brief["brief_file"]).name)

        for ad in self.ads_by_campaign.get(camp_id, []):
            valid.add(ad["ad_id"])
            if ad.get("media_path"):
                valid.add(ad["media_path"])

        for sc in self.scopes_by_case.get(cid, []):
            sid = sc["scope_id"]
            valid.add(sid)
            for d in self.deliveries_by_scope.get(sid, []):
                did = d["delivery_id"]
                (valid if d["delivery_date"] <= as_of else future).add(did)
                for o in self.outcomes_by_delivery.get(did, []):
                    (valid if o["reported_on"] <= as_of else future).add(o["report_id"])
                for s in self.secondary_by_delivery.get(did, []):
                    (valid if s["reported_on"] <= as_of else future).add(s["report_id"])
                for ab in self.ab_by_delivery.get(did, []):
                    (valid if ab["reported_on"] <= as_of else future).add(ab["comparison_id"])
                    (valid if ab["reported_on"] <= as_of else future).add(ab["arm_id"])
                for seg in self.video_segments_by_delivery.get(did, []):
                    (valid if seg["reported_on"] <= as_of else future).add(seg["segment_report_id"])
            for (lim_sid, _), lims in self.limits_by_scope_ad.items():
                if lim_sid == sid:
                    for lim in lims:
                        (valid if lim["reported_on"] <= as_of else future).add(lim["limit_id"])

        for ad in self.ads_by_campaign.get(camp_id, []):
            if ad.get("ad_source") == "peer":
                for d in self.deliveries_by_ad.get(ad["ad_id"], []):
                    did = d["delivery_id"]
                    valid.add(d["scope_id"])
                    (valid if d["delivery_date"] <= as_of else future).add(did)
                    for o in self.outcomes_by_delivery.get(did, []):
                        (valid if o["reported_on"] <= as_of else future).add(o["report_id"])
                    for s in self.secondary_by_delivery.get(did, []):
                        (valid if s["reported_on"] <= as_of else future).add(s["report_id"])
                    for seg in self.video_segments_by_delivery.get(did, []):
                        (valid if seg["reported_on"] <= as_of else future).add(seg["segment_report_id"])

        return valid, (future - valid)

    def inspect_creative_media(
        self,
        ad_id: str,
        as_of: Optional[str] = None,
        allowed_scope_ids: Optional[set[str]] = None,
        multimodal_analyzer: Optional[Callable[[Path, str, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Inspect copy, CTA, video segments (<= as_of), and cached multimodal description of an ad's media asset."""
        ad = self.ads_by_id.get(ad_id)
        if not ad:
            return {"ad_id": ad_id, "error": "Unknown ad_id"}

        media_rel = ad.get("media_path")
        result: Dict[str, Any] = {
            "ad_id": ad_id,
            "campaign_id": ad.get("campaign_id"),
            "brand": ad.get("brand"),
            "ad_source": ad.get("ad_source"),
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
            "media_path": media_rel,
        }

        if as_of:
            seg_summaries = []
            for d in self.deliveries_by_ad.get(ad_id, []):
                if d["delivery_date"] > as_of:
                    continue
                if allowed_scope_ids is not None and ad.get("ad_source") == "campaign" and d["scope_id"] not in allowed_scope_ids:
                    continue
                for seg in self.video_segments_by_delivery.get(d["delivery_id"], []):
                    if seg["reported_on"] <= as_of:
                        seg_summaries.append(
                            {
                                "segment_report_id": seg["segment_report_id"],
                                "delivery_id": d["delivery_id"],
                                "scope_id": d["scope_id"],
                                "timestamp_window": _fmt_ms_range(seg["segment_start_ms"], seg["segment_end_ms"]),
                                "playbacks_at_start": seg["playbacks_at_start"],
                                "playbacks_at_end": seg["playbacks_at_end"],
                                "cta_clicks": seg["cta_clicks"],
                                "cta_clicks_per_100_start_playbacks": round(
                                    (seg["cta_clicks"] / seg["playbacks_at_start"]) * 100.0, 2
                                )
                                if seg["playbacks_at_start"]
                                else None,
                            }
                        )
            if seg_summaries:
                result["video_segment_metrics"] = seg_summaries

        if not media_rel:
            result["media_type"] = "text_only"
            return result

        full_path = self.dataset_dir / media_rel
        if not full_path.exists():
            result["media_type"] = "missing_file"
            return result

        mime, _ = mimetypes.guess_type(full_path.name)
        ext = full_path.suffix.lower()
        file_meta: Dict[str, Any] = {
            "mime_type": mime or ("video/mp4" if ext == ".mp4" else "image/jpeg"),
            "size_bytes": full_path.stat().st_size,
        }
        if ext in (".jpg", ".jpeg", ".png") and Image is not None:
            try:
                with Image.open(full_path) as im:
                    file_meta["width"], file_meta["height"] = im.size
            except Exception:
                pass
        result["file_metadata"] = file_meta

        with self._cache_lock:
            cached = self.media_cache.get(media_rel)
            if cached:
                result["multimodal_analysis"] = cached
                result["cache_hit"] = True
                return result
            key_lock = self._media_inflight_locks.setdefault(media_rel, threading.Lock())

        if multimodal_analyzer is not None:
            with key_lock:
                with self._cache_lock:
                    cached = self.media_cache.get(media_rel)
                if cached:
                    result["multimodal_analysis"] = cached
                    result["cache_hit"] = True
                    return result
                analysis = multimodal_analyzer(full_path, file_meta["mime_type"], ad)
                if analysis and not analysis.get("error"):
                    with self._cache_lock:
                        self.media_cache[media_rel] = analysis
                    self.save_media_cache()
                result["multimodal_analysis"] = analysis
                result["cache_hit"] = False

        return result


def encode_media_base64(path: Path, max_bytes: int = 18 * 1024 * 1024) -> Optional[str]:
    """Base64-encode a local image or short video if within size ceiling."""
    if not path.exists() or path.stat().st_size > max_bytes:
        return None
    return base64.b64encode(path.read_bytes()).decode("ascii")


AGENT_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "get_case_overview",
        "description": (
            "Retrieve the campaign brief, eligible/ineligible scopes, as_of-filtered ad performance metrics, "
            "active and upcoming spend limits, completed A/B comparisons, and baseline laminar-cap optimal allocation."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_peer_benchmarks",
        "description": (
            "Retrieve competitor (peer) ads, copy, media paths, and performance/video-segment metrics up to as_of "
            "for the current campaign."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "inspect_creative_media",
        "description": (
            "Inspect an ad's full text copy, CTA, video segment engagement timestamps, and multimodal visual/video "
            "scene breakdown (images or opening/demo timestamps in videos)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ad_id": {
                    "type": "string",
                    "description": "The ad_id to inspect (e.g. 'ad_13'). Can be a client campaign ad or peer ad.",
                }
            },
            "required": ["ad_id"],
        },
    },
    {
        "name": "simulate_budget_allocation",
        "description": (
            "Run the deterministic budget allocator. Supports standard divisible 'fractional' allocation (Dual-Cap Water-Filling / LP) "
            "as well as 'single_block' reservation mode ('at most one complete block / no partial blocks / full-budget alternative' "
            "with floored projected outcomes) and per-ad signed unit contribution values (`per_ad_unit_value_usd`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "booking_mode": {
                    "type": "string",
                    "enum": ["fractional", "single_block"],
                    "description": (
                        "Use 'fractional' (default) for divisible multi-placement allocation, or 'single_block' when the "
                        "client allows at most one complete block/reservation (no partial blocks)."
                    ),
                },
                "per_ad_unit_value_usd": {
                    "type": "object",
                    "description": (
                        "Optional mapping of ad_id -> signed contribution/value in USD per qualifying outcome "
                        "(e.g. {'ad_09': 22, 'ad_11': 25} or from ad_limits.reason) when unit value differs by ad."
                    ),
                },
                "excluded_ad_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of ad_ids to exclude from funding.",
                },
                "excluded_scope_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of scope_ids to exclude from funding.",
                },
                "priority_scope_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of scope_ids to fill first before other eligible scopes.",
                },
                "max_total_spend_usd": {
                    "type": "number",
                    "description": "Optional cap lower than request budget_usd if the prompt restricts rollout spend.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "check_test_feasibility",
        "description": (
            "Deterministically calculate proposed A/B test total cost (arms + one-time fees), compare against "
            "available unallocated rollout budget (fits_budget), and optionally check sample-pool / daily-assignment "
            "delivery + reporting days against an EXPLICIT test-result review deadline (fits_deadline)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "arm_cost_usd": {"type": "number", "description": "Media cost per arm in USD."},
                "num_arms": {"type": "integer", "description": "Number of test arms (default 2)."},
                "one_time_fee_usd": {"type": "number", "description": "Any fixed setup or creative fee in USD (default 0)."},
                "available_for_test_usd": {
                    "type": "number",
                    "description": "Unallocated budget left after rollout allocations in USD.",
                },
                "required_people_per_arm": {
                    "type": "integer",
                    "description": "Optional required unique participants/sample size per arm if specified in notes.",
                },
                "available_people_per_arm": {
                    "type": "integer",
                    "description": "Optional available eligible pool per arm if specified in notes.",
                },
                "daily_assignable_per_arm": {
                    "type": "integer",
                    "description": "Optional max participants assignable per arm per day (used to compute delivery_days = ceil(required/daily)).",
                },
                "start_date": {"type": "string", "description": "ISO date YYYY-MM-DD when the test can start (day zero, optional)."},
                "delivery_days": {"type": "integer", "description": "Full days required to deliver the test (optional if daily_assignable_per_arm given)."},
                "reporting_days": {"type": "integer", "description": "Full review/reporting days after delivery to settle (optional)."},
                "result_deadline": {
                    "type": "string",
                    "description": (
                        "ISO date YYYY-MM-DD ONLY when the question explicitly names a review/settlement date for the "
                        "future test result. NEVER pass the CSV rollout decision_deadline here unless the prompt explicitly asks "
                        "whether the test result can settle by that date."
                    ),
                },
            },
            "required": ["arm_cost_usd", "available_for_test_usd"],
        },
    },
]
