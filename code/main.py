"""Main entry point to run the Campaign Agent across marketing requests and generate `output.csv`."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

# Ensure sibling modules in `code/` resolve cleanly regardless of cwd
CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR if (CODE_DIR / "dataset").exists() else CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent, LLMClient, UsageTracker
from metrics import CSV_COLUMNS
from tools import DatasetStore


def load_dotenv_if_present(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def write_output_csv(output_path: Path, ordered_case_ids: List[str], rows_by_id: Dict[str, Dict[str, str]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for cid in ordered_case_ids:
            if cid in rows_by_id:
                writer.writerow(rows_by_id[cid])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the December 2026 Campaign Budget Allocation Agent.")
    parser.add_argument(
        "--input",
        default=str(REPO_ROOT / "dataset" / "marketing_requests.csv"),
        help="Input marketing requests CSV path (default: dataset/marketing_requests.csv).",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "output.csv"),
        help="Output CSV path (default: output.csv at repository root).",
    )
    parser.add_argument(
        "--dataset-dir",
        default=str(REPO_ROOT / "dataset"),
        help="Dataset directory path (default: dataset/).",
    )
    parser.add_argument(
        "--traces-dir",
        default=str(CODE_DIR / "traces"),
        help="Directory to write per-case agent traces (default: code/traces/).",
    )
    parser.add_argument(
        "--provider",
        default=None,
        choices=["gemini", "openai", "groq", "openrouter", "deepseek", "cerebras"],
        help="Optional primary LLM provider override (auto-rotates through all configured keys in .env on quota limits).",
    )
    parser.add_argument("--model", default=None, help="Optional LLM model identifier override.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker threads (default: 2).")
    parser.add_argument("--rpm", type=int, default=None, help="Optional requests-per-minute pacing limit (or set LLM_RPM).")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of rows to run.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing completed traces in --traces-dir.")
    parser.add_argument(
        "--offline-fallback",
        action="store_true",
        help="Allow deterministic fallback testing when no LLM API key is set (for local verification only).",
    )
    parser.add_argument("--skip-eval", action="store_true", help="Skip running evaluation & usage report generation.")
    return parser.parse_args()


def main() -> int:
    load_dotenv_if_present(REPO_ROOT / ".env")
    load_dotenv_if_present(CODE_DIR / ".env")
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    traces_dir = Path(args.traces_dir)

    with input_path.open("r", encoding="utf-8") as f:
        requests_list: List[Dict[str, Any]] = list(csv.DictReader(f))

    if args.limit is not None:
        requests_list = requests_list[: args.limit]

    store = DatasetStore(dataset_dir=args.dataset_dir, cache_path=CODE_DIR / ".cache" / "media_cache.json")
    llm = LLMClient(provider=args.provider, model=args.model, rpm_limit=args.rpm)
    usage = UsageTracker()

    if not llm.is_configured and not args.offline_fallback:
        print(
            "ERROR: No LLM API key detected. Set GEMINI_API_KEY (or GOOGLE_API_KEY) or OPENAI_API_KEY "
            "(or pass --offline-fallback to run local deterministic verification).",
            file=sys.stderr,
        )
        return 1

    agent = CampaignAgent(
        store=store,
        llm=llm,
        usage=usage,
        traces_dir=traces_dir,
        offline_fallback=args.offline_fallback,
    )

    ordered_ids = [r["case_id"] for r in requests_list]
    rows_by_id: Dict[str, Dict[str, str]] = {}
    traces_by_id: Dict[str, Dict[str, Any]] = {}
    pending_requests: List[Dict[str, Any]] = []

    for req in requests_list:
        cid = req["case_id"]
        trace_file = traces_dir / f"{cid}.json"
        if args.resume and trace_file.exists():
            try:
                tr = json.loads(trace_file.read_text(encoding="utf-8"))
                if (
                    "final_row" in tr
                    and tr["final_row"].get("case_id") == cid
                    and tr.get("mode") == "llm_agent"
                    and not tr.get("parse_error")
                ):
                    rows_by_id[cid] = tr["final_row"]
                    traces_by_id[cid] = tr
                    continue
            except Exception:
                pass
        pending_requests.append(req)

    print(
        f"Running CampaignAgent on {len(pending_requests)}/{len(requests_list)} requests "
        f"(active={llm.provider}/{llm.model}, failover_slots={len(getattr(llm, 'slots', []))}, workers={args.workers})..."
    )

    completed = len(rows_by_id)
    total = len(requests_list)
    errors: List[str] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {pool.submit(agent.solve_case, req): req["case_id"] for req in pending_requests}
        for fut in as_completed(future_map):
            cid = future_map[fut]
            try:
                row, tr = fut.result()
                rows_by_id[cid] = row
                traces_by_id[cid] = tr
                completed += 1
                if completed % 10 == 0 or completed == total:
                    write_output_csv(output_path, ordered_ids, rows_by_id)
                    print(f"  Progress: {completed}/{total} cases saved to {output_path.name}")
            except Exception as exc:
                errors.append(f"{cid}: {exc}")
                write_output_csv(output_path, ordered_ids, rows_by_id)
                print(f"  ERROR on {cid}: {exc}", file=sys.stderr)

    write_output_csv(output_path, ordered_ids, rows_by_id)
    print(f"Wrote {len(rows_by_id)}/{total} rows to {output_path}")
    if errors:
        print(f"Encountered {len(errors)} failed case(s). Re-run with --resume to complete remaining cases.", file=sys.stderr)
        return 1

    if not args.skip_eval:
        from evaluation.main import run_evaluation

        run_evaluation(
            requests_csv=input_path,
            output_csv=output_path,
            dataset_dir=Path(args.dataset_dir),
            traces_dir=traces_dir,
            eval_md_path=CODE_DIR / "evaluation" / "evaluation.md",
            usage_md_path=CODE_DIR / "evaluation" / "usage_report.md",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
