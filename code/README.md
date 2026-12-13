# Campaign Budget Allocation Agent & Evaluator

Hybrid tool-calling LLM agent with deterministic SQLite `as_of` filtering, Laminar-Cap Fractional Knapsack / Linear Programming (`scipy.optimize.linprog`) budget optimization, multimodal creative inspection caching, and end-to-end evaluation.

## Setup

1. Install Python 3.11+ dependencies:

```bash
pip install -r code/requirements.txt
```

2. Configure your LLM API key via environment variable (or local `.env` copied from `code/.env.example`, excluded from submission archives):

```bash
export GEMINI_API_KEY="your_api_key_here"
# Optional overrides (default Gemini model is gemini-3.5-flash-lite):
# export LLM_MODEL="gemini-3.5-flash-lite"
# export LLM_RPM="15"
# Or OpenAI-compatible endpoint:
# export OPENAI_API_KEY="your_api_key_here"
# export OPENAI_BASE_URL="https://api.openai.com/v1"
```

## Reproduce `output.csv` and Evaluation Reports

From the repository root, run a single command to generate `output.csv`, save per-case traces to `code/traces/`, and generate both `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`:

```bash
python3 code/main.py
```

Useful options:
- `--resume`: Resume from completed per-case traces in `code/traces/`. Delete `code/traces/` first when the code changed, otherwise old traces are reused as-is.
- `--workers 2 --rpm 15`: Concurrency and requests-per-minute pacing (use small values on free-tier keys).
- `--model <name>` / `LLM_MODEL`: Pick the model. On daily-quota exhaustion the client fails over through `LLM_FALLBACK_MODELS` (default `gemini-3.5-flash-lite,gemini-3.1-flash-lite-preview,gemini-3-flash-preview`); the model that served each call is recorded in the trace and `usage_report.md` lists every model used.
- `--dataset-dir <path>`: Point at the dataset when `code/` is extracted somewhere without a sibling `dataset/` folder.
- `--input dataset/sample_marketing_requests.csv --output sample_pred.csv`: Run against the 37 sample requests.
- `--offline-fallback`: Debug only. Skips the LLM and writes the deterministic baseline; the evaluator marks such rows FAIL because they are not agent runs. Never use it for the submitted `output.csv`.

## Packaging

`python package_code_zip.py` (repo root) builds `code.zip` from `code/` without `.env`, caches, or bytecode, keeps `code/traces/` and `code/evaluation/*.md`, and refuses to run if a key-like string is found.

## Architecture & Methodology

- **Evidence Retrieval (`code/tools.py`)**: Enforces `delivery_date <= as_of` and `reported_on <= as_of` at the query layer, resolves replacement snapshots by taking the latest report per `(delivery_id, event/metric)` visible at `as_of`, distinguishes active `ad_limits` (`effective_on <= decision_deadline`) from upcoming post-deadline capacity releases, and caches multimodal `.jpg`/`.mp4` inspections in `code/.cache/media_cache.json`.
- **Budget Allocation & Comparisons (`code/metrics.py`)**: Pools multi-delivery ratios (`sum(spend)/sum(outcomes)` and `sum(numerator)/sum(denominator)`), ranks confirmed placements meeting secondary limits by marginal return per dollar, allocates budgets under nested ad/scope/total caps via Dual-Cap Water-Filling verified against `scipy.optimize.linprog`, summarizes completed `ab_tests` arms, and computes cost/schedule feasibility (`fits_budget`, `fits_deadline`) for proposed tests.
- **Agent & Guardrail Verification (`code/agent.py`, `code/prompts.py`)**: The LLM agent calls tools to inspect case metrics, creative media timestamps/visuals, peer benchmarks, custom allocation simulations, and A/B test feasibility. Before writing `output.csv`, `verify_and_format_plan` deterministically verifies budget conservation, scope eligibility, spend caps, secondary limit compliance, and single-line JSON formatting.
- **Evaluator (`code/evaluation/main.py`)**: Audits every scored case across **Evidence** (tool trace & `as_of` citation leakage check), **Reasoning** (ground-truth snapshot metric parity, completed `ab_tests` coverage, proposed test feasibility consistency), and **Decision** (eligibility, caps, secondary constraint, exact budget reconciliation), writing `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.

## Reproducibility & Nondeterminism

- Low sampling temperature (`0.1` for agent planning, `0.0` for multimodal media inspection) and deterministic metric/allocation/guardrail verification ensure stable numeric allocations and metrics across runs, while free-text phrasing in `rationale`, `creative_recommendations_json`, and proposed test descriptions may vary slightly across model calls.
