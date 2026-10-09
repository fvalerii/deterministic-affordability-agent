"""Write output.csv for every unlabeled row in dataset/requests.csv.

Uses the same tool-calling agent as the 25-case evaluation. Ledger amounts,
dates, and plan checks stay in deterministic code. The run overwrites
code/evaluation/usage_report.md with this process's token totals.

    PYTHONPATH=code .venv/bin/python code/evaluation/run_requests.py
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from main import load_environment  # noqa: E402

load_environment(ROOT)

from domain import OUTPUT_COLUMNS  # noqa: E402
from tools.agent_graph import run_agent  # noqa: E402
from tools.data import load_dataset  # noqa: E402
from tools.orchestrator import write_output_csv  # noqa: E402
from tools.parse_log import reset_parsing_fallbacks  # noqa: E402
from tools.usage import METER, ModelBucket  # noqa: E402
from tools.validation import validate_output_row  # noqa: E402
from tools.vision import ImageAmountExtractor  # noqa: E402

USAGE_PATH = ROOT / "code" / "evaluation" / "usage_report.md"
OUTPUT_PATH = ROOT / "output.csv"


def _row_from_state(state: dict, request) -> dict[str, str] | None:
    validated = state.get("validated_plan") if isinstance(state, dict) else None
    row = validated.get("output_row") if isinstance(validated, dict) else None
    if not isinstance(row, dict):
        return None
    rendered = {column: "" if row.get(column) is None else str(row.get(column)) for column in OUTPUT_COLUMNS}
    if rendered["request_id"] != request.request_id:
        rendered["request_id"] = request.request_id
    problems = validate_output_row(rendered, request=request)
    if problems:
        return None
    return rendered


def _is_static_fallback(state: dict) -> bool:
    """True when ``run_agent`` returned the uncaught-exception row, not a live decision."""

    return (
        state.get("home_currency") == ""
        and state.get("financial_priorities") == []
        and str(state.get("current_available_balance")) == "0.00"
        and str(state.get("decision_explanation")) == "The payment is not recommended."
    )


def _is_static_csv_row(row: dict[str, str]) -> bool:
    return (
        row.get("amount_safe_to_pay") in {"0", "0.00"}
        and row.get("affordability_status") == "not_affordable"
        and row.get("recommended_payment_method") == "not_recommended"
        and row.get("payment_plan") == "none"
        and row.get("decision_explanation") == "The payment is not recommended."
    )


def _completed_rows(ordered_ids: tuple[str, ...]) -> list[dict[str, str]]:
    """Live rows already stored, stopping at the first gap or static placeholder."""

    if not OUTPUT_PATH.is_file():
        return []
    with OUTPUT_PATH.open(encoding="utf-8", newline="") as handle:
        stored = list(csv.DictReader(handle))
    kept: list[dict[str, str]] = []
    for row, expected in zip(stored, ordered_ids):
        if row.get("request_id") != expected or _is_static_csv_row(row):
            break
        kept.append({column: row.get(column, "") for column in OUTPUT_COLUMNS})
    return kept


def _seed_prior_usage(path: Path) -> None:
    """Add the previous partial report into the meter so the file stays cumulative."""

    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8")

    def grab(label: str) -> int:
        match = re.search(rf"^- {re.escape(label)}: ([0-9]+)", text, re.MULTILINE)
        return int(match.group(1)) if match else 0

    started = re.search(r"^- UTC start: (\S+)", text, re.MULTILINE)
    if started and started.group(1) != "(not":
        METER.started_at = started.group(1)
    METER.requests_processed = grab("Evaluation requests processed")
    METER.local_cache_hits = grab("Local SHA-256 cache hits (no API call)")
    for line in text.splitlines():
        if not line.startswith("| Anthropic |"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 7:
            continue
        model = cells[1].strip("`")
        purposes: dict[str, int] = {}
        for part in cells[6].split(","):
            if "=" not in part:
                continue
            name, count = part.split("=", 1)
            purposes[name.strip()] = int(count.strip())
        bucket = METER.buckets.setdefault(model, ModelBucket(provider="Anthropic", model=model))
        bucket.calls += int(cells[2])
        bucket.input_tokens += int(cells[3])
        bucket.output_tokens += int(cells[4])
        bucket.purpose_calls = purposes
    bucket_name = next(iter(METER.buckets), None)
    if bucket_name is not None:
        bucket = METER.buckets[bucket_name]
        bucket.cache_creation_tokens += grab("Cache creation tokens")
        bucket.cache_read_tokens += grab("Cache read tokens")


def _fallback_row(request) -> dict[str, str]:
    return {
        "request_id": request.request_id,
        "amount_safe_to_pay": "0",
        "affordability_status": "not_affordable",
        "recommended_payment_method": "not_recommended",
        "payment_plan": "none",
        "earliest_date_for_full_payment": "",
        "spending_changes_needed": "none",
        "decision_explanation": "The payment is not recommended.",
    }


def main() -> int:
    dataset = load_dataset()
    requests = tuple(dataset.iter_requests())
    ordered_ids = tuple(request.request_id for request in requests)
    rows = _completed_rows(ordered_ids)
    METER.begin_run(split="eval", output_artifact="output.csv", request_count=len(requests))
    if rows:
        _seed_prior_usage(USAGE_PATH)
        METER.requests_processed = len(rows)
        print(
            f"skipping {len(rows)} completed rows through {rows[-1]['request_id']}",
            flush=True,
        )
    else:
        reset_parsing_fallbacks()
    extractor = ImageAmountExtractor(
        cache_path=ROOT / "code" / "evaluation" / "vision_receipt_cache.json"
    )
    for index, request in enumerate(requests, start=1):
        if index <= len(rows):
            continue
        print(f"[{index}/{len(requests)}] {request.request_id}", flush=True)
        try:
            state = run_agent(dataset, request, extractor=extractor)
        except Exception as exc:  # noqa: BLE001 - billing failures must not fill the file
            print(f"  failed {type(exc).__name__}: {exc}", flush=True)
            write_output_csv(OUTPUT_PATH, rows)
            METER.write(USAGE_PATH)
            return 1
        if _is_static_fallback(state):
            print(
                f"  {request.request_id} returned the static exception row; "
                "stopping so output.csv stays on live decisions",
                flush=True,
            )
            write_output_csv(OUTPUT_PATH, rows)
            METER.write(USAGE_PATH)
            return 1
        row = _row_from_state(state, request)
        if row is None:
            print(
                f"  {request.request_id} live decision failed output validation; stopping",
                flush=True,
            )
            write_output_csv(OUTPUT_PATH, rows)
            METER.write(USAGE_PATH)
            return 1
        rows.append(row)
        METER.requests_processed += 1
        write_output_csv(OUTPUT_PATH, rows)
        METER.write(USAGE_PATH)
    print(f"wrote {OUTPUT_PATH} ({len(rows)} rows)")
    print(f"wrote {USAGE_PATH}")
    print(f"anthropic calls={METER.calls} tokens={METER.total_tokens}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
