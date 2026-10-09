"""Score the LangGraph agent on all 25 labeled sample requests.

    .venv/bin/python code/evaluation/evaluate.py

The six structured output fields must match the label exactly. The explanation
passes when keywords from the labeled explanation appear in the agent's text.
A row counts as completed when ``run_agent`` returns a real decision instead of
the static exception fallback.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from main import load_environment  # noqa: E402

load_environment(ROOT)

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

from tools.agent_graph import run_agent  # noqa: E402
from tools.data import load_dataset  # noqa: E402
from tools.parse_log import AUDIT_LOG, reset_parsing_fallbacks  # noqa: E402
from tools.vision import ImageAmountExtractor  # noqa: E402

STRUCTURED_FIELDS: tuple[str, ...] = (
    "amount_safe_to_pay",
    "affordability_status",
    "recommended_payment_method",
    "payment_plan",
    "earliest_date_for_full_payment",
    "spending_changes_needed",
)
EXPLANATION_FIELD = "decision_explanation"
LABEL_FIELDS: tuple[str, ...] = (*STRUCTURED_FIELDS, EXPLANATION_FIELD)
STATIC_EXPLANATION = "The payment is not recommended."
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_EVENT = re.compile(r"event_\d+", re.IGNORECASE)
_STOP = frozenset(
    {
        "the",
        "this",
        "that",
        "with",
        "from",
        "your",
        "and",
        "for",
        "over",
        "into",
        "then",
        "than",
        "have",
        "been",
        "would",
        "should",
        "could",
        "about",
        "after",
        "before",
        "without",
        "still",
        "need",
        "you",
        "are",
        "was",
        "were",
        "not",
        "but",
        "its",
        "our",
        "their",
        "least",
        "available",
        "leaves",
        "leave",
    }
)


def load_labels(path: Path) -> list[dict[str, str]]:
    """Read the labeled sample rows in file order."""

    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 25:
        raise ValueError(f"{path} has {len(rows)} rows; expected 25")
    return rows


def _cell(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def label_keywords(text: str) -> list[str]:
    """Content words and event ids from a labeled explanation, in order."""

    seen: set[str] = set()
    keywords: list[str] = []
    for match in _EVENT.finditer(text):
        token = match.group(0).lower()
        if token not in seen:
            seen.add(token)
            keywords.append(token)
    for match in _WORD.finditer(text):
        token = match.group(0).lower()
        if len(token) < 3 or token in _STOP or token in seen:
            continue
        seen.add(token)
        keywords.append(token)
    return keywords


def explanation_matches(actual: str, expected: str) -> dict[str, Any]:
    """Pass when the agent's wording contains the label's keywords."""

    keywords = label_keywords(expected)
    haystack = actual.lower()
    matched = [token for token in keywords if token in haystack]
    events = [token for token in keywords if token.startswith("event_")]
    events_ok = all(token in haystack for token in events)
    if not keywords:
        passed = bool(actual.strip())
    else:
        passed = events_ok and bool(matched)
    return {
        "pass": passed,
        "keywords": keywords,
        "matched": matched,
    }


def agent_output(state: dict[str, Any]) -> dict[str, str]:
    validated = state.get("validated_plan") if isinstance(state, dict) else None
    row = validated.get("output_row") if isinstance(validated, dict) else None
    if not isinstance(row, dict):
        row = {}
    return {name: _cell(row.get(name, state.get(name) if isinstance(state, dict) else "")) for name in LABEL_FIELDS}


def is_static_fallback(state: dict[str, Any]) -> bool:
    """The row ``run_agent`` returns after an uncaught exception."""

    return (
        state.get("home_currency") == ""
        and state.get("financial_priorities") == []
        and state.get("current_available_balance") == "0.00"
        and _cell(state.get("amount_safe_to_pay")) == "0"
        and _cell(state.get("decision_explanation")) == STATIC_EXPLANATION
    )


def tool_trace(state: dict[str, Any]) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    for message in state.get("messages") or []:
        if isinstance(message, AIMessage):
            calls = getattr(message, "tool_calls", None) or []
            trace.append(
                {
                    "role": "assistant",
                    "tool_calls": [call.get("name") for call in calls],
                }
            )
        elif isinstance(message, ToolMessage):
            status = None
            content = message.content if isinstance(message.content, str) else str(message.content)
            try:
                body = json.loads(content)
            except json.JSONDecodeError:
                body = {}
            if isinstance(body, dict):
                status = body.get("status")
            trace.append({"role": "tool", "name": message.name, "status": status})
    return trace


def score_row(label: dict[str, str], state: dict[str, Any] | None, error: str | None) -> dict[str, Any]:
    actual = agent_output(state or {})
    fields: dict[str, Any] = {}
    for name in STRUCTURED_FIELDS:
        expected = _cell(label.get(name))
        got = actual.get(name, "")
        fields[name] = {"expected": expected, "actual": got, "pass": got == expected}
    explanation = explanation_matches(actual.get(EXPLANATION_FIELD, ""), _cell(label.get(EXPLANATION_FIELD)))
    fields[EXPLANATION_FIELD] = {
        "expected": _cell(label.get(EXPLANATION_FIELD)),
        "actual": actual.get(EXPLANATION_FIELD, ""),
        "pass": explanation["pass"],
        "keywords": explanation["keywords"],
        "matched": explanation["matched"],
    }
    rejection_count = int((state or {}).get("rejection_count") or 0)
    completed = error is None and not is_static_fallback(state or {})
    recovered = completed and rejection_count > 0 and bool((state or {}).get("is_complete"))
    return {
        "request_id": label["request_id"],
        "completed": completed,
        "exception": error,
        "is_complete": bool((state or {}).get("is_complete")),
        "rejection_count": rejection_count,
        "validation_recovery": recovered,
        "fields": fields,
        "output": actual,
        "trace": tool_trace(state or {}),
    }


def _flag(passed: bool) -> str:
    return "Pass" if passed else "Fail"


def render_table(results: list[dict[str, Any]]) -> str:
    header = (
        "| request_id | amount_safe_to_pay | affordability_status | "
        "recommended_payment_method | payment_plan | earliest_date_for_full_payment | "
        "spending_changes_needed | decision_explanation | completed | rejection_count |"
    )
    rule = "|---|---|---|---|---|---|---|---|---|---|"
    lines = [header, rule]
    for result in results:
        fields = result["fields"]
        cells = [_flag(fields[name]["pass"]) for name in LABEL_FIELDS]
        lines.append(
            f"| {result['request_id']} | {' | '.join(cells)} | "
            f"{_flag(result['completed'])} | {result['rejection_count']} |"
        )
    return "\n".join(lines)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    field_hits = {name: 0 for name in STRUCTURED_FIELDS}
    for result in results:
        for name in STRUCTURED_FIELDS:
            field_hits[name] += int(result["fields"][name]["pass"])
    rows = len(results)
    total = rows * len(STRUCTURED_FIELDS)
    hits = sum(field_hits.values())
    completed = sum(int(result["completed"]) for result in results)
    recovered = sum(int(result["validation_recovery"]) for result in results)
    rejected = sum(int(result["rejection_count"] > 0) for result in results)
    return {
        "rows": rows,
        "field_hits": hits,
        "field_total": total,
        "field_level_accuracy": hits / total if total else 0.0,
        "per_field": {
            name: {"hits": field_hits[name], "accuracy": field_hits[name] / rows if rows else 0.0}
            for name in STRUCTURED_FIELDS
        },
        "completed_rows": completed,
        "completion_rate": completed / rows if rows else 0.0,
        "rows_with_rejections": rejected,
        "validation_recovery_rows": recovered,
        "validation_recovery_rate": recovered / rows if rows else 0.0,
        "explanation_hits": sum(int(result["fields"][EXPLANATION_FIELD]["pass"]) for result in results),
    }


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def debug_request_evidence(dataset, request_id: str, state: dict[str, Any] | None = None) -> None:
    """Temporary dump of raw text versus extracted facts for two requests."""

    if request_id not in {"request_24", "request_25"}:
        return
    from tools.evidence import find_money, get_message_facts, matched_rule_id

    request = dataset.sample_requests[request_id]
    print(f"DEBUG {request_id} evidence", flush=True)
    messages = [
        message
        for message in dataset.messages.values()
        if message.user_id == request.user_id or message.request_id == request_id
    ]
    images = [
        image
        for image in dataset.images.values()
        if image.user_id == request.user_id or image.request_id == request_id
    ]
    print(f"messages: {len(messages)}", flush=True)
    extracted_amounts: list[str] = []
    for message in messages:
        print(f"  {message.message_id} raw: {message.message_text}", flush=True)
        money = find_money(message.message_text)
        print(f"    currency amounts in raw text: {money or 'none'}", flush=True)
        fact_set = get_message_facts(dataset, message_id=message.message_id)
        if not fact_set.facts:
            print("    read_message_facts: no facts", flush=True)
            continue
        for fact in fact_set.facts:
            if fact.amount is not None:
                extracted_amounts.append(format(fact.amount, "f"))
            print(
                f"    read_message_facts: {matched_rule_id(fact)} "
                f"amount={fact.amount} date={fact.effective_date} type={fact.fact_type}",
                flush=True,
            )
        missed = [f"{currency} {amount}" for currency, amount in money if format(amount, "f") not in extracted_amounts]
        print(f"    raw amounts absent from facts: {missed or 'none'}", flush=True)
    print(f"images: {len(images)}", flush=True)
    for image in images:
        path = dataset.paths.image_path(image.image_id)
        print(
            f"  {image.image_id} related_event_id={image.related_event_id} "
            f"file={path}",
            flush=True,
        )
    if not images:
        print("  no image rows and no image text", flush=True)
    evidence = (state or {}).get("extracted_evidence") or []
    print(f"agent extracted_evidence: {len(evidence)}", flush=True)
    for item in evidence:
        print(f"  {item}", flush=True)


def debug_request_24_balance(dataset, request_id: str) -> None:
    """Temporary dump of user_24 events that could explain a 1251.40 gap."""

    if request_id != "request_24":
        return
    from datetime import timedelta
    from decimal import Decimal

    from domain import Direction, EventStatus
    from tools.ledger import build_financial_state
    from tools.money import event_amount_in_home_currency, to_money

    request = dataset.sample_requests[request_id]
    user_id = request.user_id
    profile = dataset.profile(user_id)
    gap = to_money("1251.40")
    recent_start = request.request_date - timedelta(days=180)
    print(f"DEBUG {request_id} balance user_id={user_id}", flush=True)

    settled_credits = Decimal("0")
    settled_debits = Decimal("0")
    skipped_blank = 0
    for event in dataset.events_by_user[user_id]:
        pending_or_scheduled = event.status in {EventStatus.PENDING, EventStatus.SCHEDULED}
        exact_gap = event.amount == gap
        recent_unknown_debit = (
            event.direction is Direction.DEBIT
            and event.category.strip().lower() in {"uncategorized", "unknown"}
            and (event.settlement_date or event.event_date) >= recent_start
        )
        if pending_or_scheduled or exact_gap or recent_unknown_debit:
            print(
                f"  {event.event_id} {event.event_date} status={event.status} "
                f"direction={event.direction} category={event.category} "
                f"amount={event.amount} {event.currency} {event.description}",
                flush=True,
            )
        if event.status is not EventStatus.SETTLED or event.direction is Direction.NON_CASH:
            continue
        if event.amount is None:
            skipped_blank += 1
            continue
        home_amount = event_amount_in_home_currency(dataset, event)
        if event.direction is Direction.CREDIT:
            settled_credits += home_amount
        elif event.direction is Direction.DEBIT:
            settled_debits += home_amount

    reconstructed = to_money(settled_credits - settled_debits)
    state = build_financial_state(dataset, request)
    print(
        f"settled credits {to_money(settled_credits)} - settled debits {to_money(settled_debits)} "
        f"= reconstructed {reconstructed} {profile.home_currency}",
        flush=True,
    )
    print(
        f"profile current_available_balance {profile.current_available_balance} "
        f"simulation opening_balance {state.opening_balance}",
        flush=True,
    )
    print(
        f"opening minus reconstructed {to_money(state.opening_balance - reconstructed)} "
        f"blank settled amounts skipped {skipped_blank}",
        flush=True,
    )


def debug_request_24_normalization(dataset, request_id: str) -> None:
    """Temporary dump of links, foreign currency, bonus credits, and duplicates."""

    if request_id != "request_24":
        return
    from collections import defaultdict

    from domain import Direction
    from tools.ledger import infer_recurring_commitments, resolve_event_lifecycle

    request = dataset.sample_requests[request_id]
    user_id = request.user_id
    home = dataset.profile(user_id).home_currency
    events = dataset.events_by_user[user_id]
    lifecycle = resolve_event_lifecycle(dataset, user_id=user_id, as_of_date=request.request_date)
    print(f"DEBUG {request_id} normalization user_id={user_id} home={home}", flush=True)

    linked = [event for event in events if event.linked_event_id]
    print(f"linked_event_id rows: {len(linked)}", flush=True)
    for event in linked:
        earlier = dataset.events.get(event.linked_event_id)
        earlier_status = earlier.status if earlier is not None else "missing"
        counted = event.event_id in lifecycle.counted_event_ids
        print(
            f"  {event.event_id} -> {event.linked_event_id} "
            f"status={event.status} earlier_status={earlier_status} counted={counted} "
            f"{event.direction} {event.category} {event.amount} {event.currency} "
            f"{event.event_date} {event.description}",
            flush=True,
        )

    foreign = [event for event in events if event.currency != home]
    print(f"non-home currency rows: {len(foreign)}", flush=True)
    for event in foreign:
        print(
            f"  {event.event_id} {event.currency} amount={event.amount} "
            f"status={event.status} {event.direction} {event.category} {event.event_date}",
            flush=True,
        )

    bonus_events = [
        event
        for event in events
        if event.category.strip().lower() == "bonus" and event.direction is Direction.CREDIT
    ]
    print(f"bonus credit events: {len(bonus_events)}", flush=True)
    for event in bonus_events:
        print(
            f"  {event.event_id} {event.event_date} status={event.status} "
            f"amount={event.amount} {event.currency} {event.description}",
            flush=True,
        )
    commitments = infer_recurring_commitments(
        dataset, user_id=user_id, as_of_date=request.request_date
    )
    bonus_commitments = [
        commitment
        for commitment in commitments
        if commitment.direction is Direction.CREDIT and commitment.category.strip().lower() == "bonus"
    ]
    print(f"recurring bonus credits: {len(bonus_commitments)}", flush=True)
    for commitment in bonus_commitments:
        print(
            f"  {commitment.category} amount={commitment.amount} "
            f"sources={commitment.source_event_ids}",
            flush=True,
        )

    groups: dict[tuple, list] = defaultdict(list)
    for event in events:
        key = (
            event.effective_date,
            event.direction,
            event.amount,
            event.currency,
            event.category,
            event.description,
        )
        groups[key].append(event.event_id)
    duplicates = {key: ids for key, ids in groups.items() if len(ids) > 1}
    print(f"duplicate event groups: {len(duplicates)}", flush=True)
    for key, ids in duplicates.items():
        print(f"  {ids} date={key[0]} {key[1]} {key[4]} {key[2]} {key[3]} {key[5]}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the LangGraph agent on 25 labeled requests")
    parser.add_argument(
        "--labels",
        type=Path,
        default=ROOT / "dataset" / "sample_requests.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "code" / "evaluation" / "benchmark_results.json",
    )
    parser.add_argument("--limit", type=int, default=0, help="Score only the first N rows")
    args = parser.parse_args(argv)

    labels = load_labels(args.labels)
    if args.limit > 0:
        labels = labels[: args.limit]
    dataset = load_dataset(ROOT / "dataset")
    reset_parsing_fallbacks()
    extractor = ImageAmountExtractor(
        cache_path=ROOT / "code" / "evaluation" / "vision_receipt_cache.json"
    )
    results: list[dict[str, Any]] = []

    for index, label in enumerate(labels, start=1):
        request_id = label["request_id"]
        print(f"[{index}/{len(labels)}] {request_id}", flush=True)
        debug_request_24_balance(dataset, request_id)
        debug_request_24_normalization(dataset, request_id)
        error: str | None = None
        state: dict[str, Any] | None = None
        try:
            state = run_agent(
                dataset,
                dataset.sample_requests[request_id],
                extractor=extractor,
            )
        except Exception as exc:  # noqa: BLE001 - one row must not stop the batch
            error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        debug_request_evidence(dataset, request_id, state)
        result = score_row(label, state, error)
        results.append(result)
        payload = {"summary": summarize(results), "rows": results}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary = summarize(results)
    print()
    print(render_table(results))
    print()
    print(
        f"Field-level accuracy: {_percent(summary['field_level_accuracy'])} "
        f"({summary['field_hits']}/{summary['field_total']})"
    )
    for name, item in summary["per_field"].items():
        print(f"  {name}: {_percent(item['accuracy'])} ({item['hits']}/{summary['rows']})")
    print(
        f"Completion rate: {_percent(summary['completion_rate'])} "
        f"({summary['completed_rows']}/{summary['rows']})"
    )
    print(
        f"Validation recovery: {summary['validation_recovery_rows']} "
        f"of {summary['rows']} rows finished with rejection_count > 0 "
        f"({_percent(summary['validation_recovery_rate'])})"
    )
    print(
        f"Explanation keyword match: {summary['explanation_hits']}/{summary['rows']}"
    )
    print(f"Wrote {args.output}")
    print("parsing fallbacks:")
    if AUDIT_LOG.is_file():
        print(AUDIT_LOG.read_text(encoding="utf-8"), end="")
    else:
        print("  none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
