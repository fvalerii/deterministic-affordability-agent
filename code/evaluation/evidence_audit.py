"""Audit evidence on the 19 amount_safe_to_pay misses.

    .venv/bin/python code/evaluation/evidence_audit.py

Reads the saved 25-row benchmark, keeps rows whose amount does not match, and
prints only those with a message or a receipt. Image reads use the unavailable
extractor, so a blank receipt is reported as unresolved instead of calling the
vision model.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tools.data import load_dataset  # noqa: E402
from tools.evidence import (  # noqa: E402
    UnavailableExtractor,
    UnresolvedAmountError,
    build_adjustments,
    extract_image_amount,
    get_evidence_index,
    get_message_facts,
    matched_rule_id,
)
from tools.ledger import build_financial_state  # noqa: E402
from tools.parse_log import parsing_fallbacks, reset_parsing_fallbacks  # noqa: E402

BENCHMARK = ROOT / "code" / "evaluation" / "benchmark_results.json"

AMENDED_SALARY = re.compile(
    r"salary has increased|gaji bulanan anda naik|next salary is reduced|"
    r"gaji berikutnya|temporary monthly pay|gaji bulanan sementara|"
    r"salary of .{0,40}resumes|gaji rutin|base salary|gaji pokok|"
    r"remaining confirmed monthly salary|sisa gaji|next payroll|"
    r"penggajian berikutnya|salary increase|kenaikan gaji|"
    r"commission|bonus",
    re.IGNORECASE,
)
RENT_INCREASE = re.compile(
    r"increases monthly rent|menaikkan biaya sewa|monthly rent|"
    r"renewed lease|perpanjangan sewa|\brent\b",
    re.IGNORECASE,
)
CONTRACT_END = re.compile(
    r"employment has ended|seasonal contract has ended|contract has ended|"
    r"no (?:further|regular) salary|tidak ada pembayaran gaji|"
    r"final payroll|last salary|kontrak .{0,30}berakhir",
    re.IGNORECASE,
)


def failing_amount_rows(payload: dict) -> list[dict]:
    misses = []
    for row in payload["rows"]:
        amount = row["fields"]["amount_safe_to_pay"]
        if not amount["pass"]:
            misses.append(row)
    return misses


def topics(text: str) -> list[str]:
    found = []
    if AMENDED_SALARY.search(text):
        found.append("amended salary")
    if RENT_INCREASE.search(text):
        found.append("rent increase")
    if CONTRACT_END.search(text):
        found.append("contract end")
    return found


def fact_line(fact) -> str:
    return (
        f"{matched_rule_id(fact) or 'unruled'} type={fact.fact_type} "
        f"amount={fact.amount} date={fact.effective_date} "
        f"event={fact.subject_event_id}"
    )


def mutation_for(state, source_id: str, notes: tuple[str, ...] = ()) -> str:
    adjustments = [item for item in state.adjustments_applied if item.source_id == source_id]
    overrides = [item for item in state.recurring_overrides if item.source_id == source_id]
    flows = [item for item in state.dated_flows if source_id in item.source]
    relevant_notes = [note for note in notes if source_id in note]
    if adjustments or overrides or flows:
        parts = [f"{item.kind}:{item.reason}" for item in adjustments]
        if overrides:
            parts.append(
                "recurring "
                + ", ".join(
                    f"{item.category}={item.amount} from {item.effective_date}"
                    for item in overrides
                )
            )
        if flows:
            parts.append(
                "flows "
                + ", ".join(f"{item.date}:{item.direction}:{item.amount}" for item in flows)
            )
        return "applied " + "; ".join(parts)
    if relevant_notes:
        return "not applied (" + "; ".join(relevant_notes) + ")"
    return "not applied"


def main() -> None:
    payload = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    dataset = load_dataset(ROOT / "dataset")
    misses = failing_amount_rows(payload)
    print(f"failing amount rows: {len(misses)}")
    flagged: list[str] = []
    shown = 0

    for row in misses:
        request_id = row["request_id"]
        request = dataset.sample_requests[request_id]
        index = get_evidence_index(
            dataset, user_id=request.user_id, request_id=request_id
        )
        if not index.message_ids and not index.image_ids:
            continue
        shown += 1
        amount = row["fields"]["amount_safe_to_pay"]
        print(
            f"\n{request_id} expected={amount['expected']} actual={amount['actual']} "
            f"messages={len(index.message_ids)} images={len(index.image_ids)}"
        )
        adjustments, notes, _refused = build_adjustments(
            dataset, request, extractor=UnavailableExtractor()
        )
        state = build_financial_state(dataset, request, adjustments=adjustments)
        bare = build_financial_state(dataset, request)
        for note in notes:
            print(f"  adjustment note: {note}")

        for message_id in index.message_ids:
            message = dataset.messages[message_id]
            late = message.sent_at.date() > request.request_date
            print(f"  {message_id} raw: {message.message_text}")
            if late:
                print(f"    sent {message.sent_at.date()} after request {request.request_date}")
            fact_set = get_message_facts(dataset, message_id=message_id)
            if fact_set.facts:
                for fact in fact_set.facts:
                    print(f"    read_message_facts: {fact_line(fact)}")
            else:
                print("    read_message_facts: no facts")
            ledger = mutation_for(state, message_id, notes)
            print(f"    ledger: {ledger}")
            mentioned = topics(message.message_text)
            if mentioned and (not fact_set.facts or not ledger.startswith("applied")):
                flagged.append(
                    f"{request_id} {message_id}: {', '.join(mentioned)}; "
                    f"facts={len(fact_set.facts)}; {ledger}"
                )

        bare_amounts = {
            (item.category, item.direction, item.representative_event_id): item.amount
            for item in bare.recurring
        }
        state_amounts = {
            (item.category, item.direction, item.representative_event_id): item.amount
            for item in state.recurring
        }
        changed = [
            (key, bare_amounts[key], state_amounts[key])
            for key in bare_amounts.keys() & state_amounts.keys()
            if bare_amounts[key] != state_amounts[key]
        ]
        dropped = sorted(bare_amounts.keys() - state_amounts.keys())
        if changed or dropped:
            print(f"  recurring amount changes: {changed} dropped: {dropped}")
        elif state.recurring_overrides:
            print(
                "  recurring overrides present: "
                + ", ".join(
                    f"{item.category}={item.amount}" for item in state.recurring_overrides
                )
            )

        for image_id in index.image_ids:
            path = dataset.image_path(image_id)
            image = dataset.images[image_id]
            print(
                f"  {image_id} file={path.name} exists={path.is_file()} "
                f"event={image.related_event_id}"
            )
            event_id = image.related_event_id
            if not event_id:
                print("    extract_image_amount: no linked event")
                print(f"    ledger: {mutation_for(state, image_id, notes)}")
                continue
            try:
                extracted = extract_image_amount(
                    dataset,
                    image_id=image_id,
                    event_id=event_id,
                    extractor=UnavailableExtractor(),
                )
            except (UnresolvedAmountError, OSError, KeyError) as exc:
                print(f"    extract_image_amount: unresolved ({exc})")
            else:
                print(
                    f"    extract_image_amount: {extracted.amount} {extracted.currency} "
                    f"confidence={extracted.confidence}"
                )
            print(f"    ledger: {mutation_for(state, image_id, notes)}")

    print("\nparsing fallbacks on the 25-case run:")
    reset_parsing_fallbacks()
    for request_id in sorted(dataset.sample_requests):
        build_adjustments(
            dataset,
            dataset.sample_requests[request_id],
            extractor=UnavailableExtractor(),
            resolve_images=False,
        )
    recorded = parsing_fallbacks()
    if not recorded:
        print("  none")
    for record in recorded:
        print(
            f"  {record.request_id} action={record.fallback_action} "
            f"reason={record.error_reason}"
        )

    print(f"\nfailing rows with evidence: {shown}")
    print("mentions with no applied fact:")
    if not flagged:
        print("  none")
    for line in flagged:
        print(f"  {line}")


if __name__ == "__main__":
    main()
