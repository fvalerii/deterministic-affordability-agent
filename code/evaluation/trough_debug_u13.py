"""Day-by-day ledger for request_13 through its binding trough.

    PYTHONPATH=code .venv/bin/python code/evaluation/trough_debug_u13.py

The labeled safe amount is 433.40 and the minimum balance is 1300, so the
labeled trough is 1733.40. The predicted safe amount is higher, which means
the simulated trough is too high by the same gap.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from main import load_environment  # noqa: E402

load_environment()

from domain import Direction, EventStatus, to_money  # noqa: E402
from tools.data import load_dataset  # noqa: E402
from tools.forecast import (  # noqa: E402
    build_simulation_state,
    calculate_safe_amount_today,
    capacity_horizon_end,
    simulate,
    trough_through,
)
from tools.ledger import occurrences_between  # noqa: E402
from tools.vision import ImageAmountExtractor  # noqa: E402

ZERO = Decimal("0")
LABEL_SAFE = Decimal("433.40")


def main() -> None:
    dataset = load_dataset()
    request = dataset.sample_requests["request_13"]
    profile = dataset.profile(request.user_id)
    extractor = ImageAmountExtractor(
        cache_path=ROOT / "code" / "evaluation" / "vision_receipt_cache.json"
    )
    state = build_simulation_state(dataset, request, extractor=extractor)
    cutoff = capacity_horizon_end(state, request)
    safe = calculate_safe_amount_today(state, request)
    walked = simulate(state)
    trough_balance, trough_date = trough_through(walked, cutoff)
    label_trough = to_money(LABEL_SAFE + state.minimum_balance_to_keep)
    gap = to_money(trough_balance - label_trough)

    print(
        f"request_13 user_13 request_date={request.request_date} "
        f"deadline={request.desired_completion_date} requested={request.requested_amount}"
    )
    print(
        f"opening={state.opening_balance} minimum={state.minimum_balance_to_keep} "
        f"home={profile.home_currency}"
    )
    print(
        f"capacity_cutoff={cutoff} horizon_end={state.horizon_end} "
        f"safe_amount_today={safe.amount_safe_to_pay} label_safe={LABEL_SAFE}"
    )
    print(
        f"simulated_trough={trough_balance} on {trough_date} "
        f"label_trough={label_trough} gap={gap}"
    )
    print()
    print("date | direction | amount | balance_after | category | source")
    window_amounts: list[Decimal] = []
    for entry in walked.entries:
        if entry.date > (trough_date or cutoff):
            break
        window_amounts.append(entry.amount)
        print(
            f"{entry.date.isoformat()} | {entry.direction.value} | {entry.amount} | "
            f"{entry.balance_after} | {entry.label} | {entry.source}"
        )

    print()
    print("recurring commitments versus settled history")
    history = _settled_by_category(dataset, request.user_id, request.request_date)
    for commitment in state.recurring:
        dates = [
            when.isoformat()
            for when in occurrences_between(commitment, state.as_of, trough_date or cutoff)
        ]
        settled = history.get((commitment.category, commitment.direction), [])
        latest = settled[-1][1] if settled else None
        distinct = sorted({amount for _when, amount in settled})
        flag = ""
        if latest is not None and latest != commitment.amount:
            flag = " DIVERGES_FROM_LATEST"
        elif len(distinct) > 1:
            flag = " HISTORY_NOT_FLAT"
        print(
            f"  {commitment.direction.value} {commitment.category} "
            f"projected={commitment.amount} latest_settled={latest} "
            f"distinct={distinct or 'none'} every {commitment.frequency_days}d "
            f"next={commitment.next_date.isoformat()} "
            f"anchor={commitment.representative_event_id} "
            f"in_window={','.join(dates) or 'none'}{flag}"
        )

    print()
    print("amount overrides")
    if not state.recurring_overrides:
        print("  none")
    for override in state.recurring_overrides:
        print(
            f"  {override.category} {override.amount} "
            f"{override.effective_date} -> {override.effective_end_date} "
            f"{override.source_id}"
        )

    print()
    print("dated flows inside the window")
    shown = False
    for flow in state.dated_flows:
        if state.as_of <= flow.date <= (trough_date or cutoff):
            shown = True
            print(
                f"  {flow.date.isoformat()} {flow.direction.value} {flow.amount} "
                f"{flow.category} {flow.source}"
            )
    if not shown:
        print("  none")

    print()
    print("messages")
    messages = [
        message
        for message in dataset.messages.values()
        if message.user_id == request.user_id or message.request_id == request.request_id
    ]
    if not messages:
        print("  none")
    for message in messages:
        print(f"  {message.message_id} {message.sent_at.date().isoformat()} {message.message_text}")

    print()
    print(f"single flows equal to the {gap} trough gap")
    hits = [
        entry
        for entry in walked.entries
        if entry.date <= (trough_date or cutoff) and entry.amount == gap
    ]
    if not hits:
        print("  none")
    for entry in hits:
        print(
            f"  {entry.date.isoformat()} {entry.direction.value} {entry.amount} "
            f"{entry.label} {entry.source}"
        )

    print()
    print("settled history that is not flat")
    for key, rows in sorted(history.items(), key=lambda item: item[0][0]):
        amounts = {amount for _when, amount in rows}
        if len(amounts) < 2:
            continue
        category, direction = key
        print(f"  {direction.value} {category}")
        for when, amount in rows:
            print(f"    {when.isoformat()} {amount}")


def _settled_by_category(dataset, user_id: str, as_of):
    grouped: dict[tuple[str, Direction], list] = defaultdict(list)
    events = [
        event
        for event in dataset.events_by_user.get(user_id, ())
        if event.status is EventStatus.SETTLED
        and event.amount is not None
        and event.effective_date < as_of
    ]
    events.sort(key=lambda event: (event.effective_date, event.event_id))
    for event in events:
        grouped[(event.category, event.direction)].append((event.effective_date, event.amount))
    return grouped


if __name__ == "__main__":
    main()
