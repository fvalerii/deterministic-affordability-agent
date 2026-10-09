"""Day-by-day ledger for request_08 through its mid-April trough.

    PYTHONPATH=code .venv/bin/python code/evaluation/trough_debug_u08.py

The labeled safe amount is 284.57, so the labeled trough is that amount plus
the 800 minimum (1084.57). A predicted safe amount of 0 only says the
simulated trough did not clear 800. This script prints the actual walk.
"""

from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from main import load_environment  # noqa: E402

load_environment()

from domain import Direction, to_money  # noqa: E402
from tools.data import load_dataset  # noqa: E402
from tools.forecast import (  # noqa: E402
    build_flows,
    build_simulation_state,
    calculate_safe_amount_today,
    capacity_horizon_end,
    simulate,
    trough_through,
)
from tools.ledger import occurrences_between  # noqa: E402
from tools.vision import ImageAmountExtractor  # noqa: E402

ZERO = Decimal("0")
LABEL_SAFE = Decimal("284.57")
LABEL_TROUGH_EXTRA = LABEL_SAFE


def main() -> None:
    dataset = load_dataset()
    request = dataset.sample_requests["request_08"]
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
    gap = to_money(label_trough - trough_balance)

    print(
        f"request_08 user_08 request_date={request.request_date} "
        f"deadline={request.desired_completion_date}"
    )
    print(
        f"opening={state.opening_balance} minimum={state.minimum_balance_to_keep} "
        f"home={profile.home_currency}"
    )
    print(
        f"capacity_cutoff={cutoff} horizon_end={state.horizon_end} "
        f"safe_amount_today={safe.amount_safe_to_pay}"
    )
    print(
        f"simulated_trough={trough_balance} on {trough_date} "
        f"label_trough={label_trough} gap={gap}"
    )
    print()
    print("date | direction | amount | balance_after | category | source")
    amounts: list[Decimal] = []
    for entry in walked.entries:
        if entry.date > (trough_date or cutoff):
            break
        amounts.append(entry.amount)
        print(
            f"{entry.date.isoformat()} | {entry.direction.value} | {entry.amount} | "
            f"{entry.balance_after} | {entry.label} | {entry.source}"
        )

    print()
    print("recurring commitments")
    for commitment in state.recurring:
        dates = [
            when.isoformat()
            for when in occurrences_between(commitment, state.as_of, trough_date or cutoff)
        ]
        print(
            f"  {commitment.direction.value} {commitment.category} "
            f"amount={commitment.amount} every {commitment.frequency_days}d "
            f"next={commitment.next_date.isoformat()} "
            f"anchor={commitment.representative_event_id} "
            f"in_window={','.join(dates) or 'none'}"
        )

    print()
    print("dated flows inside the window")
    for flow in state.dated_flows:
        if state.as_of <= flow.date <= (trough_date or cutoff):
            print(
                f"  {flow.date.isoformat()} {flow.direction.value} {flow.amount} "
                f"{flow.category} {flow.source}"
            )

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
    print(f"flows whose amount equals the {LABEL_TROUGH_EXTRA} cushion")
    hits = [
        entry
        for entry in walked.entries
        if entry.date <= (trough_date or cutoff) and entry.amount == LABEL_TROUGH_EXTRA
    ]
    if not hits:
        print("  none")
    for entry in hits:
        print(f"  {entry.date.isoformat()} {entry.direction.value} {entry.amount} {entry.source}")

    print()
    print(f"subsets of distinct flow amounts that sum to the {gap} trough gap")
    unique = sorted(set(amounts))
    found = _subset_sums(unique, gap)
    if not found:
        print("  no combination of up to 4 distinct amounts")
    for combo in found:
        print("  " + " + ".join(str(part) for part in combo))


def _subset_sums(amounts: list[Decimal], target: Decimal, limit: int = 4) -> list[tuple[Decimal, ...]]:
    """Unique combinations of at most ``limit`` amounts that add up to ``target``."""
    found: list[tuple[Decimal, ...]] = []

    def walk(start: int, chosen: list[Decimal], total: Decimal) -> None:
        if len(found) >= 12 or len(chosen) > limit:
            return
        if chosen and total == target:
            found.append(tuple(chosen))
        if len(chosen) == limit or total > target:
            return
        for index in range(start, len(amounts)):
            chosen.append(amounts[index])
            walk(index + 1, chosen, total + amounts[index])
            chosen.pop()

    walk(0, [], ZERO)
    return found


if __name__ == "__main__":
    main()
