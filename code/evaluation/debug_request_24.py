"""Temporary ledger dump for request_24.

    .venv/bin/python code/evaluation/debug_request_24.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from domain import Direction  # noqa: E402
from tools.data import load_dataset  # noqa: E402
from tools.evidence import UnavailableExtractor  # noqa: E402
from tools.forecast import calculate_safe_amount_today, occurrences_between  # noqa: E402
from tools.ledger import build_financial_state  # noqa: E402
from tools.money import to_money  # noqa: E402


def cadence(frequency_days: int) -> str:
    if frequency_days == 30:
        return "monthly"
    if frequency_days == 7:
        return "weekly"
    if frequency_days == 14:
        return "biweekly"
    return f"every {frequency_days} days"


def main() -> None:
    dataset = load_dataset(ROOT / "dataset")
    request = dataset.sample_requests["request_24"]
    state = build_financial_state(
        dataset, request, extractor=UnavailableExtractor()
    )
    safe = calculate_safe_amount_today(state, request)

    day_zero_debits = [
        flow
        for flow in state.dated_flows
        if flow.date == state.as_of and flow.direction is Direction.DEBIT
    ]
    starting = state.opening_balance
    for flow in day_zero_debits:
        starting = to_money(starting - flow.amount)

    print(f"request_24 as_of={state.as_of} horizon_end={state.horizon_end}")
    print(f"amount_safe_to_pay={safe.amount_safe_to_pay} label=13420")
    print()
    print(f"Starting Balance: {state.opening_balance} {state.home_currency}")
    if day_zero_debits:
        for flow in day_zero_debits:
            print(f"  day-zero debit {flow.date} {flow.category} {flow.amount} {flow.label}")
        print(f"  after day-zero debits: {starting}")
    else:
        print("  day-zero pending debits: none")
        print(f"  after day-zero debits: {starting}")

    print()
    print("Income Streams:")
    credits = [item for item in state.recurring if item.direction is Direction.CREDIT]
    if not credits:
        print("  none")
    for commitment in credits:
        dates = occurrences_between(commitment, state.as_of, state.horizon_end)
        rendered = ", ".join(day.isoformat() for day in dates) or "none"
        print(
            f"  {commitment.category} amount={commitment.amount} "
            f"cadence={cadence(commitment.frequency_days)} "
            f"next={commitment.next_occurrence.isoformat()} "
            f"dates={rendered}"
        )

    print()
    print("Fixed/Variable Expenses:")
    debits = [item for item in state.recurring if item.direction is Direction.DEBIT]
    if not debits:
        print("  none")
    for commitment in sorted(debits, key=lambda item: item.category):
        dates = occurrences_between(commitment, state.as_of, state.horizon_end)
        print(
            f"  {commitment.category} amount={commitment.amount} "
            f"cadence={cadence(commitment.frequency_days)} "
            f"occurrences={len(dates)}"
        )


if __name__ == "__main__":
    main()
