"""Day-by-day trough for request_19 through the capacity cutoff.

    PYTHONPATH=code .venv/bin/python code/evaluation/trough_debug_u19.py
"""

from __future__ import annotations

import sys
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from main import load_environment  # noqa: E402

load_environment()

from domain import Direction, to_money  # noqa: E402
from tools.data import load_dataset  # noqa: E402
from tools.forecast import (  # noqa: E402
    aggregate_daily_balances,
    build_flows,
    build_simulation_state,
    calculate_safe_amount_today,
    capacity_horizon_end,
    simulate,
    trough_through,
)
from tools.vision import ImageAmountExtractor  # noqa: E402

ZERO = Decimal("0")


def _describe(flow) -> str:
    label = flow.category or flow.label
    event = flow.event_id or flow.source
    return f"{flow.direction.value} {label} {flow.amount} ({event})"


def main() -> None:
    dataset = load_dataset()
    request = dataset.sample_requests["request_19"]
    extractor = ImageAmountExtractor(
        cache_path=ROOT / "code" / "evaluation" / "vision_receipt_cache.json"
    )
    state = build_simulation_state(dataset, request, extractor=extractor)
    cutoff = capacity_horizon_end(state, request)
    safe = calculate_safe_amount_today(state, request)
    flows = build_flows(state)
    days = aggregate_daily_balances(
        opening_balance=state.opening_balance,
        start=state.as_of,
        end=cutoff,
        flows=flows,
    )
    walked = simulate(state)
    trough_balance, trough_date = trough_through(walked, cutoff)

    print(
        f"request_19 user_19 request_date={request.request_date} "
        f"cutoff={cutoff} minimum_balance={state.minimum_balance_to_keep}"
    )
    print(
        f"safe_amount_today={safe.amount_safe_to_pay} "
        f"limiting_date={safe.limiting_date} limiting_balance={safe.limiting_balance}"
    )
    print(
        f"trough_through={trough_balance} on {trough_date} "
        f"headroom={to_money(trough_balance - state.minimum_balance_to_keep)}"
    )
    print()
    print(
        "date | opening | debits | credits | intraday_low | end_of_day | "
        "trough_candidate"
    )
    lowest_intraday = min(day.intraday_low for day in days)
    for day in days:
        day_flows = [flow for flow in flows if flow.date == day.day and day.day <= cutoff]
        debits = to_money(
            sum((flow.amount for flow in day_flows if flow.direction is Direction.DEBIT), ZERO)
        )
        credits = to_money(
            sum((flow.amount for flow in day_flows if flow.direction is Direction.CREDIT), ZERO)
        )
        mark = ""
        if day.intraday_low == lowest_intraday or day.day == trough_date:
            mark = " TROUGH"
        if debits == ZERO and credits == ZERO and not mark:
            continue
        print(
            f"{day.day.isoformat()} | {day.starting_balance} | {debits} | {credits} | "
            f"{day.intraday_low} | {day.end_of_day_balance} |{mark}"
        )

    focus = trough_date or request.request_date
    window = {focus, focus - timedelta(days=1)}
    print()
    print(f"transactions on {focus.isoformat()} and the preceding day")
    shown = [
        flow
        for flow in flows
        if flow.date in window and request.request_date <= flow.date <= cutoff
    ]
    if not shown:
        print("  none")
    for flow in shown:
        print(f"  {flow.date.isoformat()} {_describe(flow)} source={flow.source}")

    print()
    print("ledger entries that set the trough balance")
    for entry in walked.entries:
        if entry.date > cutoff:
            break
        if entry.balance_after == trough_balance and entry.date == trough_date:
            print(
                f"  {entry.date.isoformat()} {entry.direction.value} {entry.amount} "
                f"{entry.label} balance_after={entry.balance_after} source={entry.source}"
            )


if __name__ == "__main__":
    main()
