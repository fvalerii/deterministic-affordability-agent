"""Trace every category projected for user_19 and whether a floor was applied.

    PYTHONPATH=code .venv/bin/python code/evaluation/user_19_expense_trace.py
"""

from __future__ import annotations

import statistics
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from main import load_environment  # noqa: E402

load_environment()

from domain import Direction, to_money  # noqa: E402
from tools.data import load_dataset  # noqa: E402
from tools.evidence import resolve_blank_amounts  # noqa: E402
from tools.forecast import build_flows, capacity_horizon_end  # noqa: E402
from tools.ledger import expense_run_rate  # noqa: E402
from tools.money import event_amount_in_home_currency  # noqa: E402
from tools.vision import ImageAmountExtractor  # noqa: E402

ZERO = Decimal("0")


def _home(dataset, event, filled_amounts: dict[str, Decimal]) -> Decimal | None:
    if event.amount is None:
        amount = filled_amounts.get(event.event_id)
        if amount is None:
            return None
        return to_money(amount)
    return to_money(event_amount_in_home_currency(dataset, event))


def main() -> None:
    dataset = load_dataset()
    request = dataset.sample_requests["request_19"]
    extractor = ImageAmountExtractor(
        cache_path=ROOT / "code" / "evaluation" / "vision_receipt_cache.json"
    )
    from tools.forecast import build_simulation_state

    state = build_simulation_state(dataset, request, extractor=extractor)
    filled, _unresolved = resolve_blank_amounts(
        dataset, user_id=request.user_id, extractor=extractor
    )
    filled_amounts = {
        adjustment.target_event_id: adjustment.amount
        for adjustment in filled
        if adjustment.kind == "set_event_amount" and adjustment.target_event_id
    }
    cutoff = capacity_horizon_end(state, request)
    flows = [
        flow
        for flow in build_flows(state)
        if state.as_of <= flow.date <= cutoff and flow.direction is Direction.DEBIT
    ]
    print(
        f"request_19 user_19 as_of={state.as_of} capacity_cutoff={cutoff} "
        f"horizon_end={state.horizon_end}"
    )
    print(f"minimum_balance_to_keep={state.minimum_balance_to_keep}")
    print()

    by_category: dict[str, list] = {}
    for flow in flows:
        by_category.setdefault(flow.category or "(none)", []).append(flow)

    commitments = {
        commitment.category: commitment
        for commitment in state.recurring
        if commitment.direction is Direction.DEBIT
    }

    print(
        "category | class | occurrences | projected_each | projected_total | "
        "historical_mean | minimum_allowed_amount | floor_projection | flag"
    )
    bypasses: list[str] = []
    for category in sorted(by_category):
        category_flows = by_category[category]
        commitment = commitments.get(category)
        projected_each = category_flows[0].amount
        projected_total = to_money(sum((flow.amount for flow in category_flows), ZERO))
        if commitment is None:
            print(
                f"{category} | dated | {len(category_flows)} | {projected_each} | "
                f"{projected_total} | n/a | n/a | n/a | one-off dated debit"
            )
            continue

        source = [dataset.events[event_id] for event_id in commitment.source_event_ids]
        amounts = [
            amount
            for event in source
            if (amount := _home(dataset, event, filled_amounts)) is not None
        ]
        historical_mean = to_money(statistics.mean(amounts)) if amounts else None
        floors = [event for event in source if event.minimum_allowed_amount is not None]
        latest_floor = None
        floor_projection = None
        if floors:
            latest_floor = to_money(
                event_amount_in_home_currency(
                    dataset, floors[-1], amount=floors[-1].minimum_allowed_amount
                )
            )
            floor_projection = expense_run_rate(dataset, source, category).amount
        kind = "fixed" if commitment.due_on_request_date else "flexible"
        flag = ""
        if kind == "flexible" and latest_floor is not None and historical_mean is not None:
            if projected_each == historical_mean and projected_each != floor_projection:
                flag = "BYPASS: projecting historical mean, floor ignored"
                bypasses.append(category)
            elif floor_projection is not None and projected_each == floor_projection:
                flag = "floor applied as floor/divisor"
            elif projected_each != latest_floor:
                flag = "projected amount is not the raw minimum_allowed_amount"
        elif kind == "flexible" and latest_floor is None:
            flag = "no minimum_allowed_amount; mean is the rule"
            if category in {"groceries", "shopping", "transport"}:
                flag = "no floor on the series; projecting historical mean"
        print(
            f"{category} | {kind} | {len(category_flows)} | {projected_each} | "
            f"{projected_total} | {historical_mean} | {latest_floor} | "
            f"{floor_projection} | {flag}"
        )
        outside = [
            event
            for event in dataset.events_by_user.get(request.user_id, ())
            if event.category == category
            and event.minimum_allowed_amount is not None
            and event.event_id not in commitment.source_event_ids
        ]
        if outside:
            print(
                "  floor on events excluded from the series: "
                + ", ".join(
                    f"{event.event_id}={event.minimum_allowed_amount}" for event in outside
                )
            )

    print()
    if bypasses:
        print("categories bypassing the floor:", ", ".join(bypasses))
    else:
        print("no flexible category with a floor is projecting its historical mean")


if __name__ == "__main__":
    main()
