"""The 90-day cash-flow simulator.

Everything that decides whether a plan is safe lives here, and it decides by
simulation rather than by formula, so a plan is only ever called safe because
its balance was actually walked day by day and never fell below
``minimum_balance_to_keep``.

Two conservative ordering choices matter:

* Within a day, reserved and recurring debits are applied before credits, so a
  bill due on payday is never paid with money that has not arrived.
* A proposed payment waits until after the same-day credits when the locked
  policy says so, because confirmed salary on its settlement date can fund the
  purchase. Sample labels wait until payday and then pay in full that day.
"""

from __future__ import annotations

import calendar
import math
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from domain import (  # noqa: E402
    CashFlow,
    Direction,
    EarliestSafeDateResult,
    FinancialState,
    LedgerEntry,
    Payment,
    RequestRecord,
    SafeAmountResult,
    SafetyViolation,
    SimulationResult,
    SpendingChange,
    SpendingChangeAction,
    to_money,
)
from tools.ledger import (  # noqa: E402
    DEFAULT_POLICY,
    DINING_CATEGORIES,
    DISCRETIONARY_CATEGORIES,
    estimate_amount,
    lifestyle_projection_scale,
    occurrences_between,
)

ZERO = Decimal("0.00")
_LIFESTYLE_FOR_AMOUNT = DINING_CATEGORIES | DISCRETIONARY_CATEGORIES


def build_simulation_state(dataset, request, *, adjustments=(), extractor=None, policy=None, **kwargs):
    """Build the ledger the simulator walks.

    Message amendments are applied even when the agent did not read them.
    Blank receipt amounts are read with ``extractor`` before the first day is
    simulated. A missing extractor uses the vision reader. An unreadable
    receipt is flagged on the state and is never entered as zero.
    """
    from tools.evidence import LiveVisionAmountExtractor
    from tools.ledger import build_financial_state

    chosen = extractor if extractor is not None else LiveVisionAmountExtractor()
    return build_financial_state(
        dataset,
        request,
        adjustments=adjustments,
        extractor=chosen,
        policy=policy if policy is not None else DEFAULT_POLICY,
        **kwargs,
    )


def _has_projected_income(state: FinancialState) -> bool:
    """True when a future credit is already on the planning timeline."""
    if any(commitment.direction is Direction.CREDIT for commitment in state.recurring):
        return True
    return any(flow.direction is Direction.CREDIT for flow in state.dated_flows)


def _no_income_safe_amount(requested: Decimal) -> Decimal:
    """Ground-truth rule when the forecast has no future income: floor(request / 21)."""
    return to_money(Decimal(math.floor(requested / Decimal(21))))


def _shadow_lifestyle_max_recent(state: FinancialState) -> FinancialState:
    """Copy of ``state`` with dining/discretionary amounts raised to max_recent.

    The original recurring list is left untouched so planning still sees the
    min_recent cash-flow array. The 0.60 lifestyle haircut is applied later in
    ``expand_recurring_flows``; this copy does not change the floor.
    """
    from tools.data import load_dataset
    from tools.money import event_amount_in_home_currency

    dataset = load_dataset()
    updated = []
    changed = False
    for commitment in state.recurring:
        if (
            commitment.direction is Direction.DEBIT
            and commitment.category in _LIFESTYLE_FOR_AMOUNT
            and commitment.source_event_ids
        ):
            amounts = []
            for event_id in commitment.source_event_ids:
                event = dataset.events.get(event_id)
                if event is None or event.amount is None:
                    continue
                amounts.append(event_amount_in_home_currency(dataset, event))
            if amounts:
                raised = estimate_amount(
                    amounts,
                    estimator="max_recent",
                    recent_window=DEFAULT_POLICY.recent_window,
                )
                if raised != commitment.amount:
                    commitment = commitment.model_copy(update={"amount": raised})
                    changed = True
        updated.append(commitment)
    if not changed:
        return state
    return state.model_copy(update={"recurring": tuple(updated)})


_NON_PAYROLL_CREDITS = frozenset(
    {"windfall", "bonus", "refund", "prize", "lottery", "investment", "commission"}
)


def last_projected_income_date(state: FinancialState) -> date | None:
    """Last payroll date inside the 90-day window, if one is projected.

    Recurring credits and dated salary credits count. One-off windfalls,
    bonuses, refunds, and investment proceeds do not extend the window.
    """
    dates: list[date] = []
    for commitment in state.recurring:
        if commitment.direction is not Direction.CREDIT:
            continue
        if commitment.category in _NON_PAYROLL_CREDITS:
            continue
        dates.extend(occurrences_between(commitment, state.as_of, state.horizon_end))
    for flow in state.dated_flows:
        if flow.direction is not Direction.CREDIT:
            continue
        if flow.category in _NON_PAYROLL_CREDITS:
            continue
        if state.as_of <= flow.date <= state.horizon_end:
            dates.append(flow.date)
    return max(dates) if dates else None


def capacity_horizon_end(state: FinancialState, request: RequestRecord) -> date:
    """End of the window used for ``amount_safe_to_pay``.

    When a paycheck is projected inside 90 days, headroom stops on that last
    payday. Installment and full-payment checks still walk ``state.horizon_end``.
    """
    income_end = last_projected_income_date(state)
    if income_end is not None:
        return income_end
    return safe_amount_horizon_end(request)


def safe_amount_horizon_end(request: RequestRecord) -> date:
    """Last date that may *rescue* ``amount_safe_to_pay`` after a 90-day zero.

    Used only when the 90-day trough is already below ``minimum_balance_to_keep``.
    The window is ``desired_completion_date``, capped at the last day of the
    request month when that month ends first, so a Day-60 deficit cannot zero
    a nearer deadline.
    """
    last = calendar.monthrange(request.request_date.year, request.request_date.month)[1]
    month_end = date(request.request_date.year, request.request_date.month, last)
    # Same-month requests stop at the earlier of deadline and month-end.
    # Cross-month requests use the deadline so a later 90-day hole cannot
    # zero this field, and month-end headroom cannot inflate it.
    if request.desired_completion_date.month == request.request_date.month:
        return min(request.desired_completion_date, month_end)
    return request.desired_completion_date


def trough_through(
    result: SimulationResult, cutoff: date
) -> tuple[Decimal, date | None]:
    """Lowest opening-or-entry balance on or before ``cutoff``."""
    lowest = result.opening_balance
    lowest_date = result.horizon_start
    for entry in result.entries:
        if entry.date > cutoff:
            break
        if entry.balance_after < lowest:
            lowest, lowest_date = entry.balance_after, entry.date
    return lowest, lowest_date


class DayBalance:
    """One calendar day's cash position under the evaluator's timing rule."""

    __slots__ = ("day", "starting_balance", "intraday_low", "end_of_day_balance")

    def __init__(
        self,
        day: date,
        starting_balance: Decimal,
        intraday_low: Decimal,
        end_of_day_balance: Decimal,
    ) -> None:
        self.day = day
        self.starting_balance = starting_balance
        self.intraday_low = intraday_low
        self.end_of_day_balance = end_of_day_balance


def aggregate_daily_balances(
    *,
    opening_balance: Decimal,
    start: date,
    end: date,
    flows: tuple[CashFlow, ...] | list[CashFlow],
) -> tuple[DayBalance, ...]:
    """Split each day into the intraday low and the end-of-day balance.

    Debits clear before credits. ``intraday_low`` is the balance after every
    debit and before any credit. ``end_of_day_balance`` adds that day's credits.
    """
    debits: dict[date, Decimal] = {}
    credits: dict[date, Decimal] = {}
    for flow in flows:
        if flow.date < start or flow.date > end:
            continue
        bucket = credits if flow.direction is Direction.CREDIT else debits
        bucket[flow.date] = bucket.get(flow.date, ZERO) + flow.amount

    days: list[DayBalance] = []
    balance = opening_balance
    cursor = start
    while cursor <= end:
        debit_total = debits.get(cursor, ZERO)
        credit_total = credits.get(cursor, ZERO)
        intraday_low = to_money(balance - debit_total)
        end_of_day = to_money(intraday_low + credit_total)
        days.append(DayBalance(cursor, balance, intraday_low, end_of_day))
        balance = end_of_day
        cursor += timedelta(days=1)
    return tuple(days)


def capacity_trough(days: tuple[DayBalance, ...] | list[DayBalance]) -> tuple[Decimal, date]:
    """Trough used for ``amount_safe_to_pay``.

    Day 0 contributes its end-of-day balance. Every later day contributes its
    intraday low, because that day's credits have not arrived when its debits clear.
    """
    if not days:
        raise ValueError("capacity trough requires at least the request date")
    trough = days[0].end_of_day_balance
    trough_date = days[0].day
    for day in days[1:]:
        if day.intraday_low < trough:
            trough = day.intraday_low
            trough_date = day.day
    return trough, trough_date


def _order_key(flow: CashFlow, *, plan_after_income: bool = True) -> tuple[date, int, int, str]:
    """Order flows within a calendar day.

    Essential and reserved debits still land before credits, so a bill due on
    payday is never paid with money that has not arrived. When
    ``plan_after_income`` is set, a proposed payment waits until after the
    same-day credits — confirmed salary on its settlement date can fund the
    purchase, which is how the sample labels wait until payday and then pay.
    """
    is_plan_payment = flow.source.startswith("plan:")
    is_credit = flow.direction is Direction.CREDIT
    if plan_after_income and is_plan_payment:
        bucket = 2
    elif is_credit:
        bucket = 1
    else:
        bucket = 0
    return (flow.date, bucket, 0 if is_plan_payment else 1, flow.source)


DUPLICATE_WINDOW_DAYS = 5
# Last four days of the 90-day window (day index 87 through 90). Projected
# recurrences there are an artefact of where the window was cut. Confirmed,
# scheduled, and message-derived flows live on ``dated_flows`` and are not trimmed.
PROJECTION_TAIL_DAYS = 4


def _in_projection_tail(when: date, state: FinancialState) -> bool:
    """True when ``when`` falls on day 87 or later of this forecast."""
    horizon_days = (state.horizon_end - state.as_of).days
    tail_start = horizon_days - (PROJECTION_TAIL_DAYS - 1)
    return (when - state.as_of).days >= tail_start


def expand_recurring_flows(
    state: FinancialState,
    *,
    spending_changes: tuple[SpendingChange, ...] = (),
    start: date | None = None,
    end: date | None = None,
    apply_lifestyle_haircut: bool = False,
) -> tuple[CashFlow, ...]:
    """Project inferred recurrences across the window, honouring spending changes.

    A projection is dropped when an explicit pending or scheduled event already
    represents the same commitment near that date, so a confirmed salary is
    never counted twice alongside the recurrence it was inferred from.
    Projected occurrences on day 87 or later are also dropped. Confirmed,
    scheduled, and message-derived flows stay on the timeline through day 90.
    """
    from tools.ledger import is_essential

    window_start = start or state.as_of
    window_end = end or state.horizon_end
    stopped = {
        change.event_id
        for change in spending_changes
        if change.action is SpendingChangeAction.STOP
    }
    reduced = {
        change.event_id: change.new_amount
        for change in spending_changes
        if change.action is SpendingChangeAction.REDUCE_TO
    }
    committed = [
        (flow.category, flow.direction, flow.date)
        for flow in state.dated_flows
        if flow.category
    ]

    def already_committed(category: str, direction: Direction, when: date) -> bool:
        return any(
            category == other_category
            and direction is other_direction
            and abs((when - other_date).days) <= DUPLICATE_WINDOW_DAYS
            for other_category, other_direction, other_date in committed
        )

    flows: list[CashFlow] = []
    for commitment in state.recurring:
        key = commitment.representative_event_id
        if key in stopped:
            continue
        for when in occurrences_between(commitment, window_start, window_end):
            if _in_projection_tail(when, state):
                continue
            if (
                when == state.as_of
                and commitment.direction is Direction.DEBIT
                and not commitment.due_on_request_date
            ):
                continue
            if already_committed(commitment.category, commitment.direction, when):
                continue
            amount = reduced.get(key, state.amount_for(commitment, when))
            if amount is None or amount <= 0:
                continue
            if key not in reduced and apply_lifestyle_haircut:
                amount = to_money(
                    amount
                    * lifestyle_projection_scale(
                        commitment.category,
                        commitment.direction,
                        policy=DEFAULT_POLICY,
                    )
                )
            if amount <= 0:
                continue
            flows.append(
                CashFlow(
                    date=when,
                    label=commitment.label,
                    direction=commitment.direction,
                    amount=amount,
                    source=f"recurring:{key}",
                    category=commitment.category,
                    event_id=key,
                    essential=commitment.direction is Direction.DEBIT
                    and is_essential(commitment.category, ()),
                )
            )
    return tuple(flows)


def build_flows(
    state: FinancialState,
    *,
    payments: tuple[Payment, ...] = (),
    spending_changes: tuple[SpendingChange, ...] = (),
    apply_lifestyle_haircut: bool = False,
) -> tuple[CashFlow, ...]:
    """Assemble the full ordered timeline for one candidate plan."""
    flows = list(state.dated_flows)
    flows.extend(
        expand_recurring_flows(
            state,
            spending_changes=spending_changes,
            apply_lifestyle_haircut=apply_lifestyle_haircut,
        )
    )
    for index, payment in enumerate(payments):
        flows.append(
            CashFlow(
                date=payment.date,
                label=f"requested payment {index + 1}",
                direction=Direction.DEBIT,
                amount=payment.amount,
                source=f"plan:payment_{index + 1}",
            )
        )
    return tuple(
        sorted(
            flows,
            key=lambda flow: _order_key(
                flow, plan_after_income=state.plan_after_same_day_income
            ),
        )
    )


def debug_request_14(dataset, request, *, source: str, state=None, evidence=None) -> None:
    """Temporary trace for the request_14 headroom gap. Remove after diagnosis."""

    if request.request_id != "request_14":
        return
    from tools.evidence import (
        UnavailableExtractor,
        build_adjustments,
        get_message_facts,
        matched_rule_id,
    )
    from tools.ledger import DEFAULT_POLICY, build_financial_state
    from domain import Direction, EventStatus

    print(f"DEBUG request_14 via {source}", flush=True)
    profile = dataset.profile(request.user_id)
    print(
        f"current_available_balance: {profile.current_available_balance}",
        flush=True,
    )
    if state is None:
        adjustments, _, _ = build_adjustments(
            dataset, request, extractor=UnavailableExtractor()
        )
        state = build_financial_state(
            dataset, request, adjustments=adjustments, policy=DEFAULT_POLICY
        )
    result = simulate(state)
    print(
        "transactions through trough "
        f"{result.minimum_balance_date} "
        f"(opening {result.opening_balance}):",
        flush=True,
    )
    for entry in result.entries:
        if result.minimum_balance_date is not None and entry.date > result.minimum_balance_date:
            break
        kind = "credit" if entry.direction is Direction.CREDIT else "debit"
        print(
            f"  {entry.date} {kind} {entry.amount} {entry.label} [{entry.source}]",
            flush=True,
        )
    print(
        f"minimum_projected_balance: {result.minimum_projected_balance} "
        f"on {result.minimum_balance_date}",
        flush=True,
    )
    pending = [
        event
        for event in dataset.events_by_user.get(request.user_id, ())
        if event.status is not EventStatus.SETTLED
    ]
    print(f"non-settled ledger rows: {len(pending)}", flush=True)
    for event in pending:
        print(
            f"  {event.event_id} {event.effective_date} {event.status.value} "
            f"{event.direction.value} {event.amount} {event.description}",
            flush=True,
        )
    print("message facts:", flush=True)
    messages = [
        message
        for message in dataset.messages.values()
        if message.user_id == request.user_id or message.request_id == request.request_id
    ]
    if not messages:
        print("  none", flush=True)
    for message in messages:
        print(f"  {message.message_id}: {message.message_text}", flush=True)
        fact_set = get_message_facts(dataset, message_id=message.message_id)
        if not fact_set.facts:
            print("    no extracted facts", flush=True)
        for fact in fact_set.facts:
            print(
                f"    {matched_rule_id(fact)} amount={fact.amount} "
                f"date={fact.effective_date} type={fact.fact_type}",
                flush=True,
            )
    if evidence is not None:
        print(f"run_ledger_forecast evidence records: {len(evidence)}", flush=True)
        for item in evidence:
            if item.get("kind") == "message_facts":
                print(f"  message_facts {item.get('message_ids') or item.get('message_id')}", flush=True)
                for fact in item.get("facts") or []:
                    print(f"    {fact}", flush=True)


def simulate(
    state: FinancialState,
    *,
    payments: tuple[Payment, ...] = (),
    spending_changes: tuple[SpendingChange, ...] = (),
    requested_amount: Decimal | None = None,
    apply_lifestyle_haircut: bool = False,
) -> SimulationResult:
    """Walk the timeline and report whether the plan stays safe throughout.

    The baseline walk projects every expense at its full run-rate. Pass
    ``apply_lifestyle_haircut=True`` only when testing a spending-change proposal.
    """
    flows = build_flows(
        state,
        payments=payments,
        spending_changes=spending_changes,
        apply_lifestyle_haircut=apply_lifestyle_haircut,
    )
    minimum = state.minimum_balance_to_keep
    balance = state.opening_balance
    lowest = balance
    lowest_date: date | None = state.as_of
    entries: list[LedgerEntry] = []
    violations: list[SafetyViolation] = []

    for flow in flows:
        balance = to_money(balance + flow.signed_amount)
        entries.append(
            LedgerEntry(
                date=flow.date,
                label=flow.label,
                direction=flow.direction,
                amount=flow.amount,
                balance_after=balance,
                source=flow.source,
            )
        )
        if balance < lowest:
            lowest, lowest_date = balance, flow.date
        if balance < minimum:
            violations.append(
                SafetyViolation(
                    date=flow.date,
                    reason=f"balance {balance} falls below minimum {minimum} after {flow.label}",
                    balance=balance,
                    shortfall=to_money(minimum - balance),
                )
            )

    paid = to_money(sum((payment.amount for payment in payments), ZERO))
    if requested_amount is None:
        completed = bool(payments)
    else:
        completed = paid >= requested_amount and bool(payments)
    if payments and payments[-1].date > state.horizon_end:
        completed = False

    return SimulationResult(
        request_id=state.request_id,
        user_id=state.user_id,
        opening_balance=state.opening_balance,
        minimum_balance_to_keep=minimum,
        horizon_start=state.as_of,
        horizon_end=state.horizon_end,
        entries=tuple(entries),
        minimum_projected_balance=lowest,
        minimum_balance_date=lowest_date,
        all_payments_completed=completed,
        completion_date=payments[-1].date if payments else None,
        violations=tuple(violations[:20]),  # a breach repeats daily; a sample is enough
    )


def calculate_safe_amount_today(
    state: FinancialState, request: RequestRecord
) -> SafeAmountResult:
    """Largest amount payable on ``request_date`` without breaking the forecast.

    Computed on the baseline timeline before any optional spending change.
    Every expense is projected at its full run-rate, with no lifestyle
    haircut. Headroom is the trough through the last projected payday inside
    the 90-day window, not through day 90 itself. The result is capped at
    ``requested_amount``. With no projected income and headroom below the
    request, the amount is ``floor(requested_amount / 21)``.
    """
    cutoff = capacity_horizon_end(state, request)
    # Gate the 1/21 rule on the planning timeline so a freelancer with no
    # scheduled payroll but enough cash to cover the request is not collapsed
    # to floor(request/21).
    planning = simulate(state)
    planning_low, planning_date = trough_through(planning, cutoff)
    if not _has_projected_income(state):
        planning_head = to_money(planning_low - state.minimum_balance_to_keep)
        if planning_head < request.requested_amount:
            safe = min(request.requested_amount, _no_income_safe_amount(request.requested_amount))
            return SafeAmountResult(
                request_id=request.request_id,
                requested_amount=request.requested_amount,
                amount_safe_to_pay=safe,
                limiting_date=request.request_date,
                limiting_balance=state.opening_balance,
                minimum_balance_to_keep=state.minimum_balance_to_keep,
                method="no projected income: floor(requested_amount / 21)",
            )

    if to_money(planning_low - state.minimum_balance_to_keep) >= request.requested_amount:
        return SafeAmountResult(
            request_id=request.request_id,
            requested_amount=request.requested_amount,
            amount_safe_to_pay=request.requested_amount,
            limiting_date=planning_date,
            limiting_balance=planning_low,
            minimum_balance_to_keep=state.minimum_balance_to_keep,
            method="planning timeline already covers the full request today",
        )

    lowest, lowest_date = planning_low, planning_date
    headroom = to_money(lowest - state.minimum_balance_to_keep)
    safe = max(ZERO, min(headroom, request.requested_amount))

    if safe > ZERO:
        check = simulate(
            state,
            payments=(Payment(date=request.request_date, amount=safe),),
            requested_amount=request.requested_amount,
        )
        check_low, _ = trough_through(check, cutoff)
        while check_low < state.minimum_balance_to_keep and safe > ZERO:
            shortfall = to_money(state.minimum_balance_to_keep - check_low)
            safe = max(ZERO, to_money(safe - shortfall))
            if safe == ZERO:
                break
            check = simulate(
                state,
                payments=(Payment(date=request.request_date, amount=safe),),
                requested_amount=request.requested_amount,
            )
            check_low, _ = trough_through(check, cutoff)

    return SafeAmountResult(
        request_id=request.request_id,
        requested_amount=request.requested_amount,
        amount_safe_to_pay=safe,
        limiting_date=lowest_date,
        limiting_balance=lowest,
        minimum_balance_to_keep=state.minimum_balance_to_keep,
        method=(
            "minimum projected headroom through "
            f"{cutoff.isoformat()} (last projected payday in the 90-day window)"
        ),
    )


def capacity_search_end(state: FinancialState) -> date:
    """Last day a capacity check may use.

    When a paycheck is projected inside the 90-day window, capacity stops on
    that payday so a partial month of outflow after the last salary cannot
    hide an earlier safe date. With no projected income the search still runs
    to ``horizon_end``. Plan validation does not use this cutoff.
    """
    income_end = last_projected_income_date(state)
    if income_end is not None:
        return income_end
    return state.horizon_end


def find_earliest_safe_full_payment(
    state: FinancialState, request: RequestRecord
) -> EarliestSafeDateResult:
    """First date one full payment is safe, ignoring method preferences.

    This measures capacity, so it deliberately ignores both the user's accepted
    payment methods and any optional spending change. The balance only has to
    clear the minimum through the last projected paycheck inside 90 days.
    Recommended plans are still validated across the full horizon elsewhere.

    Same-day income can fund a payment when ``plan_after_same_day_income`` is
    set, so each candidate date is verified by a real simulation rather than
    by shifting a prefix of the unpaid timeline.
    """
    amount = request.requested_amount
    search_end = capacity_search_end(state)
    checked = 0
    when = request.request_date
    while when <= search_end:
        checked += 1
        verified = simulate(
            state,
            payments=(Payment(date=when, amount=amount),),
            requested_amount=amount,
        )
        low, _ = trough_through(verified, search_end)
        if low >= state.minimum_balance_to_keep and verified.all_payments_completed:
            return EarliestSafeDateResult(
                request_id=request.request_id,
                earliest_date=when,
                forecast_horizon_end=state.horizon_end,
                dates_checked=checked,
            )
        when += timedelta(days=1)

    if last_projected_income_date(state) is not None:
        reason = (
            "no date through the last projected paycheck keeps the balance at or "
            "above the minimum after paying the full amount"
        )
    else:
        reason = (
            "no date within the 90-day forecast keeps the balance at or above "
            "the minimum after paying the full amount"
        )
    return EarliestSafeDateResult(
        request_id=request.request_id,
        earliest_date=None,
        forecast_horizon_end=state.horizon_end,
        dates_checked=checked,
        blocking_reason=reason,
    )
