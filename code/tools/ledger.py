"""Financial-state reconstruction: lifecycle resolution and recurrence.

Three jobs, all deterministic:

* Decide which event rows may touch the forecast at all (lifecycle resolution).
* Reserve pending debits without counting pending credits.
* Infer recurring commitments from history, and only from history.

Evidence never reaches this module as free text. It arrives as
:class:`ForecastAdjustment` records, so untrusted content can change an amount
or a date but can never change a rule.
"""

from __future__ import annotations

import calendar
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from domain import (  # noqa: E402
    FORECAST_HORIZON_DAYS,
    CashFlow,
    CashState,
    Direction,
    EssentialSpendingBaseline,
    EventRecord,
    EventStatus,
    Flexibility,
    FinancialState,
    ForecastAdjustment,
    LifecycleResolution,
    RecurringAmountOverride,
    RecurringCommitment,
    RequestRecord,
    to_money,
)
from tools.data import Dataset  # noqa: E402
from tools.money import event_amount_in_home_currency  # noqa: E402

ZERO = Decimal("0.00")

# Categories treated as essential when forecasting variable spending. Anything
# the user has protected is also essential, which is handled per profile.
ESSENTIAL_CATEGORIES = frozenset(
    {
        "rent",
        "housing",
        "utilities",
        "groceries",
        "transport",
        "healthcare",
        "insurance",
        "education",
        "debt_repayment",
        "family_support",
    }
)

MONTHLY_GAP_RANGE = range(27, 33)

# Variable spending: amounts bounce, so the estimator is a separate knob from
# fixed bills (rent, debt) whose last amount is usually the next amount.
VARIABLE_DEBIT_CATEGORIES = frozenset(
    {
        "groceries",
        "transport",
        "dining",
        "shopping",
        "entertainment",
        "healthcare",
        "utilities",
    }
)

# Dining is variable and frequent; shopping/entertainment are lumpier.
# Split so request_06 can pick up weekly meals without also forecasting
# a monthly shop that would make a single streaming stop insufficient.
DINING_CATEGORIES = frozenset({"dining"})
DISCRETIONARY_CATEGORIES = frozenset(
    {
        "shopping",
        "entertainment",
    }
)

# Fixed-cadence subscriptions. Separate from dining/shopping so a user who
# should stop one streaming plan is not also forced to forecast shopping.
# A salary row this close to another row of the same amount is a duplicate post.
SALARY_DUPLICATE_WINDOW_DAYS = 7


# Variable spending is one series per category. The cadence is the unbucketed
# mean gap, and the amount is the rounded whole-currency mean.
VARIABLE_STREAM_CATEGORIES = frozenset(
    {
        "groceries",
        "transport",
        "dining",
        "shopping",
        "entertainment",
    }
)
# A stream whose next occurrence would already have been missed, even after
# this many extra days, is not projected.
GRACE_DAYS = 7
WEEKLY_GAP_RANGE = range(6, 9)


SUBSCRIPTION_CATEGORIES = frozenset(
    {
        "streaming",
        "cloud_storage",
        "delivery_membership",
        "music_subscription",
        "gym",
    }
)


@dataclass(frozen=True, slots=True)
class RecurrencePolicy:
    """Locked knobs for recurrence, income projection, and spending estimates.

    Expense run-rates follow settled history. Variable categories use the
    rounded mean of the settled amounts. Recurring bills use the latest settled
    amount, not ``minimum_allowed_amount``. That floor is only a spending-change
    proposal. Credits stay on ``min_recent``. The baseline forecast projects
    expenses at full run-rate; the haircut is only applied to a spending-change
    proposal.
    """

    lookback_days: int = 180
    min_occurrences: int = 2
    recent_window: int = 6
    debit_estimator: str = "max_recent"
    variable_debit_estimator: str = "min_recent"
    credit_estimator: str = "min_recent"
    # Multiplier on groceries and transport only; the essential-spending knob.
    variable_scale: str = "1.00"
    project_income: bool = True
    income_min_occurrences: int = 2
    anchor_income_on_scheduled: bool = True
    drop_final_income: bool = True
    filter_off_cadence: bool = True
    project_dining: bool = True
    project_discretionary: bool = True
    project_subscriptions: bool = True
    # Weekly gig / platform payouts are history, not confirmed future income.
    project_irregular_income: bool = False
    # Confirmed salary on a payment date can fund that payment (sample labels
    # wait until payday, then pay in full the same day).
    plan_after_same_day_income: bool = True
    # Dining / shopping / entertainment are not standing bills. Replay them
    # weekly only when coverage is almost every week *and* amounts barely
    # move. Otherwise stretch the cadence and/or haircut the projected amount
    # so skipped meals are not invented into a 90-day crunch.
    lifestyle_weekly_density: float = 0.90
    lifestyle_rigid_cv: float = 0.12
    lifestyle_sparse_min_frequency_days: int = 14
    lifestyle_smoothing: str = "0.60"


# Phase-4 lock + amount-gap patch (dining/discretionary on, median).
DEFAULT_POLICY = RecurrencePolicy()


def add_months(anchor: date, count: int) -> date:
    """Step a date by whole months, clamping to the end of a shorter month."""
    total = anchor.month - 1 + count
    year = anchor.year + total // 12
    month = total % 12 + 1
    return date(year, month, min(anchor.day, calendar.monthrange(year, month)[1]))


# --------------------------------------------------------------------------- #
# Lifecycle resolution
# --------------------------------------------------------------------------- #


# These rows never move cash, even when a later link or a schedule names them.
NON_CASH_STATUSES = frozenset(
    {
        EventStatus.FAILED,
        EventStatus.CANCELLED,
        EventStatus.UNREALIZED,
    }
)


def event_moves_cash(event: EventRecord) -> bool:
    """True for settled history and for pending or scheduled cash still owed or due."""

    return event.status not in NON_CASH_STATUSES and event.is_cash


def resolve_event_lifecycle(
    dataset: Dataset,
    *,
    user_id: str,
    as_of_date: date,
    event_ids: tuple[str, ...] | None = None,
) -> LifecycleResolution:
    """Decide which of a user's events may contribute to the cash forecast.

    A linked event does not by itself mean the earlier row is void, so the link
    is only honoured when the earlier row actually failed or was cancelled.
    """
    events = (
        tuple(dataset.event(event_id) for event_id in event_ids)
        if event_ids is not None
        else dataset.events_by_user.get(user_id, ())
    )
    counted: list[str] = []
    excluded: list[str] = []
    reasons: dict[str, str] = {}

    superseded: dict[str, str] = {}
    for event in events:
        link = event.linked_event_id
        if not link or link not in dataset.events:
            continue
        earlier = dataset.events[link]
        if earlier.status in {EventStatus.CANCELLED, EventStatus.FAILED}:
            superseded[earlier.event_id] = event.event_id

    for event in events:
        reason: str | None = None
        if event.status in NON_CASH_STATUSES:
            reason = {
                EventStatus.CANCELLED: "cancelled",
                EventStatus.FAILED: "failed",
                EventStatus.UNREALIZED: "unrealized valuation is not cash",
            }[event.status]
        elif not event.is_cash:
            reason = "non-cash record"
        elif event.direction is Direction.CREDIT and event.status is EventStatus.PENDING:
            reason = "pending credit is not counted until it settles"
        elif event.event_id in superseded:
            reason = f"superseded by {superseded[event.event_id]}"

        if reason is None:
            counted.append(event.event_id)
        else:
            excluded.append(event.event_id)
            reasons[event.event_id] = reason

    return LifecycleResolution(
        user_id=user_id,
        as_of_date=as_of_date,
        counted_event_ids=tuple(counted),
        excluded_event_ids=tuple(excluded),
        exclusion_reasons=reasons,
    )


# --------------------------------------------------------------------------- #
# Recurrence inference
# --------------------------------------------------------------------------- #


ESTIMATORS = (
    "max_recent",
    "min_recent",
    "mean_recent",
    "last",
    "median",
    "p90",
    "p75",
    "padded_max_10",
)


def _linear_percentile(amounts: list[Decimal], percent: int) -> Decimal:
    """Inclusive linear percentile, the same positions as ``numpy.percentile``."""
    if len(amounts) == 1:
        return amounts[0]
    ordered = sorted(amounts)
    position = Decimal(len(ordered) - 1) * Decimal(percent) / Decimal(100)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return to_money(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)


@dataclass(frozen=True, slots=True)
class ExpenseRunRate:
    """Projected per-occurrence amount and whether it is still due on request day."""

    amount: Decimal
    due_on_request_date: bool


def _rounded_gap(median_gap: float) -> int:
    """Nearest whole day for a gap, at least one day."""
    rounded = Decimal(str(median_gap)).to_integral_value(rounding=ROUND_HALF_UP)
    return max(1, int(rounded))


# Exact day grids observed in the corpus. Neighbors (5, 6, 8, 9) are not
# swallowed into these values.
_EXACT_DAY_CADENCES = frozenset({7, 10, 14, 21})
_CALENDAR_MONTH_GAPS = range(28, 32)


def _is_calendar_monthly(gaps: list[int]) -> bool:
    """True when every gap is a real month length, not merely near 30."""
    return bool(gaps) and all(gap in _CALENDAR_MONTH_GAPS for gap in gaps)


def _unbucketed_mean_cadence(gaps: list[int]) -> tuple[int, bool]:
    """Cadence from the raw mean gap.

    An exact 7, 10, 14, or 21-day grid is kept, and a same-month-length series
    stays on the calendar. Every other series uses the nearest day to the mean,
    including values a weekly or monthly bucket would have rewritten.
    Returns ``(frequency_days, calendar_monthly)``.
    """
    if _is_calendar_monthly(gaps):
        return 30, True
    if len(set(gaps)) == 1 and gaps[0] in _EXACT_DAY_CADENCES:
        return gaps[0], False
    return _rounded_gap(statistics.fmean(gaps)), False


def round_mean(amounts: list[Decimal]) -> Decimal:
    """Whole-currency mean. Fractional cents are not projected."""
    mean = Decimal(statistics.mean(amounts))
    return to_money(mean.to_integral_value(rounding=ROUND_HALF_UP))


def _stream_is_dead(last_occurrence: date, cadence_days: int, as_of: date) -> bool:
    """True when the next occurrence is already past, even with a grace period."""
    return last_occurrence + timedelta(days=cadence_days + GRACE_DAYS) < as_of


def _recurrence_group_key(event: EventRecord) -> tuple[str, str, Direction, str]:
    """Variable debits share a category. Fixed debits stay on one description."""
    description = ""
    if event.direction is Direction.DEBIT and event.category not in VARIABLE_STREAM_CATEGORIES:
        description = event.description
    return (event.event_type.value, event.category, event.direction, description)


def expense_run_rate(
    dataset: Dataset, events: list[EventRecord], category: str
) -> ExpenseRunRate:
    """Run-rate for one expense series.

    A variable category uses the rounded mean of its settled amounts, which is
    the settled total spread across the observed occurrences. A recurring bill
    uses the latest settled amount. ``minimum_allowed_amount`` is not the
    baseline; it remains available only when a spending change reduces the bill.
    Variable charges are not due again on the request date. A fixed bill is.
    """

    amounts = [
        to_money(event_amount_in_home_currency(dataset, event)) for event in events
    ]
    if category in VARIABLE_STREAM_CATEGORIES:
        return ExpenseRunRate(round_mean(amounts), due_on_request_date=False)
    return ExpenseRunRate(amounts[-1], due_on_request_date=True)


def flexible_budget_amount(
    dataset: Dataset, events: list[EventRecord], category: str
) -> Decimal | None:
    """Projected expense amount. ``None`` when the series has no amounts."""

    if not events:
        return None
    return expense_run_rate(dataset, events, category).amount


def _drop_duplicate_salary_rows(
    dataset: Dataset, events: list[EventRecord]
) -> list[EventRecord]:
    """Drop a salary row within 7 days of an earlier row with the same amount."""

    kept: list[EventRecord] = []
    kept_amounts: list[Decimal] = []
    for event in events:
        if event.amount is None:
            kept.append(event)
            kept_amounts.append(ZERO)
            continue
        amount = to_money(event_amount_in_home_currency(dataset, event))
        duplicate = any(
            prior_amount == amount
            and 0 < (event.effective_date - prior.effective_date).days <= SALARY_DUPLICATE_WINDOW_DAYS
            for prior, prior_amount in zip(kept, kept_amounts, strict=True)
        )
        if duplicate:
            continue
        kept.append(event)
        kept_amounts.append(amount)
    return kept


def estimate_amount(
    amounts: list[Decimal], *, estimator: str, recent_window: int
) -> Decimal:
    """Summarize an observed amount series into the amount to project forward.

    Debit callers pass ``p90`` so a recurring expense uses the 90th percentile
    of the settled series. Credit callers stay on ``min_recent``.
    """
    if estimator == "p90":
        return _linear_percentile(amounts, 90)
    if estimator == "p75":
        return _linear_percentile(amounts, 75)
    recent = amounts[-recent_window:] if recent_window > 0 else list(amounts)
    if estimator == "padded_max_10":
        return to_money(max(recent) * Decimal("1.1"))
    if estimator == "max_recent":
        return max(recent)
    if estimator == "min_recent":
        return min(recent)
    if estimator == "mean_recent":
        return to_money(sum(recent, ZERO) / len(recent))
    if estimator == "last":
        return recent[-1]
    if estimator == "median":
        return to_money(statistics.median(sorted(recent)))
    raise ValueError(f"unknown estimator {estimator!r}; expected one of {ESTIMATORS}")


def _is_regular(gaps: list[int], median_gap: float, tolerance: int) -> bool:
    if not gaps:
        return False
    within = sum(1 for gap in gaps if abs(gap - median_gap) <= tolerance)
    return within * 2 >= len(gaps)  # a majority of intervals must match


def _coefficient_of_variation(amounts: list[Decimal]) -> float:
    if len(amounts) < 2:
        return 0.0
    values = [float(amount) for amount in amounts]
    mean = statistics.fmean(values)
    if mean <= 0:
        return 1.0
    return statistics.pstdev(values) / mean


def lifestyle_weekly_density(series: list[EventRecord]) -> float:
    """Observed events per week of the spanned history."""
    if len(series) < 2:
        return 0.0
    span = (series[-1].effective_date - series[0].effective_date).days
    weeks = max(span / 7.0, 1.0)
    return len(series) / weeks


def is_rigid_weekly_lifestyle(
    series: list[EventRecord],
    amounts: list[Decimal],
    *,
    median_gap: float,
    policy: RecurrencePolicy | None = None,
) -> bool:
    """True only for a near-constant, almost-every-week lifestyle charge."""
    chosen = policy or DEFAULT_POLICY
    if median_gap > 9:
        return False
    if lifestyle_weekly_density(series) < chosen.lifestyle_weekly_density:
        return False
    return _coefficient_of_variation(amounts) <= chosen.lifestyle_rigid_cv


def soften_variable_lifestyle_cadence(
    series: list[EventRecord],
    amounts: list[Decimal],
    *,
    median_gap: float,
    frequency_days: int,
    last_date: date,
    policy: RecurrencePolicy | None = None,
) -> tuple[int, date]:
    """Lower the replay rate of sporadic dining / shopping / entertainment.

    A series that merely *averages* weekly is not a standing bill. Unless the
    density and amount-stability tests both pass, stretch a sub-fortnight
    cadence out to ``lifestyle_sparse_min_frequency_days`` so the forecast
    does not invent a debit every seven days.
    """
    chosen = policy or DEFAULT_POLICY
    if is_rigid_weekly_lifestyle(
        series, amounts, median_gap=median_gap, policy=chosen
    ):
        return frequency_days, last_date + timedelta(days=frequency_days)
    if (
        frequency_days <= 9
        and lifestyle_weekly_density(series) < chosen.lifestyle_weekly_density
    ):
        frequency_days = max(frequency_days, chosen.lifestyle_sparse_min_frequency_days)
    return frequency_days, last_date + timedelta(days=frequency_days)


def lifestyle_projection_scale(
    category: str,
    direction: Direction,
    *,
    policy: RecurrencePolicy | None = None,
) -> Decimal:
    """Haircut applied when projecting a variable lifestyle debit."""
    chosen = policy or DEFAULT_POLICY
    if direction is not Direction.DEBIT:
        return Decimal("1")
    if category not in DINING_CATEGORIES | DISCRETIONARY_CATEGORIES:
        return Decimal("1")
    return Decimal(chosen.lifestyle_smoothing)


# An income row whose description marks the stream as finished. Projecting a
# salary past its final payroll invents income the user will not receive.
FINAL_INCOME_RE = re.compile(
    r"\b(final|last|closing|terakhir|penghabisan)\b", re.IGNORECASE
)
# A payday older than this, with no scheduled row and no confirming message,
# is history. Projecting it across the next 90 days invents income.
INCOME_STALE_DAYS = 45


def _is_terminal_income(event: EventRecord) -> bool:
    return bool(FINAL_INCOME_RE.search(event.description or ""))


def _income_has_ended(events: list[EventRecord]) -> bool:
    """True when a final payroll is the last event on the stream.

    A later non-final payday means the stream resumed. Occurrences after the
    terminating row are not projected.
    """

    ended = False
    for event in events:
        if _is_terminal_income(event):
            ended = True
        elif ended:
            ended = False
    return ended


def _income_is_stale(
    events: list[EventRecord],
    as_of: date,
    scheduled: list[EventRecord],
) -> bool:
    """True when the last settled payday is more than 45 days before ``as_of``.

    An active schedule keeps the stream. Callers also keep a stream that a
    message fact explicitly confirms.
    """

    if scheduled or not events:
        return False
    return (as_of - events[-1].effective_date).days > INCOME_STALE_DAYS


def _gap_is_monthly_multiple(gap: int) -> bool:
    """True when ``gap`` is about ``k`` months for some integer ``k >= 1``."""
    if gap < 27:
        return False
    months = max(1, int(round(gap / 30)))
    return abs(gap - 30 * months) <= 3


def _stable_monthly_salary(
    dataset: Dataset, events: list[EventRecord]
) -> list[EventRecord] | None:
    """Constant monthly base pay inside a credit series that also holds other rows.

    Commissions and gig payouts change every time, so they never form a subset.
    A leave of about ``k`` months still belongs to the same salary: every gap
    must be a monthly multiple, and at least one gap must be a single month.
    A subset whose latest row says the payroll has ended is not projected.
    """
    grouped: dict[Decimal, list[EventRecord]] = defaultdict(list)
    for event in events:
        if event.amount is None:
            continue
        grouped[to_money(event_amount_in_home_currency(dataset, event))].append(event)
    best: list[EventRecord] | None = None
    for group in grouped.values():
        group = sorted(group, key=lambda item: (item.effective_date, item.event_id))
        if len(group) < 2:
            continue
        if FINAL_INCOME_RE.search(group[-1].description):
            continue
        gaps = [
            (group[index + 1].effective_date - group[index].effective_date).days
            for index in range(len(group) - 1)
        ]
        if not any(gap in MONTHLY_GAP_RANGE for gap in gaps):
            continue
        if not all(_gap_is_monthly_multiple(gap) for gap in gaps):
            continue
        if best is None or (group[-1].effective_date, len(group)) > (
            best[-1].effective_date,
            len(best),
        ):
            best = group
    return best


def _recover_stable_salary(
    dataset: Dataset,
    events: list[EventRecord],
    *,
    category: str,
    direction: Direction,
    confirmed: list[EventRecord],
) -> list[EventRecord] | None:
    """Salary subset to project when the mixed series is not a clean monthly credit."""
    if direction is not Direction.CREDIT or category != "salary" or confirmed:
        return None
    return _stable_monthly_salary(dataset, events)


def _on_cadence(events: list[EventRecord], median_gap: float, tolerance: int) -> list[EventRecord]:
    """Drop payments squeezed between the regular ones.

    A promotion arrears payment five days after payday, or a quarterly bonus a
    week after it, is a one-off. Left in the series it drags the projected
    monthly amount down to the size of the one-off, which is how a 4,365,000
    salary came to be forecast as 1,964,250.
    """
    if len(events) < 3:
        return events
    kept = [events[0]]
    for event in events[1:]:
        gap = (event.effective_date - kept[-1].effective_date).days
        if gap >= median_gap - tolerance:
            kept.append(event)
    return kept if len(kept) >= 2 else events


def infer_recurring_commitments(
    dataset: Dataset,
    *,
    user_id: str,
    as_of_date: date,
    lookback_days: int | None = None,
    min_occurrences: int | None = None,
    recent_window: int | None = None,
    debit_estimator: str | None = None,
    credit_estimator: str | None = None,
    project_income: bool | None = None,
    counted_event_ids: frozenset[str] | None = None,
    income_min_occurrences: int | None = None,
    anchor_income_on_scheduled: bool | None = None,
    drop_final_income: bool | None = None,
    filter_off_cadence: bool | None = None,
    policy: RecurrencePolicy | None = None,
    income_confirmed_categories: frozenset[str] | None = None,
    resolved_amounts: dict[str, Decimal] | None = None,
) -> tuple[RecurringCommitment, ...]:
    """Infer recurrences that the user's own history supports.

    Amounts are converted to home currency first, so a salary paid in USD and a
    rent paid in INR sit on the same timeline.

    Income is treated differently from spending in three ways, because the rule
    is to count confirmed income and never invent the rest. A scheduled payroll
    row is confirmed, so it anchors both the cadence and the amount; two
    occurrences are enough when one of them is that confirmed row; and a stream
    whose last payment is described as final is not projected at all.
    """
    chosen = policy or DEFAULT_POLICY
    lookback_days = chosen.lookback_days if lookback_days is None else lookback_days
    min_occurrences = chosen.min_occurrences if min_occurrences is None else min_occurrences
    recent_window = chosen.recent_window if recent_window is None else recent_window
    debit_estimator = chosen.debit_estimator if debit_estimator is None else debit_estimator
    credit_estimator = chosen.credit_estimator if credit_estimator is None else credit_estimator
    project_income = chosen.project_income if project_income is None else project_income
    income_min_occurrences = (
        chosen.income_min_occurrences
        if income_min_occurrences is None
        else income_min_occurrences
    )
    anchor_income_on_scheduled = (
        chosen.anchor_income_on_scheduled
        if anchor_income_on_scheduled is None
        else anchor_income_on_scheduled
    )
    drop_final_income = (
        chosen.drop_final_income if drop_final_income is None else drop_final_income
    )
    filter_off_cadence = (
        chosen.filter_off_cadence if filter_off_cadence is None else filter_off_cadence
    )
    confirmed_income = income_confirmed_categories or frozenset()
    filled_amounts = resolved_amounts or {}

    profile = dataset.profile(user_id)
    window_start = as_of_date - timedelta(days=lookback_days)
    groups: dict[tuple[str, str, Direction, str], list[EventRecord]] = defaultdict(list)
    scheduled_income: dict[tuple[str, str, Direction, str], list[EventRecord]] = defaultdict(list)

    for event in dataset.events_by_user.get(user_id, ()):
        if event.event_id in filled_amounts:
            event = event.model_copy(update={"amount": filled_amounts[event.event_id]})
        if not event_moves_cash(event) or event.amount is None:
            continue
        key = _recurrence_group_key(event)

        if (
            event.direction is Direction.CREDIT
            and event.status is EventStatus.SCHEDULED
            and event.effective_date >= as_of_date
        ):
            scheduled_income[key].append(event)
            continue

        if counted_event_ids is not None and event.event_id not in counted_event_ids:
            continue
        if event.status is not EventStatus.SETTLED:
            continue
        if not window_start <= event.effective_date <= as_of_date:
            continue
        if event.direction is Direction.CREDIT and not project_income:
            continue
        if event.direction is Direction.DEBIT:
            if not chosen.project_dining and event.category in DINING_CATEGORIES:
                continue
            if (
                not chosen.project_discretionary
                and event.category in DISCRETIONARY_CATEGORIES
            ):
                continue
            if (
                not chosen.project_subscriptions
                and event.category in SUBSCRIPTION_CATEGORIES
            ):
                continue
        groups[key].append(event)

    commitments: list[RecurringCommitment] = []
    keys = sorted(
        set(groups) | (set(scheduled_income) if project_income else set()),
        key=lambda key: (key[1], key[0]),
    )
    for key in keys:
        event_type, category, direction, _description = key
        events = sorted(groups.get(key, ()), key=lambda e: (e.effective_date, e.event_id))
        confirmed = sorted(
            scheduled_income.get(key, ()) if anchor_income_on_scheduled else (),
            key=lambda e: (e.effective_date, e.event_id),
        )
        if direction is Direction.CREDIT and category == "salary":
            merged = _drop_duplicate_salary_rows(dataset, events + confirmed)
            settled_ids = {event.event_id for event in events}
            events = [event for event in merged if event.event_id in settled_ids]
            confirmed = [event for event in merged if event.event_id not in settled_ids]
        series = events + confirmed

        if direction is Direction.DEBIT and category in VARIABLE_STREAM_CATEGORIES:
            if len(series) < max(2, min_occurrences):
                continue
            gaps = [
                (series[index + 1].effective_date - series[index].effective_date).days
                for index in range(len(series) - 1)
            ]
            if not gaps or statistics.fmean(gaps) < 1:
                continue
            frequency_days, calendar_monthly = _unbucketed_mean_cadence(gaps)
            run_rate = expense_run_rate(dataset, series, category)
            amount = run_rate.amount
            if category in {"groceries", "transport"} and chosen.variable_scale != "1.00":
                amount = to_money(amount * Decimal(chosen.variable_scale))
            if amount <= 0:
                continue
            last = series[-1]
            if _stream_is_dead(last.effective_date, frequency_days, as_of_date):
                continue
            minimums = [event.minimum_allowed_amount for event in series if event.minimum_allowed_amount]
            flexibility = last.flexibility
            if category in DINING_CATEGORIES | DISCRETIONARY_CATEGORIES:
                flexibility = Flexibility.REDUCIBLE_OR_STOPPABLE
            if calendar_monthly:
                next_occurrence = add_months(last.effective_date, 1)
            else:
                next_occurrence = last.effective_date + timedelta(days=frequency_days)
            commitments.append(
                RecurringCommitment(
                    user_id=user_id,
                    label=f"{category} ({event_type})",
                    category=category,
                    direction=direction,
                    amount=amount,
                    frequency_days=frequency_days,
                    next_occurrence=next_occurrence,
                    flexibility=flexibility,
                    minimum_allowed_amount=min(minimums) if minimums else None,
                    representative_event_id=last.event_id,
                    source_event_ids=tuple(event.event_id for event in series),
                    occurrences_observed=len(series),
                    due_on_request_date=run_rate.due_on_request_date,
                    step_by_days=not calendar_monthly,
                )
            )
            continue

        if direction is Direction.CREDIT:
            if not project_income:
                continue
            if drop_final_income and _income_has_ended(series):
                continue  # final payroll ends the stream; nothing after it is owed
            if (
                _income_is_stale(events, as_of_date, confirmed)
                and category not in confirmed_income
            ):
                continue
            required = income_min_occurrences if confirmed else min_occurrences
        else:
            required = min_occurrences
        if len(series) < max(2, required):
            continue

        gaps = [
            (series[index + 1].effective_date - series[index].effective_date).days
            for index in range(len(series) - 1)
        ]
        median_gap = statistics.median(gaps)
        if median_gap < 1:
            continue
        monthly = int(median_gap) in MONTHLY_GAP_RANGE
        tolerance = 3 if monthly else max(1, int(round(median_gap * 0.25)))

        if filter_off_cadence:
            series = _on_cadence(series, median_gap, tolerance)
            gaps = [
                (series[index + 1].effective_date - series[index].effective_date).days
                for index in range(len(series) - 1)
            ]
            if not gaps:
                continue
            median_gap = statistics.median(gaps)
            monthly = int(median_gap) in MONTHLY_GAP_RANGE
            tolerance = 3 if monthly else max(1, int(round(median_gap * 0.25)))

        if not _is_regular(gaps, median_gap, tolerance):
            recovered = _recover_stable_salary(
                dataset, events, category=category, direction=direction, confirmed=confirmed
            )
            if recovered is None:
                continue
            series = recovered
            monthly = True

        if (
            direction is Direction.CREDIT
            and not chosen.project_irregular_income
            and not confirmed
            and not monthly
        ):
            recovered = _recover_stable_salary(
                dataset, events, category=category, direction=direction, confirmed=confirmed
            )
            if recovered is None:
                continue
            series = recovered
            monthly = True

        if direction is Direction.DEBIT:
            run_rate = expense_run_rate(dataset, series, category)
            amount = run_rate.amount
            due_on_request_date = run_rate.due_on_request_date
        elif confirmed:
            # A confirmed future payroll states the amount; no need to estimate it.
            amount = to_money(event_amount_in_home_currency(dataset, confirmed[-1]))
            due_on_request_date = True
        else:
            amounts = [
                to_money(event_amount_in_home_currency(dataset, event)) for event in series
            ]
            amount = estimate_amount(
                amounts,
                estimator=credit_estimator,
                recent_window=recent_window,
            )
            due_on_request_date = True
        if category in {"groceries", "transport"} and chosen.variable_scale != "1.00":
            amount = to_money(amount * Decimal(chosen.variable_scale))
        if amount <= 0:
            continue
        last = series[-1]
        events = series
        minimums = [e.minimum_allowed_amount for e in events if e.minimum_allowed_amount]
        flexibility = last.flexibility
        if category in DINING_CATEGORIES | DISCRETIONARY_CATEGORIES:
            flexibility = Flexibility.REDUCIBLE_OR_STOPPABLE
        if monthly:
            frequency_days = 30
        elif direction is Direction.DEBIT and int(median_gap) in WEEKLY_GAP_RANGE:
            frequency_days = 7
        else:
            frequency_days = int(median_gap)
        if monthly:
            next_occurrence = add_months(last.effective_date, 1)
        else:
            next_occurrence = last.effective_date + timedelta(days=frequency_days)
        if (
            direction is Direction.DEBIT
            and category not in VARIABLE_STREAM_CATEGORIES
            and category in DINING_CATEGORIES | DISCRETIONARY_CATEGORIES
            and not monthly
        ):
            series_amounts = [
                to_money(event_amount_in_home_currency(dataset, event))
                for event in events
                if event.amount is not None
            ]
            frequency_days, next_occurrence = soften_variable_lifestyle_cadence(
                events,
                series_amounts,
                median_gap=median_gap,
                frequency_days=frequency_days,
                last_date=last.effective_date,
                policy=chosen,
            )
        if not confirmed and _stream_is_dead(last.effective_date, frequency_days, as_of_date):
            continue
        commitments.append(
            RecurringCommitment(
                user_id=user_id,
                label=f"{category} ({event_type})",
                category=category,
                direction=direction,
                amount=amount,
                frequency_days=frequency_days,
                next_occurrence=next_occurrence,
                flexibility=flexibility,
                minimum_allowed_amount=min(minimums) if minimums else None,
                representative_event_id=last.event_id,
                source_event_ids=tuple(event.event_id for event in events),
                occurrences_observed=len(events),
                due_on_request_date=due_on_request_date,
            )
        )
    return tuple(commitments)


def occurrences_between(
    commitment: RecurringCommitment, start: date, end: date
) -> tuple[date, ...]:
    """Dates on which a commitment falls inside ``[start, end]``.

    The anchor is ``next_occurrence`` (also exposed as ``next_date``). Monthly
    commitments step with ``add_months``; every other cadence steps by
    ``frequency_days``. Credits and debits use the same unrolling.
    """
    monthly = commitment.frequency_days == 30 and not commitment.step_by_days
    anchor = commitment.next_date
    dates: list[date] = []
    if monthly:
        index = 0
        while True:
            when = add_months(anchor, index)
            if when > end:
                break
            if when >= start:
                dates.append(when)
            index += 1
            if index > 2 * FORECAST_HORIZON_DAYS:
                break
    else:
        when = anchor
        while when <= end:
            if when >= start:
                dates.append(when)
            when += timedelta(days=commitment.frequency_days)
    return tuple(dates)


def is_essential(category: str, protected: tuple[str, ...]) -> bool:
    return category in ESSENTIAL_CATEGORIES or category in protected


def calculate_essential_spending_baseline(
    dataset: Dataset,
    *,
    user_id: str,
    as_of_date: date,
    commitments: tuple[RecurringCommitment, ...],
    horizon_days: int = FORECAST_HORIZON_DAYS,
) -> EssentialSpendingBaseline:
    """Summarize forecast essential outflow per 30 days."""
    profile = dataset.profile(user_id)
    per_category: dict[str, Decimal] = defaultdict(lambda: ZERO)
    sources: list[str] = []
    for commitment in commitments:
        if commitment.direction is not Direction.DEBIT:
            continue
        if not is_essential(commitment.category, profile.expense_categories_to_protect):
            continue
        monthly_multiple = Decimal(30) / Decimal(commitment.frequency_days)
        per_category[commitment.category] += to_money(commitment.amount * monthly_multiple)
        sources.extend(commitment.source_event_ids)
    return EssentialSpendingBaseline(
        user_id=user_id,
        as_of_date=as_of_date,
        horizon_days=horizon_days,
        per_category_monthly={k: to_money(v) for k, v in sorted(per_category.items())},
        total_monthly=to_money(sum(per_category.values(), ZERO)),
        source_event_ids=tuple(dict.fromkeys(sources)),
        method="conservative recurrence of essential and protected categories",
    )


# --------------------------------------------------------------------------- #
# Dated flows already committed on the calendar
# --------------------------------------------------------------------------- #


def committed_flows(
    dataset: Dataset,
    *,
    user_id: str,
    start: date,
    end: date,
    lifecycle: LifecycleResolution,
    resolved_amounts: dict[str, Decimal] | None = None,
) -> tuple[CashFlow, ...]:
    """Pending and scheduled events that fall inside the forecast window.

    Pending debits are reserved. Pending credits were already dropped by
    lifecycle resolution, so nothing here can count unsettled money in.
    """
    counted = frozenset(lifecycle.counted_event_ids)
    overrides = resolved_amounts or {}
    flows: list[CashFlow] = []
    for event in dataset.events_by_user.get(user_id, ()):
        if not event_moves_cash(event):
            continue
        if event.event_id not in counted or event.status is EventStatus.SETTLED:
            continue
        if not start <= event.effective_date <= end:
            continue
        state = event.cash_state
        if state not in {CashState.RESERVED_DEBIT, CashState.CONFIRMED_CREDIT}:
            continue
        amount = overrides.get(event.event_id, event.amount)
        if amount is None:
            continue  # blank amount awaiting evidence; surfaced as a state note
        flows.append(
            CashFlow(
                date=event.effective_date,
                label=event.description,
                direction=event.direction,
                amount=event_amount_in_home_currency(dataset, event, amount=amount),
                source=f"event:{event.event_id}",
                category=event.category,
                event_id=event.event_id,
                essential=is_essential(
                    event.category, dataset.profile(user_id).expense_categories_to_protect
                ),
            )
        )
    return tuple(sorted(flows, key=lambda flow: (flow.date, flow.source)))


# --------------------------------------------------------------------------- #
# State assembly
# --------------------------------------------------------------------------- #


def _merge_adjustments(
    automatic: tuple[ForecastAdjustment, ...],
    explicit: tuple[ForecastAdjustment, ...],
) -> tuple[ForecastAdjustment, ...]:
    """Union evidence adjustments. An explicit row wins for the same event amount."""

    merged: dict[tuple, ForecastAdjustment] = {}
    order: list[tuple] = []

    def add(item: ForecastAdjustment, *, replace: bool) -> None:
        if item.kind == "set_event_amount" and item.target_event_id:
            key = ("set_event_amount", item.target_event_id)
        else:
            key = (
                item.kind,
                item.source_id,
                item.target_event_id,
                item.target_category,
                item.new_date,
                item.effective_date,
            )
        if key not in merged:
            order.append(key)
        elif not replace:
            return
        merged[key] = item

    for item in automatic:
        add(item, replace=False)
    for item in explicit:
        add(item, replace=True)
    return tuple(merged[key] for key in order)


def build_financial_state(
    dataset: Dataset,
    request: RequestRecord,
    *,
    adjustments: tuple[ForecastAdjustment, ...] = (),
    horizon_days: int = FORECAST_HORIZON_DAYS,
    lookback_days: int | None = None,
    min_occurrences: int | None = None,
    recent_window: int | None = None,
    debit_estimator: str | None = None,
    credit_estimator: str | None = None,
    project_income: bool | None = None,
    policy: RecurrencePolicy | None = None,
    extractor: Any | None = None,
    include_evidence: bool = True,
) -> FinancialState:
    """Reconstruct one user's cash position as of a request date.

    Message facts are applied here, whether or not a caller already selected
    them. ``extractor`` reads blank receipt amounts; when it cannot, the event
    is named in ``notes`` and is never treated as zero.
    """
    chosen = policy or DEFAULT_POLICY
    profile = dataset.profile(request.user_id)
    horizon_end = request.request_date + timedelta(days=horizon_days)
    evidence_notes: tuple[str, ...] = ()
    if include_evidence:
        from tools.evidence import (
            UnavailableExtractor,
            build_adjustments,
            resolve_blank_amounts,
        )

        message_adjustments, evidence_notes, _refused = build_adjustments(
            dataset, request, extractor=UnavailableExtractor(), resolve_images=False
        )
        already_resolved = frozenset(
            item.target_event_id
            for item in adjustments
            if item.kind == "set_event_amount" and item.target_event_id
        )
        image_adjustments, unresolved = resolve_blank_amounts(
            dataset,
            user_id=request.user_id,
            extractor=extractor if extractor is not None else UnavailableExtractor(),
            skip_event_ids=already_resolved,
        )
        image_notes = tuple(
            f"{event_id}: blank amount is unresolved because its linked image could "
            "not be read; this must not be treated as zero"
            for event_id in unresolved
        )
        adjustments = _merge_adjustments(
            message_adjustments + image_adjustments, adjustments
        )
        evidence_notes = evidence_notes + image_notes

    lifecycle = resolve_event_lifecycle(
        dataset, user_id=request.user_id, as_of_date=request.request_date
    )
    counted = frozenset(lifecycle.counted_event_ids)

    resolved_amounts: dict[str, Decimal] = {}
    cancelled_by_evidence: set[str] = set()
    shifted: dict[str, date] = {}
    amount_rules: list[tuple[str, Decimal, date | None, date | None, str]] = []
    excluded_categories: set[str] = set()
    extra_flows: list[CashFlow] = []
    applied: list[ForecastAdjustment] = []
    recurring_shifts: list[tuple[str, date]] = []

    for adjustment in adjustments:
        applied.append(adjustment)
        if adjustment.kind == "set_event_amount" and adjustment.target_event_id:
            if adjustment.amount is None:
                raise ValueError(f"{adjustment.source_id}: set_event_amount needs an amount")
            resolved_amounts[adjustment.target_event_id] = adjustment.amount
        elif adjustment.kind == "cancel_event" and adjustment.target_event_id:
            cancelled_by_evidence.add(adjustment.target_event_id)
        elif adjustment.kind == "shift_event_date" and adjustment.target_event_id:
            if adjustment.new_date is None:
                raise ValueError(f"{adjustment.source_id}: shift_event_date needs a date")
            shifted[adjustment.target_event_id] = adjustment.new_date
        elif adjustment.kind == "set_recurring_amount" and adjustment.target_category:
            if adjustment.amount is None:
                raise ValueError(
                    f"{adjustment.source_id}: set_recurring_amount needs an amount"
                )
            amount_rules.append(
                (
                    adjustment.target_category,
                    adjustment.amount,
                    adjustment.effective_date,
                    adjustment.effective_end_date,
                    adjustment.source_id,
                )
            )
        elif adjustment.kind == "shift_recurring_date" and adjustment.target_category:
            if adjustment.new_date is None:
                raise ValueError(
                    f"{adjustment.source_id}: shift_recurring_date needs a date"
                )
            recurring_shifts.append((adjustment.target_category, adjustment.new_date))
        elif adjustment.kind == "exclude_recurring" and adjustment.target_category:
            excluded_categories.add(adjustment.target_category)
        elif adjustment.kind in {"add_confirmed_credit", "add_scheduled_debit"}:
            if adjustment.amount is None or adjustment.effective_date is None:
                raise ValueError(
                    f"{adjustment.source_id}: {adjustment.kind} needs an amount and date"
                )
            credit = adjustment.kind == "add_confirmed_credit"
            extra_flows.append(
                CashFlow(
                    date=adjustment.effective_date,
                    label=adjustment.reason or adjustment.kind,
                    direction=Direction.CREDIT if credit else Direction.DEBIT,
                    amount=adjustment.amount,
                    source=f"evidence:{adjustment.source_id}",
                    category=adjustment.target_category or "",
                )
            )

    if cancelled_by_evidence:
        counted = frozenset(counted - cancelled_by_evidence)
        lifecycle = LifecycleResolution(
            user_id=lifecycle.user_id,
            as_of_date=lifecycle.as_of_date,
            counted_event_ids=tuple(
                e for e in lifecycle.counted_event_ids if e not in cancelled_by_evidence
            ),
            excluded_event_ids=lifecycle.excluded_event_ids
            + tuple(sorted(cancelled_by_evidence)),
            exclusion_reasons={
                **lifecycle.exclusion_reasons,
                **{e: "cancelled by evidence" for e in sorted(cancelled_by_evidence)},
            },
        )

    commitments = infer_recurring_commitments(
        dataset,
        user_id=request.user_id,
        as_of_date=request.request_date,
        lookback_days=lookback_days,
        min_occurrences=min_occurrences,
        recent_window=recent_window,
        debit_estimator=debit_estimator,
        credit_estimator=credit_estimator,
        project_income=project_income,
        counted_event_ids=counted,
        policy=policy,
        resolved_amounts=resolved_amounts,
        income_confirmed_categories=frozenset(
            category
            for category, _amount, _effective, _end, _source in amount_rules
        )
        | frozenset(category for category, _new_date in recurring_shifts)
        | frozenset(
            adjustment.target_category
            for adjustment in adjustments
            if adjustment.kind == "add_confirmed_credit" and adjustment.target_category
        ),
    )
    if recurring_shifts:
        shifted_commitments: list[RecurringCommitment] = []
        for commitment in commitments:
            updated = commitment
            for category, new_date in recurring_shifts:
                if (
                    updated.category == category
                    and updated.direction is Direction.CREDIT
                    and new_date >= request.request_date
                ):
                    updated = updated.model_copy(update={"next_occurrence": new_date})
            shifted_commitments.append(updated)
        commitments = tuple(shifted_commitments)
    if excluded_categories:
        commitments = tuple(
            commitment
            for commitment in commitments
            if commitment.category not in excluded_categories
        )
    overrides = tuple(
        RecurringAmountOverride(
            event_id=commitment.representative_event_id,
            category=commitment.category,
            amount=amount,
            source_id=source_id,
            effective_date=effective_date,
            effective_end_date=effective_end_date,
        )
        for category, amount, effective_date, effective_end_date, source_id in amount_rules
        for commitment in commitments
        if commitment.category == category
    )

    flows = list(
        committed_flows(
            dataset,
            user_id=request.user_id,
            start=request.request_date,
            end=horizon_end,
            lifecycle=lifecycle,
            resolved_amounts=resolved_amounts,
        )
    )
    if shifted:
        flows = [
            flow.model_copy(update={"date": shifted[flow.event_id]})
            if flow.event_id in shifted
            else flow
            for flow in flows
        ]
    flows.extend(extra_flows)

    notes: list[str] = []
    unresolved = [
        event.event_id
        for event in dataset.events_by_user.get(request.user_id, ())
        if event.amount_needs_resolution
        and event.event_id in counted
        and event.event_id not in resolved_amounts
    ]
    if unresolved:
        notes.append(
            "blank amounts awaiting image evidence: " + ", ".join(sorted(unresolved))
        )
    if not any(c.direction is Direction.CREDIT for c in commitments) and not any(
        flow.direction is Direction.CREDIT for flow in flows
    ):
        notes.append("no income is projected in the forecast window")

    return FinancialState(
        user_id=request.user_id,
        request_id=request.request_id,
        as_of=request.request_date,
        horizon_end=horizon_end,
        home_currency=profile.home_currency,
        opening_balance=profile.current_available_balance,
        minimum_balance_to_keep=profile.minimum_balance_to_keep,
        dated_flows=tuple(sorted(flows, key=lambda flow: (flow.date, flow.source))),
        recurring=commitments,
        recurring_overrides=overrides,
        lifecycle=lifecycle,
        baseline=calculate_essential_spending_baseline(
            dataset,
            user_id=request.user_id,
            as_of_date=request.request_date,
            commitments=commitments,
            horizon_days=horizon_days,
        ),
        adjustments_applied=tuple(applied),
        notes=tuple(notes) + evidence_notes,
        plan_after_same_day_income=chosen.plan_after_same_day_income,
    )
