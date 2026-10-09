"""Currency conversion against the fixed, dated exchange-rate table.

Rates are directional and dated. A foreign-currency cash event is converted
with the rate for its settlement date, or its event date when settlement is
blank. The lookup tries the exact pair, then an exact-date cross rate, then
the nearest earlier direct rate, then a cross rate from earlier legs. A pair
is never inverted, and a missing path raises ``MissingRateError`` instead of
defaulting to 1:1 or 0.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from domain import (  # noqa: E402
    ConvertedAmount,
    Currency,
    EventRecord,
    ExchangeRateRecord,
    ProfileRecord,
    to_money,
)
from tools.data import Dataset  # noqa: E402

RateTable = Mapping[tuple[date, Currency, Currency], ExchangeRateRecord]
_PIVOTS = (Currency.USD, Currency.EUR, Currency.INR, Currency.IDR, Currency.ZAR)


class MissingRateError(LookupError):
    """Raised when the dataset has no rate for a required conversion."""


@dataclass(frozen=True, slots=True)
class RateQuote:
    """A directional rate that was published, or the product of two published legs."""

    rate: Decimal
    rate_date: date
    method: str


def _direct(
    rates: RateTable, when: date, source: Currency, target: Currency
) -> ExchangeRateRecord | None:
    return rates.get((when, source, target))


def _nearest_earlier(
    rates: RateTable, when: date, source: Currency, target: Currency
) -> ExchangeRateRecord | None:
    best: ExchangeRateRecord | None = None
    for (rate_date, row_source, row_target), record in rates.items():
        if row_source != source or row_target != target or rate_date > when:
            continue
        if best is None or rate_date > best.rate_date:
            best = record
    return best


def _pivots(rates: RateTable) -> tuple[Currency, ...]:
    seen: set[Currency] = set()
    for _rate_date, source, target in rates:
        seen.add(source)
        seen.add(target)
    ordered = [pivot for pivot in _PIVOTS if pivot in seen]
    ordered.extend(sorted((currency for currency in seen if currency not in ordered), key=str))
    return tuple(ordered)


def _cross_rate(
    rates: RateTable,
    when: date,
    source: Currency,
    target: Currency,
    *,
    exact_only: bool,
) -> RateQuote | None:
    for pivot in _pivots(rates):
        if pivot in {source, target}:
            continue
        if exact_only:
            first = _direct(rates, when, source, pivot)
            second = _direct(rates, when, pivot, target)
        else:
            first = _nearest_earlier(rates, when, source, pivot)
            second = _nearest_earlier(rates, when, pivot, target)
        if first is None or second is None:
            continue
        product = first.rate * second.rate
        if product <= 0:
            raise MissingRateError(
                f"{source}->{target} cross rate via {pivot} is not positive; "
                "refusing to default to 0"
            )
        return RateQuote(
            rate=product,
            rate_date=min(first.rate_date, second.rate_date),
            method="cross",
        )
    return None


def lookup_rate(
    rates: RateTable,
    *,
    when: date,
    source: Currency,
    target: Currency,
) -> RateQuote:
    """Resolve one directional rate. Never invents 1:1, 0, or an inverse."""

    if source == target:
        return RateQuote(rate=Decimal(1), rate_date=when, method="identity")
    direct = _direct(rates, when, source, target)
    if direct is not None:
        if direct.rate <= 0:
            raise MissingRateError(
                f"{source}->{target} rate on {when.isoformat()} is not positive"
            )
        return RateQuote(rate=direct.rate, rate_date=direct.rate_date, method="exact")
    crossed = _cross_rate(rates, when, source, target, exact_only=True)
    if crossed is not None:
        return crossed
    earlier = _nearest_earlier(rates, when, source, target)
    if earlier is not None:
        if earlier.rate <= 0:
            raise MissingRateError(
                f"{source}->{target} rate on {earlier.rate_date.isoformat()} is not positive"
            )
        return RateQuote(
            rate=earlier.rate, rate_date=earlier.rate_date, method="nearest_earlier"
        )
    crossed = _cross_rate(rates, when, source, target, exact_only=False)
    if crossed is not None:
        return crossed
    raise MissingRateError(
        f"no {source}->{target} rate on or before {when.isoformat()}; "
        "refusing to default to 1:1 or 0"
    )


def convert_currency(
    dataset: Dataset,
    *,
    amount: Decimal | str,
    from_currency: Currency | str,
    to_currency: Currency | str,
    rate_date: date | str,
) -> ConvertedAmount:
    """Convert one amount using the dated, directional rate for ``rate_date``."""
    source = Currency(from_currency)
    target = Currency(to_currency)
    when = date.fromisoformat(rate_date) if isinstance(rate_date, str) else rate_date
    value = to_money(amount)
    quote = lookup_rate(
        dataset.exchange_rates, when=when, source=source, target=target
    )
    return ConvertedAmount(
        original_amount=value,
        converted_amount=to_money(value * quote.rate),
        from_currency=source,
        to_currency=target,
        rate=quote.rate,
        rate_date=quote.rate_date,
    )


def stamp_home_amounts(
    events: list[EventRecord],
    profiles: Mapping[str, ProfileRecord],
    rates: RateTable,
) -> list[EventRecord]:
    """Attach each cash event's home-currency amount before any forecast runs."""

    stamped: list[EventRecord] = []
    for event in events:
        if not event.is_cash or event.amount is None:
            stamped.append(event)
            continue
        home = profiles[event.user_id].home_currency
        when = event.settlement_date or event.event_date
        if event.currency == home:
            home_amount = event.amount
        else:
            quote = lookup_rate(rates, when=when, source=event.currency, target=home)
            home_amount = to_money(event.amount * quote.rate)
        stamped.append(event.model_copy(update={"home_amount": home_amount}))
    return stamped


def event_amount_in_home_currency(
    dataset: Dataset,
    event: EventRecord,
    *,
    amount: Decimal | None = None,
    home_currency: Currency | None = None,
) -> Decimal:
    """Return an event's cash amount in the user's home currency.

    ``amount`` overrides the row's own value, which is how an amount recovered
    from image evidence is converted.
    """
    profile_home = dataset.profile(event.user_id).home_currency
    target = home_currency or profile_home
    if (
        amount is None
        and event.home_amount is not None
        and target == profile_home
    ):
        return event.home_amount
    resolved = event.amount if amount is None else to_money(amount)
    if resolved is None:
        raise ValueError(
            f"{event.event_id}: amount is blank and must be resolved from evidence "
            "before conversion; a blank amount is never zero"
        )
    if event.currency == target:
        return resolved
    when = event.settlement_date or event.event_date
    return convert_currency(
        dataset,
        amount=resolved,
        from_currency=event.currency,
        to_currency=target,
        rate_date=when,
    ).converted_amount
