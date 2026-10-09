"""Rank sample amount errors against each user's monthly debit scale.

    .venv/bin/python code/evaluation/high_variance_debug.py

The prediction file defaults to the newest CSV under
``analysis/reports/predictions/``.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from domain import Direction, EventStatus, to_money  # noqa: E402
from tools.data import load_dataset  # noqa: E402

PREDICTION_DIR = ROOT / "analysis" / "reports" / "predictions"
HUNDRED = Decimal("100")
ZERO = Decimal("0")


@dataclass(frozen=True, slots=True)
class VarianceRow:
    request_id: str
    user_id: str
    predicted: Decimal
    expected: Decimal
    absolute_error: Decimal
    monthly_outflow: Decimal
    relative_percent: Decimal


def latest_prediction_csv() -> Path:
    candidates = sorted(PREDICTION_DIR.glob("*.csv"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"no prediction CSV in {PREDICTION_DIR}")
    return candidates[-1]


def load_predictions(path: Path) -> dict[str, Decimal]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["request_id"]: to_money(row["amount_safe_to_pay"]) for row in rows}


def monthly_outflow(dataset, user_id: str, as_of: date) -> Decimal:
    """Mean settled-debit total per calendar month, in home currency.

    Only months that contain at least one settled debit on or before
    ``as_of`` are included. Failed, cancelled, and unrealized rows are omitted.
    """

    totals: dict[tuple[int, int], Decimal] = {}
    for event in dataset.events_by_user.get(user_id, ()):
        if event.direction is not Direction.DEBIT:
            continue
        if event.status is not EventStatus.SETTLED or event.amount is None:
            continue
        if event.effective_date > as_of:
            continue
        amount = event.home_amount if event.home_amount is not None else event.amount
        key = (event.effective_date.year, event.effective_date.month)
        totals[key] = totals.get(key, ZERO) + amount
    if not totals:
        return ZERO
    return to_money(sum(totals.values(), ZERO) / Decimal(len(totals)))


def build_rows(dataset, predictions: dict[str, Decimal]) -> list[VarianceRow]:
    rows: list[VarianceRow] = []
    for request in dataset.sample_requests.values():
        expected = to_money(request_label_amount(dataset, request.request_id))
        predicted = predictions[request.request_id]
        error = abs(predicted - expected)
        scale = monthly_outflow(dataset, request.user_id, request.request_date)
        if scale == ZERO:
            relative = Decimal("Infinity")
        else:
            relative = (error / scale) * HUNDRED
        rows.append(
            VarianceRow(
                request_id=request.request_id,
                user_id=request.user_id,
                predicted=predicted,
                expected=expected,
                absolute_error=error,
                monthly_outflow=scale,
                relative_percent=relative,
            )
        )
    rows.sort(key=lambda row: (row.relative_percent, row.absolute_error), reverse=True)
    return rows


def request_label_amount(dataset, request_id: str) -> str:
    path = dataset.paths.csv("sample_requests.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["request_id"] == request_id:
                return row["amount_safe_to_pay"]
    raise KeyError(request_id)


def main() -> None:
    prediction_path = latest_prediction_csv()
    dataset = load_dataset(ROOT / "dataset")
    predictions = load_predictions(prediction_path)
    ranked = build_rows(dataset, predictions)
    print(f"predictions: {prediction_path.relative_to(ROOT)}")
    print(f"samples: {len(ranked)}")
    print("top 5 by |error| / average monthly settled debit outflow")
    for rank, row in enumerate(ranked[:5], start=1):
        profile = dataset.profile(row.user_id)
        print(
            f"{rank}. {row.request_id} {row.user_id} "
            f"home={profile.home_currency.value}"
        )
        print(f"   predicted={row.predicted} expected={row.expected}")
        print(f"   monthly_outflow={row.monthly_outflow} {profile.home_currency.value}")
        print(
            f"   absolute_error={row.absolute_error} "
            f"relative_variance={row.relative_percent:.2f}%"
        )


if __name__ == "__main__":
    main()
