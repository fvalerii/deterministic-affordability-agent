"""Trough MAPE and median percentage error on the 25 labeled samples.

amount_safe_to_pay is headroom after the minimum balance is removed, so a small
trough miss becomes a large percentage on that column. This script puts the
minimum back and scores the trough itself.

    PYTHONPATH=code .venv/bin/python code/evaluation/trough_error.py

true_trough = label amount_safe_to_pay + minimum_balance_to_keep
predicted_trough = predicted amount_safe_to_pay + minimum_balance_to_keep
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

from domain import to_money  # noqa: E402
from evaluation.evaluate import load_labels  # noqa: E402
from tools.data import load_dataset  # noqa: E402
from tools.forecast import build_simulation_state, calculate_safe_amount_today  # noqa: E402
from tools.vision import ImageAmountExtractor  # noqa: E402

HUNDRED = Decimal("100")
ZERO = Decimal("0")


def percentage_error(predicted: Decimal, actual: Decimal) -> Decimal:
    """Absolute percentage error as a percent. ``actual`` must be non-zero."""
    if actual == ZERO:
        raise ZeroDivisionError("true trough is zero")
    return abs(predicted - actual) / actual * HUNDRED


def main() -> None:
    dataset = load_dataset()
    labels = load_labels(ROOT / "dataset" / "sample_requests.csv")
    extractor = ImageAmountExtractor(
        cache_path=ROOT / "code" / "evaluation" / "vision_receipt_cache.json"
    )

    rows: list[dict[str, Decimal | str]] = []
    for label in labels:
        request = dataset.sample_requests[label["request_id"]]
        profile = dataset.profile(request.user_id)
        minimum = profile.minimum_balance_to_keep
        state = build_simulation_state(dataset, request, extractor=extractor)
        predicted_safe = calculate_safe_amount_today(state, request).amount_safe_to_pay
        label_safe = to_money(label["amount_safe_to_pay"])
        true_trough = to_money(label_safe + minimum)
        predicted_trough = to_money(predicted_safe + minimum)
        absolute_error = abs(predicted_trough - true_trough)
        rows.append(
            {
                "request_id": request.request_id,
                "currency": str(profile.home_currency),
                "label_safe": label_safe,
                "predicted_safe": predicted_safe,
                "minimum": minimum,
                "true_trough": true_trough,
                "predicted_trough": predicted_trough,
                "absolute_error": absolute_error,
                "pct": percentage_error(predicted_trough, true_trough),
            }
        )

    errors = [row["pct"] for row in rows]
    absolute_errors = [row["absolute_error"] for row in rows]
    mape = sum(errors, ZERO) / Decimal(len(errors))
    median_pct = statistics.median(errors)
    median_abs = statistics.median(absolute_errors)
    rows.sort(key=lambda row: (row["pct"], row["absolute_error"]), reverse=True)

    print(f"samples: {len(rows)}")
    print(f"MAPE: {mape:.4f}%")
    print(f"median percentage error: {median_pct:.4f}%")
    print(f"median absolute trough error: {median_abs}")
    print()
    print(
        "request_id currency pct_error abs_error true_trough predicted_trough "
        "label_safe predicted_safe"
    )
    for row in rows:
        print(
            f"{row['request_id']} {row['currency']} {row['pct']:.4f}% "
            f"{row['absolute_error']} {row['true_trough']} {row['predicted_trough']} "
            f"{row['label_safe']} {row['predicted_safe']}"
        )


if __name__ == "__main__":
    main()
