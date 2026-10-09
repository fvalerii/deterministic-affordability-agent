"""Sweep debit estimators against two labeled safe amounts.

    .venv/bin/python code/evaluation/brute_force.py

Prints calculate_safe_amount_today for request_14 and request_24 under every
debit estimator and recent window. The targets are the sample labels 597.74
and 13420.
"""

from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from tools.data import load_dataset  # noqa: E402
from tools.evidence import UnavailableExtractor, build_adjustments  # noqa: E402
from tools.forecast import calculate_safe_amount_today  # noqa: E402
from tools.ledger import ESTIMATORS, RecurrencePolicy, build_financial_state  # noqa: E402
from domain import format_amount_field  # noqa: E402

DEBIT_ESTIMATORS = (
    "max_recent",
    "min_recent",
    "mean_recent",
    "last",
    "median",
    "p90",
    "p75",
    "padded_max_10",
)
WINDOWS = (3, 6, 12)
TARGETS = {
    "request_14": Decimal("597.74"),
    "request_24": Decimal("13420"),
}


def safe_amount(dataset, request, estimator: str, recent_window: int) -> str:
    adjustments, _, _ = build_adjustments(
        dataset, request, extractor=UnavailableExtractor()
    )
    policy = RecurrencePolicy(
        debit_estimator=estimator,
        variable_debit_estimator=estimator,
        recent_window=recent_window,
    )
    state = build_financial_state(
        dataset, request, adjustments=adjustments, policy=policy
    )
    safe = calculate_safe_amount_today(state, request)
    return format_amount_field(safe.amount_safe_to_pay)


def main() -> None:
    unknown = [name for name in DEBIT_ESTIMATORS if name not in ESTIMATORS]
    if unknown:
        raise SystemExit(f"estimators missing from ESTIMATORS: {unknown}")
    dataset = load_dataset(ROOT / "dataset")
    requests = {rid: dataset.sample_requests[rid] for rid in TARGETS}
    print("baseline lifestyle haircut: off")
    print(f"{'estimator':<14} {'window':>6} {'request_14':>12} {'request_24':>12} match")
    hits = []
    for estimator in DEBIT_ESTIMATORS:
        for window in WINDOWS:
            amounts = {
                rid: safe_amount(dataset, request, estimator, window)
                for rid, request in requests.items()
            }
            matched = [
                rid
                for rid, target in TARGETS.items()
                if Decimal(amounts[rid]) == target
            ]
            flag = ",".join(matched) if matched else "-"
            if len(matched) == len(TARGETS):
                hits.append((estimator, window))
            print(
                f"{estimator:<14} {window:>6} {amounts['request_14']:>12} "
                f"{amounts['request_24']:>12} {flag}"
            )
    if hits:
        print("exact on both:", ", ".join(f"{name} window={window}" for name, window in hits))
    else:
        print("exact on both: none")


if __name__ == "__main__":
    main()
