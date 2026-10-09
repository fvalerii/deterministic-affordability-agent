"""Log for message amendments that are too ambiguous to apply as stated.

A conflicting phrase, such as a payroll note that says "reduced to" an amount
which is not below the settled series, must not silently change the forecast.
:func:`handle_parsing_fallback` records the reason and the deterministic
action the engine took instead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger("buywait.parse")
AUDIT_LOG = Path(__file__).resolve().parents[1] / "evaluation" / "parsing_fallback.log"


@dataclass(frozen=True, slots=True)
class ParsingFallback:
    """One ambiguous amendment that kept the settled series template."""

    error_reason: str
    fallback_action: str
    request_id: str


_RECORDS: list[ParsingFallback] = []


def handle_parsing_fallback(error_reason: str, fallback_action: str, request_id: str) -> str:
    """Record a parsing conflict and return the deterministic fallback action.

    The warning is kept in memory. The evaluation audit log is rewritten from
    the unique records of this run, so a repeated pass does not add a second line.
    """
    if not error_reason or not fallback_action or not request_id:
        raise ValueError("a parsing fallback needs a reason, an action, and a request id")
    record = ParsingFallback(
        error_reason=error_reason,
        fallback_action=fallback_action,
        request_id=request_id,
    )
    if record in _RECORDS:
        return fallback_action
    _RECORDS.append(record)
    LOGGER.warning(
        "parsing fallback request_id=%s action=%s reason=%s",
        request_id,
        fallback_action,
        error_reason,
    )
    _flush_audit_log()
    return fallback_action


def parsing_fallbacks() -> tuple[ParsingFallback, ...]:
    """Fallbacks recorded since the last reset, in call order."""
    return tuple(_RECORDS)


def _flush_audit_log() -> None:
    """Replace the audit file with the unique fallbacks recorded in this run."""
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{record.request_id}\t{record.fallback_action}\t{record.error_reason}\n"
        for record in _RECORDS
    ]
    AUDIT_LOG.write_text("".join(lines), encoding="utf-8")


def reset_parsing_fallbacks() -> None:
    """Clear the in-memory log and truncate the evaluation audit file."""
    _RECORDS.clear()
    _flush_audit_log()
