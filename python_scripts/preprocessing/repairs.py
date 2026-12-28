"""A record of every value the pipeline changed without a request from the user.

A model needs a matrix with no missing values. When a missing value reaches the
fit after the user's own cleaning, the pipeline fills or drops the column so the
run can finish. Each such change is a difference between the data in the file and
the data the model saw, so each one is written here and shown with the result and
in the run record. A change to the target is not made at all: the run stops.

The list travels through a context variable, the pattern splitting.py uses for the
split plan. The caller starts the list before the pipeline runs and reads the same
list afterwards.
"""

from __future__ import annotations

from contextvars import ContextVar

_ACTIVE: ContextVar = ContextVar("digiterra_repairs", default=None)
# The column that the run asked to stratify by, when the split could not keep its mix.
_NOT_STRATIFIED: ContextVar = ContextVar("digiterra_not_stratified", default=None)


def start_repairs() -> list[str]:
    """Begin an empty record for the current run and return the list."""
    repairs: list[str] = []
    _ACTIVE.set(repairs)
    _NOT_STRATIFIED.set(None)
    return repairs


def note_split_without_strata(column) -> None:
    """Record that the rows were split without the stratify column."""
    _NOT_STRATIFIED.set(str(column))


def split_without_strata() -> str | None:
    """The stratify column that the split of the run did not use, or None."""
    return _NOT_STRATIFIED.get()


def note_repair(message: str) -> None:
    """Add one sentence to the record. Without an active record the call does nothing."""
    repairs = _ACTIVE.get()
    if repairs is not None and message not in repairs:
        repairs.append(message)


def get_repairs() -> list[str]:
    return list(_ACTIVE.get() or [])


__all__ = ["get_repairs", "note_repair", "note_split_without_strata", "split_without_strata", "start_repairs"]
