"""The message of a run that stops because the split and the preprocessing left few training rows.

Each model needs its own least number of rows, and scikit-learn has a different text for each
of them, such as "Expected n_neighbors <= n_samples_fit". A pipeline states its training rows
here, and an error of a library then starts with that number.
"""

from __future__ import annotations

from contextvars import ContextVar

FEW_ROWS = 10
_OWN_PACKAGES = frozenset({"python_scripts", "core", "routes", "app"})

_ROWS: ContextVar[int | None] = ContextVar("digiterra_training_rows", default=None)


def note_training_rows(rows: int | None) -> None:
    """Keep the number of training rows of the run in this thread. None is for a run that has not split yet."""
    _ROWS.set(rows)


def with_training_rows(error: BaseException, text: str) -> str:
    """The text of the error, with the number of training rows before it when a library raised it on few rows.

    A message of DiGiTerra, or one that core/files.py has put into plain words, names its reason already.
    """
    rows = _ROWS.get()
    if rows is None or rows > FEW_ROWS or text != str(error) or _raised_here(error):
        return text
    left = "1 training row is" if rows == 1 else f"{rows} training rows are"
    return (
        f"Only {left} left after the split and the preprocessing, which can be too few for this model. "
        f"Keep more rows for training, or select another model. The reason given is: {text}"
    )


def _raised_here(error: BaseException) -> bool:
    trace, name = error.__traceback__, ""
    while trace is not None:
        name = str(trace.tb_frame.f_globals.get("__name__", ""))
        trace = trace.tb_next
    return name.split(".")[0] in _OWN_PACKAGES
