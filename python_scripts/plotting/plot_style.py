"""
Shared plot style for DiGiTerra graphics, and the lock that every drawing step takes.

pyplot has one current figure, one list of open figures and one set of style settings for
the whole process. Two requests or two runs that draw at the same time would draw into
the figure of the other one. So each figure is drawn, saved and closed inside `drawing()`.
"""

import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar

import matplotlib
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

# One figure at a time in the process. A thread that holds the lock can take it again.
_DRAWING_LOCK = threading.RLock()


def drawing_here() -> bool:
    """Whether the calling thread is inside a drawing step."""
    return _DRAWING_LOCK._is_owned()


def _apply_plot_style():
    """A softer, seaborn-like look for every figure. The settings are of the whole process.

    Text is drawn as it is written. matplotlib reads the text between two dollar signs as
    math, so a column name such as "$\\undefined$" ended the figure with an error, and a
    name such as "price $a$ b$" lost its dollar signs.
    """
    _apply_seaborn_look()
    plt.rcParams["text.parse_math"] = False


def _apply_seaborn_look():
    try:
        import seaborn as sns

        sns.set_theme(
            style="whitegrid",
            palette="muted",
            font_scale=1.05,
            rc={
                "figure.facecolor": "white",
                "axes.facecolor": "white",
                "grid.color": ".9",
                "axes.edgecolor": ".4",
                "xtick.color": ".3",
                "ytick.color": ".3",
            },
        )
    except Exception:
        try:
            plt.style.use("seaborn-v0_8-whitegrid")
        except Exception:
            plt.style.use("ggplot")


def legend_name(name) -> str:
    """The text of a legend entry for a name from the table.

    matplotlib leaves out an entry whose text starts with an underscore. A hair space
    before such a name keeps the entry.
    """
    text = str(name)
    return f"\u200a{text}" if text.startswith("_") else text


@contextmanager
def drawing():
    """One drawing step: create figures, save them, and leave.

    The step has pyplot and the style settings for itself. Figures that it opened are
    closed at the end, also after an error. Other requests and runs wait for their turn,
    so a step holds no slow work: model calls and SHAP values are computed before it.
    Usable as a decorator of a function that only draws.
    """
    with _DRAWING_LOCK:
        before = set(plt.get_fignums())
        try:
            with matplotlib.rc_context():
                _apply_plot_style()
                yield
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)


# The names of the graphics that the run in progress could not draw. None outside a run.
_not_drawn: ContextVar = ContextVar("digiterra_graphics_not_drawn", default=None)
NOT_DRAWN_TEXT = "This graphic could not be plotted from these values."


def begin_graphics_of_run() -> None:
    """Start the list of the graphics that a run could not draw."""
    _not_drawn.set([])


def graphics_not_drawn() -> list[str]:
    """The names of the graphics that the run could not draw, each one once."""
    return list(dict.fromkeys(_not_drawn.get() or []))


def leave_graphic_out(name: str, error: Exception, *paths) -> None:
    """Record a graphic that could not be drawn, and write a picture that states this to each path.

    The results page asks for a graphic by its file name, so the file has to exist.
    """
    logger.warning("The graphic '%s' was not drawn: %s", name, error, exc_info=error)
    names = _not_drawn.get()
    if names is not None:
        names.append(name)
    for path in paths:
        try:
            _draw_note(name, path)
        except Exception as note_error:
            logger.warning("The note of the graphic '%s' was not written: %s", name, note_error)


@contextmanager
def graphic(name: str, *paths):
    """One graphic of a run, saved to the paths. An error in it does not stop the run.

    A model that diverged can predict values that no axis or histogram holds. The run
    keeps the model and the other graphics. A file that cannot be written, such as an
    open file on Windows or a full disk, is still an error.
    """
    try:
        yield
    except OSError:
        raise
    except Exception as error:
        leave_graphic_out(name, error, *paths)


def _draw_note(name: str, path) -> None:
    with drawing():
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.axis("off")
        ax.set_title(name, fontsize=12)
        ax.text(0.5, 0.5, NOT_DRAWN_TEXT, ha="center", va="center", fontsize=10)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
