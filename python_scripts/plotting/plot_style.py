"""
Shared plot style for DiGiTerra graphics, and the lock that every drawing step takes.

pyplot has one current figure, one list of open figures and one set of style settings for
the whole process. Two requests or two runs that draw at the same time would draw into
the figure of the other one. So each figure is drawn, saved and closed inside `drawing()`.
"""

import threading
from contextlib import contextmanager

import matplotlib
import matplotlib.pyplot as plt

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
