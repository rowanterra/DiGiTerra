"""The Graphics PDF of a run: one file for the graphics of the comparison, the model and the learning curve.

The comparison of candidate models is drawn before the training pipeline and the learning
curve after it. The run keeps the file open for all three. The first page names the data
file, so a saved PDF states which table its graphics belong to.
"""

import textwrap
from contextvars import ContextVar

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from python_scripts.config import VIS_DIR
from python_scripts.plotting.plot_style import drawing

GRAPHICS_PDF = "visualizations.pdf"

_run: ContextVar = ContextVar("digiterra_graphics_pdf", default=None)


class RunPdf:
    """PdfPages that stays open until the run is done with it. close() of a pipeline leaves it open.

    The file and its first page are written with the first graphic, so a run with no
    graphic has no PDF.
    """

    def __init__(self, path, about, keep_open: bool):
        self._path = path
        self._about = about
        self._pages = None
        self._keep_open = keep_open
        self._closed = False

    def savefig(self, *args, **kwargs):
        if self._pages is None:
            self._pages = PdfPages(self._path, metadata={"Title": "DiGiTerra graphics"})
            if self._about:
                _draw_first_page(self._pages, self._about)
        self._pages.savefig(*args, **kwargs)

    def close(self):
        if not self._keep_open:
            self.close_file()

    def close_file(self):
        if not self._closed:
            self._closed = True
            if self._pages is not None:
                self._pages.close()


def _draw_first_page(pages, about) -> None:
    lines = []
    for name, value in about:
        # A long name of a file or a column has no space, so it is cut at the width of the page.
        lines += textwrap.wrap(f"{name}: {value}", width=76, subsequent_indent="    ") or [f"{name}:"]
    with drawing():
        fig = plt.figure(figsize=(7, 1.4 + 0.24 * len(lines)))
        fig.text(0.05, 1 - 0.45 / fig.get_figheight(), "Graphics of a DiGiTerra run", fontsize=14, va="top")
        fig.text(
            0.05, 1 - 0.95 / fig.get_figheight(), "\n".join(lines), fontsize=9.5, va="top", linespacing=1.6
        )  # fmt: skip
        pages.savefig(fig, facecolor="white")
        plt.close(fig)


def begin_run_pdf(about, model=None):
    """Start the PDF of a run. The file is made with the first graphic.

    about: (name, value) pairs of the first page. model: the name that the pages show for the model of the run.
    """
    from python_scripts.reporting.bundle import package_versions

    facts = [("Model", model), *about, ("DiGiTerra version", package_versions().get("digiterra"))]
    return _run.set({"about": [(n, v) for n, v in facts if v], "pdf": None, "model": model})


def title_model(name) -> str:
    """The name of the model in the title of a graphic: the name of the page, with the mode of the run behind it.

    A pipeline has the name that its trainer uses, such as RandomForest. Outside a run that name stays.
    """
    shown = (_run.get() or {}).get("model")
    _, mode, rest = str(name).partition(" (DiGiTerra")
    return f"{shown}{mode}{rest}" if shown else str(name)


def open_run_pdf() -> RunPdf:
    """The PDF of the run in progress, or a file of its own for a pipeline that is called without a run."""
    run = _run.get()
    if run is None:
        return RunPdf(VIS_DIR / GRAPHICS_PDF, None, keep_open=False)
    if run["pdf"] is None:
        run["pdf"] = RunPdf(VIS_DIR / GRAPHICS_PDF, run["about"], keep_open=True)
    return run["pdf"]


def add_run_page(fig) -> None:
    """Add a figure to the PDF of the run in progress. Outside a run nothing is written."""
    if _run.get() is not None:
        open_run_pdf().savefig(fig, bbox_inches="tight", facecolor="white")


def end_run_pdf() -> None:
    """Close the file. Windows does not move or remove an open file, so this comes before both."""
    run = _run.get()
    _run.set(None)
    if run is not None and run["pdf"] is not None:
        run["pdf"].close_file()
