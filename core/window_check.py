"""Try the Qt window library once, in a process of its own.

Qt and its web view end the whole process when a library of the system is missing or when
the system does not allow the sandbox of the web view. core/desktop.py therefore starts
"desktop_app.py --check-window" first, and opens the browser when that process fails.
"""

from __future__ import annotations

SECONDS_FOR_THE_PAGE = 60


def qt_shows_a_page() -> bool:
    """Load a page of one word in a web view that is not shown."""
    from qtpy.QtCore import QTimer
    from qtpy.QtWebEngineWidgets import QWebEngineView
    from qtpy.QtWidgets import QApplication

    application = QApplication(["DiGiTerra"])
    view = QWebEngineView()
    answers = []

    def finish(loaded: bool) -> None:
        answers.append(loaded)
        application.quit()

    view.loadFinished.connect(finish)
    view.page().renderProcessTerminated.connect(lambda *_: finish(False))
    QTimer.singleShot(SECONDS_FOR_THE_PAGE * 1000, lambda: finish(False))
    view.setHtml("<p>DiGiTerra</p>")
    application.exec_()
    return bool(answers and answers[0])
