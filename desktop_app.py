# Desktop entry point. Launcher logic in core/desktop.py. Usage: python desktop_app.py
# "python desktop_app.py --browser" uses the default browser in place of the window. A Linux
# computer without a window library does so by itself. "--add-to-menu" puts DiGiTerra in the
# application menu of a Linux desktop and ends.
import multiprocessing
import os

# In the built app a worker process starts this executable again. freeze_support()
# makes that copy run the worker and exit, before the app window code is imported.
if __name__ == "__main__":
    multiprocessing.freeze_support()

# One user on one machine, so the limits are those of the machine rather than of a
# shared server: a 1 GB body, 10 million cells, a 4 GB frame, and no total across
# sessions (there is one session). A file past these is refused before parsing.
# core.flask_app reads these when it is imported, so they are set before the import.
os.environ.setdefault("DIGITERRA_MAX_UPLOAD_MB", "1024")
# 10 million cells is 1 million rows of 10 columns, about 80 MB of numbers in memory.
os.environ.setdefault("DIGITERRA_MAX_CELLS", "10000000")
os.environ.setdefault("DIGITERRA_MAX_FRAME_MB", "4096")
os.environ.setdefault("DIGITERRA_MAX_TOTAL_FRAME_MB", "0")
# Bundle import reads fitted objects from a file. It is on here because one person
# uses this computer and chooses the files.
os.environ.setdefault("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
# A model file that another copy of DiGiTerra wrote opens after the person reads its
# run record and clicks Open This Model. Its signature cannot be checked here, so it
# is read through the type allowlist, in the current format only, with the hash of
# the model file and the index arrays of the model checked.
os.environ.setdefault("DIGITERRA_ALLOW_OTHER_BUNDLES", "1")
# The data-check override is a desktop-only control; the served build has none.
os.environ.setdefault("DIGITERRA_ALLOW_UNSAFE_OVERRIDE", "1")

# DiGiTerra has one window. A second start shows the open window and ends here, before
# the import of the application, which takes several seconds.
one_window = None
no_answer = False
if __name__ == "__main__":
    import sys

    if "--check-window" in sys.argv[1:]:
        from core.window_check import qt_shows_a_page

        sys.exit(0 if qt_shows_a_page() else 1)

    if "--add-to-menu" in sys.argv[1:]:
        from core.desktop import add_this_copy_to_the_menu

        sys.exit(add_this_copy_to_the_menu())

    from core.one_window import NoAnswer, OneWindow
    from python_scripts.config import APP_SUPPORT_DIR

    one_window = OneWindow(APP_SUPPORT_DIR)
    try:
        if not one_window.start():
            sys.exit(0)
    except NoAnswer:
        no_answer = True

from core.desktop import main, show_open_copy_without_answer  # noqa: E402

if __name__ == "__main__":
    if no_answer:
        show_open_copy_without_answer()
    else:
        main(one_window, browser="--browser" in sys.argv[1:])
