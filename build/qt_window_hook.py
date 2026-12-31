# Runs first in the Red Hat build. The build has the Qt window library and no GTK,
# so pywebview and QtPy are told to use Qt and do not search for the others.
import os

os.environ.setdefault("PYWEBVIEW_GUI", "qt")
os.environ.setdefault("QT_API", "pyside6")

# The program that starts the application puts its own libraries first in LD_LIBRARY_PATH.
# The browser and other programs of the system that DiGiTerra opens must not get them.
_before = os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
if _before is None:
    os.environ.pop("LD_LIBRARY_PATH", None)
else:
    os.environ["LD_LIBRARY_PATH"] = _before
