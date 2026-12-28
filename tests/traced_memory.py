"""Peak memory of a piece of code, measured in a Python process of its own."""

import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent

_MEASURE = """
import json, os, sys, tracemalloc
sys.path.insert(0, os.getcwd())
setup, code, path = sys.argv[1:4]
names = {"path": path}
exec(setup, names)
error = ""
# The first round imports what the code needs, so the second round measures the code alone.
for round_number in range(2):
    if round_number:
        tracemalloc.start()
    try:
        exec(code, names)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
peak = tracemalloc.get_traced_memory()[1]
print(json.dumps({"peak": peak, "error": error}), flush=True)
# tracemalloc is never stopped, and os._exit skips the stop at the end of Python.
os._exit(0)
"""


def traced(setup: str, code: str, path) -> tuple[int, str]:
    """The peak traced bytes of ``code`` and the text of its error, or an empty text.

    ``setup`` runs before the measurement, for the imports. ``code`` runs once before the
    measurement and once during it. Both read the file as ``path``.

    In Python 3.12 before 3.12.9, tracemalloc.stop() can end the process with a
    segmentation fault when a thread of another library allocates memory at that moment
    (CPython issue 128679). The threads that read a Parquet file do. So a test does not
    start or stop tracemalloc in the process of the tests.
    """
    done = subprocess.run(
        [sys.executable, "-c", _MEASURE, setup, code, str(path)],
        cwd=_REPO,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    answer = json.loads(done.stdout.strip().splitlines()[-1])
    return answer["peak"], answer["error"]
