"""Pytest fixtures and config. Ensures project root is on path when running tests."""

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Use a temp app-support dir for tests so uploads and logs don't touch real app data.
# Must be set before any import of app or python_scripts.config, so it is made here
# rather than by a fixture. Each run gets its own folder: a fixed shared folder was
# removed partway through a Windows run by a temp cleaner or a second run.
_test_support = Path(tempfile.mkdtemp(prefix="digiterra_test_support_"))
atexit.register(shutil.rmtree, _test_support, ignore_errors=True)
os.environ["DIGITERRA_APP_SUPPORT_DIR"] = str(_test_support)
os.environ["DIGITERRA_OUTPUT_DIR"] = str(_test_support / "user_visualizations")

# Non-interactive backend for matplotlib (avoids display/GTK errors in CI)
os.environ.setdefault("MPLBACKEND", "Agg")

# Run from project root so python_scripts and app are importable
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)
os.chdir(_root)


# The browser tests skip themselves when Playwright, a Chromium or axe-core is
# absent, which suits a laptop. CI installs all three and sets
# DIGITERRA_REQUIRE_BROWSER, so there a skip means the accessibility and
# Advanced-form checks did not run, and it is reported as a failure.
_REQUIRE_BROWSER = os.environ.get("DIGITERRA_REQUIRE_BROWSER") == "1"


# The browser test of the optional network models needs PyTorch (requirements-nn.txt).
# The test job installs requirements.txt only, so the skip of that file is expected there.
# The LightGBM run of the boosting add-on needs requirements-boost.txt in the same way.
# The other test of that file runs without the add-on and is not on this list.
_OPTIONAL_INSTALL_BROWSER_TESTS = (
    "test_browser_nn_addon",
    "test_browser_addon_models.py::test_a_lightgbm_run_from_the_advanced_page",
)


def _is_browser_test(nodeid: str) -> bool:
    if any(name in nodeid for name in _OPTIONAL_INSTALL_BROWSER_TESTS):
        return False
    return "test_browser_" in nodeid


import pytest  # noqa: E402


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if _REQUIRE_BROWSER and report.skipped and _is_browser_test(report.nodeid):
        report.outcome = "failed"
        report.longrepr = f"{report.longrepr}\nDIGITERRA_REQUIRE_BROWSER is set, so a skipped browser test fails."


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    if _REQUIRE_BROWSER and report.skipped and _is_browser_test(report.nodeid):
        report.outcome = "failed"
        report.longrepr = f"{report.longrepr}\nDIGITERRA_REQUIRE_BROWSER is set, so a skipped browser test fails."


@pytest.fixture(autouse=True)
def _the_application_is_open_again():
    """A test that closes the application ends the runs of its own process, and the next test starts without that."""
    yield
    workers = sys.modules.get("python_scripts.preprocessing.search_workers")
    if workers is not None:
        workers._closing.clear()
