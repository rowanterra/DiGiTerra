"""The documentation must name every environment variable the code reads.

A limit that exists only in code is a limit an operator cannot find. This walks
the source for DIGITERRA_* names and fails when one is missing from both
docs/CONFIGURATION.md and docs/SECURITY_REVIEW.md, which is how the published
security posture drifted from the code once already.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIRS = ("core", "routes", "python_scripts", "scripts")
DOCS = ("docs/CONFIGURATION.md", "docs/SECURITY_REVIEW.md", "README.md", "docs/CHANGELOG.md")
# Set by the test and deployment tooling rather than read as a limit.
EXEMPT = {"DIGITERRA_APP_SUPPORT_DIR", "DIGITERRA_OUTPUT_DIR", "DIGITERRA_BASE_DIR", "DIGITERRA_PORT"}


def _names_in_code() -> set[str]:
    names = set()
    for d in SOURCE_DIRS:
        for path in (ROOT / d).rglob("*.py"):
            names |= set(re.findall(r"DIGITERRA_[A-Z0-9_]+", path.read_text(encoding="utf-8")))
    return names - EXEMPT


def _names_in_docs() -> set[str]:
    text = "\n".join((ROOT / d).read_text(encoding="utf-8") for d in DOCS)
    return set(re.findall(r"DIGITERRA_[A-Z0-9_]+", text))


def test_every_environment_variable_is_documented():
    undocumented = sorted(_names_in_code() - _names_in_docs())
    assert not undocumented, f"Add these to docs/CONFIGURATION.md: {', '.join(undocumented)}"


def test_the_security_review_matches_the_desktop_limits():
    """The published posture and desktop_app.py stated different limits once."""
    desktop = (ROOT / "desktop_app.py").read_text(encoding="utf-8")
    review = (ROOT / "docs" / "SECURITY_REVIEW.md").read_text(encoding="utf-8")
    for var, value in re.findall(r'setdefault\("(DIGITERRA_MAX_[A-Z_]+)",\s*"(\d+)"\)', desktop):
        if var.endswith("_TOTAL_FRAME_MB"):
            continue  # documented in words as "no total across sessions"
        assert value in review, f"{var}={value} in desktop_app.py is not stated in SECURITY_REVIEW.md"
    assert "no longer disables" in review


def test_the_model_card_and_the_documentation_tab_agree_on_the_novelty_score():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    card = " ".join((root / "python_scripts" / "reporting" / "bundle.py").read_text(encoding="utf-8").split())
    tab = (root / "templates" / "index.html").read_text(encoding="utf-8")
    assert "A novelty score cannot verify that assumption" in tab
    assert "is the check on that" not in card
    assert "cannot verify that assumption" in card.replace('" "', "")


def test_the_security_review_names_the_current_server_file_names_and_types():
    from pathlib import Path

    from python_scripts.reporting.artifact import OWN_TRUSTED_TYPES

    text = Path("docs/SECURITY_REVIEW.md").read_text(encoding="utf-8")
    words = {
        2: "two",
        3: "three",
        4: "four",
        5: "five",
        6: "six",
        7: "seven",
        8: "eight",
        9: "nine",
        10: "ten",
        11: "eleven",
        12: "twelve",
    }
    assert f"the {words[len(OWN_TRUSTED_TYPES)]} DiGiTerra names" in text
    assert "gunicorn runs" not in text
    assert "File names pass through `werkzeug.utils.secure_filename`" not in text


def test_the_desktop_build_files_exclude_the_optional_libraries():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    # digiterra.rpm.spec is for the Red Hat package. Windows does not tell capital letters apart in a search for names.
    specs = sorted(path for path in (root / "build").glob("*.spec") if not path.name.endswith(".rpm.spec"))
    assert len(specs) == 3
    for spec in specs:
        text = spec.read_text(encoding="utf-8")
        line = next(row for row in text.splitlines() if row.strip().startswith("excludes="))
        for library in ("torch", "tabicl", "lightgbm", "catboost"):
            assert f'"{library}"' in line, (spec.name, library)
    assert "exclude PyTorch, LightGBM, and CatBoost" in (root / "docs" / "BUILD_INSTRUCTIONS.md").read_text(
        encoding="utf-8"
    )
