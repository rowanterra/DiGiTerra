"""Labels that were replaced in version 0.4.0 stay out of the pages, the written files and the graphics.

The search reads the text of the templates, and the strings of the scripts without their comments,
because a comment is not on a page. "Trained past a blocking data check" keeps its wording.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

OLD = {
    "Data checks (the label is Data warnings)": re.compile(r"(?<!blocking )\bdata checks?\b", re.I),
    "used in the fit": re.compile(r"\b(?:used in|left out of) the fit\b", re.I),
    "Draw the curve (the label is Plot the curve)": re.compile(
        r"\bdraws? the (?:curve|map|graphic|figure|plot)s?\b", re.I
    ),
}
KEPT = re.compile(r"trained past a blocking data check", re.I)

PAGES = [*sorted((ROOT / "templates").rglob("*.html"))]
SCRIPTS = [p for p in sorted((ROOT / "static" / "js").glob("*.js")) if p.name != "app.bundle.js"]
PYTHON = [
    ROOT / "desktop_app.py",
    *sorted(p for folder in ("python_scripts", "routes", "core") for p in (ROOT / folder).rglob("*.py")),
]


def _strings_of(path):
    """The strings of a Python file with their lines, without docstrings and log messages."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    left_out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            left_out.add(id(node.value))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id in ("logger", "logging"):
                left_out.update(id(part) for part in ast.walk(node))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in left_out:
            yield node.lineno, node.value


def _text_of(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        text = re.sub(r"<!--.*?-->", lambda m: "\n" * m.group().count("\n"), text, flags=re.S)
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), text, flags=re.S)
    text = re.sub(r"(?m)(^|\s)//.*$", "", text)
    text = re.sub(r"console\.\w+\(.*", "", text)
    return list(enumerate(text.split("\n"), 1))


@pytest.mark.parametrize("name", sorted(OLD))
def test_the_replaced_words_are_not_in_the_app(name):
    found = []
    for path in PAGES + SCRIPTS + PYTHON:
        lines = _strings_of(path) if path.suffix == ".py" else _text_of(path)
        for number, line in lines:
            if OLD[name].search(KEPT.sub("", line)):
                found.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:120]}")
    assert found == [], "\n".join(found)


def test_the_new_labels_are_in_the_app():
    page = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    assert "Plot the curve" in page and "Data warnings" in page and "For advanced users" in page
    assert "Data warning" in (ROOT / "static" / "js" / "guided.js").read_text(encoding="utf-8")
    assert "Data warnings" in (ROOT / "python_scripts" / "reporting" / "bundle.py").read_text(encoding="utf-8")
