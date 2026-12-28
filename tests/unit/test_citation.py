"""The citation of the Cite dialog and the welcome page is the one of CITATION.cff."""

import re
import tomllib
from pathlib import Path

import pytest

from app import app
from core import citation

ROOT = Path(__file__).resolve().parents[2]
CFF = (ROOT / "CITATION.cff").read_text(encoding="utf-8")


def test_the_authors_title_year_and_doi_are_those_of_the_citation_file():
    family = re.findall(r"family-names: (.+)", CFF)
    given = re.findall(r"given-names: (.+)", CFF)
    names = [f"{f}, {' '.join(part[0] + '.' for part in g.split())}" for f, g in zip(family, given, strict=True)]
    assert ", ".join(names[:-1]) + ", & " + names[-1] == citation.AUTHORS
    assert re.search(r"^title: >-\n  (.+)$", CFF, re.M).group(1) == citation.TITLE
    assert re.search(r"^date-released: '(\d{4})", CFF, re.M).group(1) == citation.YEAR
    assert citation.DOI_URL == "https://doi.org/" + re.search(r"^doi: (.+)$", CFF, re.M).group(1)


@pytest.mark.parametrize("page", ["/", "/guided"])
def test_each_page_has_the_citation(page):
    html = app.test_client().get(page).get_data(as_text=True)
    assert 'id="citeButton"' in html and 'id="citeDialog"' in html
    assert citation.DOI_URL in html and "DiGirolamo, P. E." in html


def test_the_citation_states_the_running_version():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert f"(Version {version})" in citation.citation()["text"]
