"""How to cite DiGiTerra, as the Cite dialog and the welcome page show it.

The authors, the title and the year are those of CITATION.cff, and a test compares the two.
They are written here because the desktop application does not contain that file.
"""

from functools import cache

AUTHORS = "DiGirolamo, P. E., Terra, R. R., Gulliver, D. M., & Trun, N. J."
TITLE = "DiGiTerra: An interactive interface for machine learning model development"
YEAR = "2026"
# The Zenodo DOI of all versions. It opens the newest release.
DOI_URL = "https://doi.org/10.5281/zenodo.25490756"


@cache
def citation() -> dict[str, str]:
    """The parts of the citation for the templates, with the version of the running copy."""
    from python_scripts.reporting.bundle import package_versions

    version = package_versions().get("digiterra")
    stated = f" (Version {version})" if version else ""
    before = f"{AUTHORS} ({YEAR}). {TITLE}{stated} [Computer software]. Zenodo. "
    return {"before": before, "url": DOI_URL, "text": before + DOI_URL}
