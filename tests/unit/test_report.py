"""The report of a session and the zip of its results."""

import io
import re
import shutil
import subprocess
import time
import uuid
import zipfile
from datetime import UTC, datetime

import pandas as pd
import pytest

from core import jobs
from core.flask_app import app  # noqa: F401
from python_scripts import config
from python_scripts.reporting import report as reports
from python_scripts.reporting.report import NOT_APPLICABLE, NOTE, Report, Section, Table
from python_scripts.reporting.report_pdf import text_width, wrap, write_pdf
from python_scripts.reporting.report_tex import write_tex
from tests.unit.test_features_2026_12_19 import _request
from tests.unit.test_page_of_an_earlier_model import RUN, _rows, _train
from tests.unit.test_two_tabs import SELECTED, _file, _finish, _numbers, _process, two_tabs  # noqa: F401

TABS = ["Upload", "Data Exploration", "Model Preprocessing", "Modeling", "Inference", "Uploaded Shared Model"]
EXPLORE = {"colsIgnore": "all", "dropMissing": "none", "imputeStrategy": "none", "dropZero": "none"}
ZIP = "/download/results.zip"
ODD_NAMES = [
    r"$\undefined$", r"\input{x}", "50% & #1_a {b} ~x^2", "[Fe]", "*star", "Fe²⁺ (µg/L)", "δ¹⁸O ‰", "Größe–naïve",
    "铁含量", "железо", "a--b ``q'' <<x>> ,,y", "e\u0301", "tab\tnew\nline", "A" * 140, "col_" * 40, "\x00nul", "ŧħŋ",
]  # fmt: skip


@pytest.fixture
def client(two_tabs):  # noqa: F811
    return two_tabs[0]


def _text(pdf: bytes) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)


def _zip(client, address=ZIP, **kwargs):
    answer = client.get(address, **kwargs)
    assert answer.status_code == 200, answer.data[:300]
    return zipfile.ZipFile(io.BytesIO(answer.data)), answer


def _sections(source: str) -> dict[str, str]:
    """The LaTeX source of each section by its title."""
    parts = re.split(r"\\section\{([^}]*)\}", source)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def _used(archive) -> list[str]:
    sections = _sections(archive.read("report.tex").decode())
    assert list(sections) == TABS
    return [name for name, body in sections.items() if NOT_APPLICABLE not in body]


def test_the_report_fills_as_far_as_the_person_has_gone(client):
    assert client.application.test_client().get(ZIP).status_code == 404
    client.post("/upload", **_file(_numbers()))
    archive, answer = _zip(client)
    assert _used(archive) == ["Upload"] and sorted(archive.namelist()) == ["report.pdf", "report.tex"]
    name = answer.headers["Content-Disposition"]
    assert re.search(r"digiterra_results_exploration_\d{4}-\d\d-\d\d_\d{4}UTC\.zip", name)

    assert client.post("/correlationMatrices", json=EXPLORE).status_code == 200
    archive, _ = _zip(client)
    assert _used(archive) == ["Upload", "Data Exploration"]
    assert "correlation_matrices.xlsx" in archive.namelist()
    assert len([n for n in archive.namelist() if n.startswith("graphics/")]) == 4

    assert client.post("/preprocess", json=SELECTED).status_code == 200
    result = _finish(client, _process(client))
    assert "error" not in result, result
    archive, answer = _zip(client, f"{ZIP}?run={result['run_id']}")
    assert _used(archive) == TABS[:4] and "predictions.csv" not in archive.namelist()
    assert {"model_performance.xlsx", "model_card.html", "run_code.py"} <= set(archive.namelist())

    predicted = client.post("/predict", **_rows("new_rows.csv")).get_json()
    archive, _ = _zip(client)
    assert _used(archive) == TABS[:5]
    rows = pd.read_csv(archive.open("predictions.csv"))
    sheets = pd.read_excel(io.BytesIO(archive.read("predictions.xlsx")), sheet_name=None, header=None)
    assert len(rows) == 5 and len(sheets["Predictions"]) == 5 + 1
    assert "Data file: new_rows.csv" in set(sheets["About This File"][0])
    text = _text(archive.read("report.pdf"))
    assert "DiGiTerra Report" in text and NOTE in text and "new_rows.csv" in text
    # The numbers are the text of the results page.
    for key in ("trainscore", "valscore", "valrmse", "valmae"):
        assert result[key] in text
    assert predicted["results_file"] not in archive.namelist()
    # Each plot that the LaTeX source names is in the zip.
    named = re.findall(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", archive.read("report.tex").decode())
    assert named and sorted(named) == sorted(n for n in archive.namelist() if n.startswith("graphics/"))


def _modeling(client, **settings):
    """The Modeling section and the files of the zip after a run with these settings."""
    client.post("/upload", **_file(settings.pop("table", _numbers())))
    assert client.post("/preprocess", json=SELECTED).status_code == 200
    result = _finish(client, client.post("/process", json=_request([0, 1, 2], [3], "Ridge", **settings)))
    assert "error" not in result, result
    archive, _ = _zip(client)
    return result, _sections(archive.read("report.tex").decode())["Modeling"], archive.namelist()


@pytest.mark.parametrize("mode", ["simple", "advanced", "automl"])
@pytest.mark.parametrize("setting", ["none", "outliers", "features"])
def test_the_report_has_each_plot_that_the_results_page_lists(client, mode, setting):
    """Three plots of a run with outlier handling or feature selection were left out with no word (2026-12-28)."""
    settings = {
        "none": {},
        "outliers": {"outlierMethod": "IQR", "outlierAction": "cap"},
        "features": {"featureSelectionMethod": "SelectKBest", "featureSelectionK": 2},
    }[setting]
    result, section, names = _modeling(client, modelingMode=mode, **settings)
    files = [v["file"] for v in result["regression_visuals"]]
    compared = any(f.endswith("_advanced") for f in files)
    assert compared == (setting != "none")
    for name in ("predicted_vs_actual_y.png", "test_residuals_y.png", "shap_summary.png"):
        assert any(n.endswith(name) for n in names), (name, names)
    assert "Not in this report" not in section


def test_a_plot_that_is_missing_is_named_in_the_report(client):
    client.post("/upload", **_file(_numbers()))
    client.post("/preprocess", json=SELECTED)
    _finish(client, _process(client))
    for path in config.VIS_DIR.base.rglob("shap_summary.png"):
        path.unlink()
    section = _sections(_zip(client)[0].read("report.tex").decode())["Modeling"]
    assert "Not in this report" in section and "SHAP Summary" in section


def test_the_cross_validation_table_has_names_and_every_score():
    from python_scripts.reporting.report import _modeling_section

    summary = [
        {"Metric": "r2", "Mean": float("-inf"), "Std": float("nan")},
        {"Metric": "rmse", "Mean": 0.0, "Std": 1.23456},
        {"Metric": "mae", "Mean": 9.958e299, "Std": 1.0},
    ]
    run = {"request": {"sigfig": 2}, "names": {}, "problem_type": "regression"}
    run["result"] = {"cross_validation_summary": summary}
    tables = {t.title: t for t in _modeling_section(run, config.VIS_DIR.current(), (), []).tables}
    assert tables["Cross-validation"].rows == [
        ["R²", "-inf", ""],
        ["RMSE", "0.00", "1.23"],
        ["MAE", "9.958e+299", "1.00"],
    ]


@pytest.mark.parametrize("scored", [True, False], ids=["one group has scores", "no group has scores"])
def test_a_group_with_few_test_rows_does_not_stop_the_zip(client, scored):
    from python_scripts.reporting.report import _modeling_section

    few = {"group": "small", "rows": 2, "scores": None}
    full = {"group": "large", "rows": 9, "scores": {"r2": 0.5}}
    groups = {
        "column": "site",
        "labels": {"r2": "R²"},
        "reason": None if scored else "No value of 'site' has 5 test rows or more.",
        "groups": [few, full] if scored else [few],
    }
    run = {"request": {}, "names": {}, "problem_type": "cluster", "result": {"scores_by_group": groups}}
    tables = {t.title: t for t in _modeling_section(run, config.VIS_DIR.current(), (), []).tables}
    table = tables["Test scores by group"]
    if scored:
        assert table.head == ["site", "Rows", "R²"]
        assert [row[:2] for row in table.rows] == [["small", "2"], ["large", "9"]] and "0.5" in table.rows[1][2]
    else:
        assert "No value of 'site'" in str(table.rows)


def test_no_file_of_the_zip_is_the_uploaded_table(client):
    table = _numbers()
    table.iloc[0, 0] = 123456.789
    client.post("/upload", **_file(table))
    client.post("/correlationMatrices", json=EXPLORE)
    archive, _ = _zip(client)
    for name in archive.namelist():
        if name.endswith((".csv", ".tex", ".html")):
            lines = archive.read(name).decode("utf-8", "replace").splitlines()
            assert len(lines) < len(table) or name == "report.tex"
        if name.endswith(".xlsx"):
            sheets = pd.read_excel(io.BytesIO(archive.read(name)), sheet_name=None)
            assert all(len(sheet) < len(table) for sheet in sheets.values())


def test_a_new_run_leaves_no_prediction_of_the_earlier_one(client):
    _train(client, 0.0)
    assert client.post("/predict", **_rows()).status_code == 200
    assert "Inference" in _used(_zip(client)[0])
    client.post("/preprocess", json=SELECTED)
    _finish(client, _process(client))
    archive, _ = _zip(client)
    assert _used(archive) == ["Upload", "Model Preprocessing", "Modeling"]
    assert "predictions.csv" not in archive.namelist()
    text = " ".join(_text(archive.read("report.pdf")).split())
    assert "Models tried (scores only)" in text


def test_a_new_file_leaves_nothing_of_the_earlier_file(client):
    _train(client, 0.0)
    client.post("/correlationMatrices", json=EXPLORE)
    client.post("/upload", **_file(_numbers(3.0)))
    archive, _ = _zip(client)
    assert _used(archive) == ["Upload"] and sorted(archive.namelist()) == ["report.pdf", "report.tex"]


def test_the_page_of_a_run_gets_its_run_after_an_upload_in_another_tab(client):
    """The zip was about the new file and had no result of the run on the page (2026-12-28)."""
    client.post("/upload", **_file(_numbers()))
    client.post("/correlationMatrices", json=EXPLORE)
    client.post("/preprocess", json=SELECTED)
    run = _finish(client, _process(client))["run_id"]
    assert client.post("/upload", **_file(_numbers(3.0).head(50))).status_code == 200
    archive, _ = _zip(client, f"{ZIP}?run={run}&results=1")
    assert _used(archive) == TABS[:4] and "model_performance.xlsx" in archive.namelist()
    assert "60" in _sections(archive.read("report.tex").decode())["Upload"]
    # The code reads the file of the session, which is another one now.
    assert "run_code.py" not in archive.namelist()
    # The tab with the new file shows no results. It can still use the model of the session.
    assert _used(_zip(client)[0]) == ["Upload"]
    assert _used(_zip(client, f"{ZIP}?run={run}")[0]) == ["Upload"]


def test_the_page_of_an_earlier_model_gets_no_zip(client):
    first, second = _train(client, 0.0)["run_id"], _train(client, 5.0)["run_id"]
    for asked in (client.get(f"{ZIP}?run={first}"), client.get(ZIP, headers={RUN: first})):
        assert asked.status_code == 409 and asked.get_json()["model_changed"]
    assert client.get(f"{ZIP}?run={second}").status_code == 200


@pytest.mark.parametrize("upload_first", [False, True])
def test_a_file_beside_an_opened_shared_model_is_in_the_report(client, monkeypatch, upload_first):
    """The report said Not applicable for a file that the session had uploaded and explored (2026-12-28)."""
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    _train(client, 0.0)
    model = client.get("/export-bundle?share=1").data
    client.set_cookie("digiterra_session", uuid.uuid4().hex)

    def explore():
        assert client.post("/upload", **_file(_numbers(3.0))).status_code == 200
        assert client.post("/correlationMatrices", json=EXPLORE).status_code == 200

    if upload_first:
        explore()
    answer = client.post("/import-bundle", data={"bundle": (io.BytesIO(model), "model.zip")})
    assert answer.status_code == 200, answer.get_json()
    if not upload_first:
        explore()
    archive, _ = _zip(client)
    assert _used(archive) == ["Upload", "Data Exploration", "Uploaded Shared Model"]
    assert "correlation_matrices.xlsx" in archive.namelist()


def test_the_zip_waits_for_a_run_that_is_going_on(client, monkeypatch):
    client.post("/upload", **_file(_numbers()))
    monkeypatch.setattr(jobs, "active_training", lambda session: "a-run")
    asked = client.get(ZIP)
    assert asked.status_code == 409 and "A run is in progress" in asked.get_json()["error"]
    assert client.head(ZIP).status_code == 409


def test_a_question_for_the_zip_writes_no_file(client):
    client.post("/upload", **_file(_numbers()))
    before = set(config.VIS_DIR.base.rglob("results.zip"))
    assert client.head(ZIP).status_code == 200
    assert set(config.VIS_DIR.base.rglob("results.zip")) == before
    client.get(ZIP)
    assert len(set(config.VIS_DIR.base.rglob("results.zip")) - before) == 1
    assert not list(config.VIS_DIR.base.rglob("*.part"))


def test_a_plot_that_was_made_again_is_left_out(client):
    client.post("/upload", **_file(_numbers()))
    client.post("/correlationMatrices", json=EXPLORE)
    figure = max(config.VIS_DIR.base.rglob("correlation_pearson.png"), key=lambda path: path.stat().st_mtime_ns)
    time.sleep(0.02)
    figure.write_bytes(figure.read_bytes())
    archive, _ = _zip(client)
    names = " ".join(archive.namelist())
    assert "spearman" in names and "pearson" not in names


def _odd_report() -> Report:
    sections = [Section(name) for name in TABS]
    sections[0].tables = [Table([[reports.show(n), reports.show(n)] for n in ODD_NAMES])]
    sections[1].tables = [
        Table([[reports.show(n), "1.000"] for n in ODD_NAMES], "odd $x$ %", ["Column", "n_1%"], "lr"),
        Table([["1"] * 30], head=["Predicted_long_name"] * 30, align="r" * 30),
        Table([["word " * 3000]], title="Data warning", align="l"),
        Table([[str(i), "x"] for i in range(130)], head=["a", "b"], align="lr"),
    ]
    return Report(datetime(2026, 1, 2, 3, 4, tzinfo=UTC), sections, "1.0", "Name & name (100%)")


def test_the_pdf_takes_odd_names_and_long_tables():
    text = _text(write_pdf(_odd_report()))
    for part in (r"$\undefined$", "50% & #1_a {b} ~x^2", "δ¹⁸O ‰", "железо", "Größe–naïve", "<<x>>"):
        assert part in text
    assert f"{NOT_APPLICABLE}, 2026-01-02 03:04 UTC" in text
    # A table that continues on another page has its column names there again.
    assert text.count("word") == 3000 and "129" in text


def test_long_text_breaks_inside_its_column():
    for text in ("A" * 300, "col_" * 60, "some words and " * 20):
        lines = wrap(text, 10, 100)
        assert all(text_width(line, 10) <= 100 for line in lines)
        assert "".join(lines).replace(" ", "") == text.replace(" ", "")


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex is not installed")
def test_pdflatex_compiles_the_source_with_odd_names(tmp_path):
    (tmp_path / "report.tex").write_text(write_tex(_odd_report()), encoding="utf-8")
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "report.tex"]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, timeout=100)
    assert done.returncode == 0, done.stdout[-1500:]


def test_the_source_has_no_command_from_a_name():
    source = write_tex(_odd_report())
    assert r"\input{x}" not in source and r"\undefined" not in source
