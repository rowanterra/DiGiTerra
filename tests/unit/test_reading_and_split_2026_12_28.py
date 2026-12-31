"""File reading, data checks and the split: the cases of the list of known problems of 2026-12-27."""

import io
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.flask_app import app
from python_scripts.preprocessing.guardrails import run_guardrails
from python_scripts.preprocessing.utilities import read_bin_thresholds
from tests.unit.test_features_2026_12_19 import _run

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _send(client, content: bytes, name: str):
    return client.post("/upload", data={"file": (io.BytesIO(content), name)}, content_type="multipart/form-data")


def _table(client):
    from core import state

    return state.get_session_storage(client.get_cookie("digiterra_session").value)["data"]


ROWS = "site\tµg/L\tnote\n" + "".join(f"S{i}\t{i}.5\tZürich\n" for i in range(12))


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le-bom", "utf-16-be-bom"])
@pytest.mark.parametrize("name", ["excel.txt", "excel.tsv", "excel.csv"])
def test_the_unicode_text_of_excel_is_read(client, encoding, name):
    if encoding == "utf-16":
        content = ROWS.encode("utf-16")
    elif encoding == "utf-16-le-bom":
        content = b"\xff\xfe" + ROWS.encode("utf-16-le")
    else:
        content = b"\xfe\xff" + ROWS.encode("utf-16-be")
    if name.endswith(".csv"):
        content = b"\xff\xfe" + ROWS.replace("\t", ",").encode("utf-16-le")
    answer = _send(client, content, name)
    assert answer.status_code == 200, answer.get_json()
    table = _table(client)
    assert list(table.columns) == ["site", "µg/L", "note"]
    assert table["µg/L"].tolist() == [i + 0.5 for i in range(12)]
    assert set(table["note"]) == {"Zürich"}


@pytest.mark.parametrize(
    "content",
    [b"\x00\x01\x02binary" * 50, b"\xff\xfe" + b"\x00\x00" * 200, b"\xff\xfea\x00,\x00b\x00\n\x00\x00\xd8x"],
    ids=["binary", "utf-16-nul", "utf-16-broken"],
)
def test_a_binary_file_is_refused_with_a_sentence_about_the_file(client, content):
    answer = _send(client, content, "data.csv")
    assert answer.status_code == 400
    message = answer.get_json()["error"]
    assert "binary" in message, message


@pytest.mark.parametrize(
    "content, header, rows",
    [
        ("a,b,c\n" + "1;2;3\n" * 10, "commas", "semicolons"),
        ("a;b;c\n" + "1\t2\t3\n" * 10, "semicolons", "tabs"),
        ("a\tb\n1|2\n", "tabs", "vertical bars"),
    ],
)
def test_a_header_with_another_separator_than_the_rows_is_refused(client, content, header, rows):
    answer = _send(client, content.encode(), "data.csv" if header == "commas" else "data.txt")
    assert answer.status_code == 400, answer.get_json()
    message = answer.get_json()["error"]
    assert header in message and rows in message


@pytest.mark.parametrize(
    "content",
    [
        "a,b\n1,2;5\n3,4;5\n",
        "a,b\n1\n2\n",
        "name,x\n" + '"p;q",1\n' * 5,
        "a,b;c\n1,2\n3,4\n",
    ],
    ids=["semicolon-in-a-cell", "short-rows", "quoted", "semicolon-in-a-name"],
)
def test_an_ordinary_file_is_not_refused_for_its_separators(client, content):
    assert _send(client, content.encode(), "data.csv").status_code == 200


def test_a_column_of_values_too_small_for_a_tree_gets_a_data_check():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"tiny": rng.random(60) * 1e-40, "small": rng.random(60) * 1e-30, "y": rng.random(60)})
    report = run_guardrails(frame, ["tiny", "small"], ["y"], "regression")
    found = [f for f in report.findings if f.code == "tiny_values"]
    assert len(found) == 1 and found[0].severity == "warn"
    assert found[0].columns == ["tiny"]


def test_the_column_number_of_a_past_value_message_counts_from_one(client):
    frame = pd.DataFrame({"t": range(30), "y": np.arange(30.0)})
    assert _send(client, frame.to_csv(index=False).encode(), "t.csv").status_code == 200
    answer = client.post("/past-values", json={"timeColumn": 7, "columns": [1], "lags": [1]})
    assert answer.status_code == 400
    assert "Column number 8 is outside the table, which has 2 columns" in answer.get_json()["error"]


@pytest.mark.parametrize(
    "text, expected",
    [("0,50,inf", [0, 50, np.inf]), ("0, 0.5 ,10", [0, 0.5, 10]), ("-inf,0,inf,", [-np.inf, 0, np.inf])],
)
def test_bin_thresholds_are_numbers_with_decimals_too(text, expected):
    assert read_bin_thresholds(text) == expected


@pytest.mark.parametrize("text", ["", "5", "a,b", "3,2,1", "0,0,1", "0,nan,2"])
def test_bin_thresholds_that_make_no_groups_are_refused_with_a_sentence(text):
    with pytest.raises(ValueError, match="bin thresholds"):
        read_bin_thresholds(text)


def _strata(client, thresholds, model="Ridge"):
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"a": rng.random(120), "b": rng.random(120)})
    frame["y"] = frame["a"] + 0.1 * frame["b"]
    return _run(
        client,
        frame,
        [0, 1],
        [2],
        model,
        stratifyBool=True,
        stratifyColumn=0,
        quantileBinDict={"quantile": 0, "bin": thresholds, "binsLabel": "low,high"},
    )


def test_a_split_by_decimal_thresholds_runs_without_a_note(client):
    result = _strata(client, "0,0.5,1")
    assert "split_without_strata" not in [w["code"] for w in result["data_checks"]["warnings"]]


def test_a_split_that_could_not_keep_the_mix_says_so(client):
    """Values above the last threshold are in no group. The split then ignored the column with no message."""
    result = _strata(client, "0,0.2,0.4")
    notes = [w for w in result["data_checks"]["warnings"] if w["code"] == "split_without_strata"]
    assert len(notes) == 1
    assert "`a`" in notes[0]["message"]


def test_a_build_replaces_an_earlier_build():
    for script in ("build_windows.bat", "_common.sh"):
        text = (ROOT / "build" / script).read_text(encoding="utf-8")
        for line in text.splitlines():
            if "-m PyInstaller" in line and "--version" not in line:
                assert "--noconfirm" in line, line


def test_the_page_says_which_model_predicts_and_what_a_stopped_run_leaves():
    narrative = (ROOT / "static/js/narrative.js").read_text(encoding="utf-8")
    assert "Inference on New Data uses this model until a new run ends." in narrative
    bundle = (ROOT / "static/js/app.bundle.js").read_text(encoding="utf-8")
    assert "A model of an earlier finished run stays in the session." in bundle


@pytest.mark.parametrize("test_size", ["0.1", "0.9"])
@pytest.mark.parametrize("bins", [False, True])
def test_a_set_with_fewer_rows_than_groups_is_split_without_them(client, test_size, bins):
    """20 rows with a test size of 0.1 have 2 test rows, and the 3 groups stopped the run (2026-12-29)."""
    draw = np.random.default_rng(0)
    frame = pd.DataFrame({"a": np.tile([0.1, 0.5, 0.9, 0.95], 5), "b": draw.normal(size=20)})
    frame["kind"] = np.resize(["x", "y", "z"], 20)
    frame["y"] = draw.normal(size=20)
    settings = dict(stratifyBool=True, testSize=test_size)
    if bins:
        settings.update(
            stratifyColumn=0, quantileBinDict={"quantile": 0, "bin": "0,0.3,0.6,1", "binsLabel": "low,mid,high"}
        )
        result = _run(client, frame, [0, 1], [3], "Ridge", **settings)
    else:
        result = _run(client, frame, [0, 1], [2], "RF_classifier", stratifyColumn=2, **settings)
    assert not result.get("error"), result.get("error")
    assert "split_without_strata" in [w["code"] for w in result["data_checks"]["warnings"]]


def test_the_rule_for_a_stratified_split_is_the_rule_of_scikit_learn():
    from sklearn.model_selection import train_test_split

    from python_scripts.preprocessing.splitting import can_stratify

    for rows in range(4, 25):
        for groups in (2, 3, 5):
            values = pd.Series(np.resize(list("vwxyz")[:groups], rows))
            for size in (0.05, 0.1, 0.25, 0.5, 0.8, 0.9):
                if not 0 < int(np.ceil(rows * size)) < rows:
                    continue
                try:
                    train_test_split(values, test_size=size, stratify=values, random_state=0)
                    works = True
                except ValueError:
                    works = False
                assert can_stratify(values, size) == works, (rows, groups, size)
