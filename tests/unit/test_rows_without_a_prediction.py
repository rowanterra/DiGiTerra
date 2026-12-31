"""Rows that the settings of the run leave out of a prediction file are named (2026-12-28)."""

import io

import numpy as np
import pandas as pd
import pytest

from tests.unit.test_features_2026_12_19 import _request
from tests.unit.test_two_tabs import SELECTED, _file, _finish, _numbers, two_tabs  # noqa: F401


@pytest.fixture
def client(two_tabs):  # noqa: F811
    return two_tabs[0]


def _predict(client, frame, text=None):
    sent = (text or frame.to_csv(index=False)).encode()
    answer = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(sent), "new.csv")},
        content_type="multipart/form-data",
    )
    assert answer.status_code == 200, answer.get_json()
    result = answer.get_json()
    return result, pd.read_csv(io.BytesIO(client.get("/download/" + result["results_file"]).data))


@pytest.mark.parametrize("rule", ["blank", "zero"])
def test_the_rows_that_are_left_out_are_counted_and_the_others_have_their_file_row(client, rule):
    settings = {"dropMissing": "indicator"} if rule == "blank" else {"dropZero": "indicator", "zeroHandle": "drop"}
    client.post("/upload", **_file(_numbers()))
    assert client.post("/preprocess", json=SELECTED).status_code == 200
    run = _finish(client, client.post("/process", json=_request([0, 1, 2], [3], "Ridge", **settings)))
    assert "error" not in run, run

    new = _numbers()[["a", "b", "c"]].head(10)
    result, whole = _predict(client, new)
    assert "file_row" not in whole.columns and len(whole) == 10
    assert not any("no prediction" in note for note in result["prediction_notes"])

    new.loc[[2, 5], "b"] = np.nan if rule == "blank" else 0.0
    result, part = _predict(client, new)
    note = next(n for n in result["prediction_notes"] if "no prediction" in n)
    assert note.startswith("2 of 10 rows have no prediction") and f"a row with a {rule} in a feature" in note
    assert list(part["file_row"]) == [2, 3, 5, 6, 8, 9, 10, 11], "row 1 of the file has the names"
    np.testing.assert_allclose(part["a"], new["a"].drop([2, 5]))

    # A blank line in the file moves the rows below it, as a spreadsheet program shows them.
    lines = new.to_csv(index=False).splitlines()
    result, part = _predict(client, None, "\n".join([*lines[:2], "", *lines[2:]]))
    assert list(part["file_row"]) == [2, 4, 6, 7, 9, 10, 11, 12]
