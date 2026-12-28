"""Categorical Naive Bayes with scaling set to None (reported 2026-12-23).

The model reads each feature value as a category code and counts the codes of the
training rows. A test row of wine.csv with a larger value than each training row gave
"index 1680 is out of bounds for axis 1 with size 1548" and the run failed.
"""

import io
import time
import uuid

import pandas as pd
import pytest

from app import app
from python_scripts.app_model_training import run_model_training
from python_scripts.models.classify_models.train_categorical_nb import MOST_CATEGORY_CODES, no_scaling_message
from python_scripts.preprocessing.progress_tracker import get_result, remove_tracker
from tests.unit.test_pipelines import BASE

WINE = "examples/wine.csv"


def _run(frame, **extra):
    n = len(frame.columns)
    store = {"data": frame}
    sid = f"categorical-nb-{uuid.uuid4().hex[:8]}"
    payload = dict(BASE, indicators=list(range(n - 1)), predictors=[n - 1], models="CategoricalNB_classifier")
    payload.update(extra)
    run_model_training(sid, payload, "store", lambda _s: store)
    result = get_result(sid)
    remove_tracker(sid)
    return result, store


def test_the_run_finishes_when_a_test_row_has_a_larger_code_than_the_training_rows():
    result, store = _run(pd.read_csv(WINE), scaler="none")
    assert "error" not in result, result.get("error")
    model = store["model"]
    # The table of counts has a place for the largest value of the file, 1680 in proline.
    assert min(model.n_categories_) >= 1681


def test_a_scaled_run_keeps_two_categories_for_each_column():
    result, store = _run(pd.read_csv(WINE), scaler="standard")
    assert "error" not in result, result.get("error")
    assert set(store["model"].n_categories_) == {2}


def test_a_value_below_zero_gives_a_message_that_names_the_column_and_the_settings():
    frame = pd.read_csv(WINE)
    frame.iloc[0, 0] = -1.0
    result, _ = _run(frame, scaler="none")
    assert result["error"] == no_scaling_message(f"The column '{frame.columns[0]}' has a value below 0.")
    assert "Gaussian Naive Bayes" in result["error"] and "Select a scaler" in result["error"]


def test_a_value_above_the_limit_of_codes_gives_a_message_and_no_large_table():
    frame = pd.read_csv(WINE)
    frame.iloc[0, 1] = MOST_CATEGORY_CODES * 2.5
    result, _ = _run(frame, scaler="none")
    assert result["error"].startswith("Categorical Naive Bayes with scaling set to None")
    assert f"The column '{frame.columns[1]}' has the value 250000" in result["error"]


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def test_a_new_row_with_a_code_above_the_training_file_gets_a_message_and_not_an_index_error(client):
    wine = pd.read_csv(WINE)
    n = len(wine.columns)
    data = io.BytesIO(wine.to_csv(index=False).encode())
    assert client.post("/upload", data={"file": (data, "wine.csv")}).status_code == 200
    chosen = {"indicators": list(range(n - 1)), "predictors": [n - 1], "stratify": 0, "outputType": "Categorical"}
    assert client.post("/preprocess", json=chosen).status_code == 200
    request = dict(BASE, indicators=list(range(n - 1)), predictors=[n - 1], models="CategoricalNB_classifier")
    run = client.post("/process", json=dict(request, scaler="none")).get_json()["session_id"]
    for _ in range(2400):
        if get_result(run) is not None:
            break
        time.sleep(0.25)
    assert "error" not in get_result(run), get_result(run)

    rows = wine.drop(columns=wine.columns[-1]).head(5)
    inside = client.post("/predict", data={"predictFile": (io.BytesIO(rows.to_csv(index=False).encode()), "a.csv")})
    assert inside.status_code == 200, inside.get_json()

    rows.iloc[0, -1] = 5000
    above = client.post("/predict", data={"predictFile": (io.BytesIO(rows.to_csv(index=False).encode()), "b.csv")})
    assert above.status_code == 400, above.get_json()
    assert "category code above the largest code of the training file" in above.get_json()["error"]
    assert "out of bounds" not in above.get_json()["error"]


def test_the_table_of_defaults_shows_the_empty_form_and_the_result_shows_the_fitted_value(client):
    """The number of categories comes from the file of a run, so the table of defaults has no number.

    The table builds the estimator on a frame of eight rows. With the value of that frame
    the table showed 9, a number of no run.
    """
    from python_scripts.estimator_params import built_estimator

    assert built_estimator("CategoricalNB_classifier").min_categories is None
    rows = {p["name"]: p for p in client.get("/model-defaults/CategoricalNB_classifier").get_json()["params"]}
    assert rows["min_categories"]["default"] is None
    result, store = _run(pd.read_csv(WINE), scaler="none")
    assert result["model_params"]["min_categories"] == store["model"].min_categories == 1681


def test_the_quantile_scaler_is_the_scaler_of_the_run():
    """Before 0.4.0 the run used the MinMax scaler and the records stated quantile."""
    from sklearn.preprocessing import MinMaxScaler, QuantileTransformer

    frame = pd.read_csv(WINE)
    result, store = _run(frame, scaler="quantile")
    assert "error" not in result, result.get("error")
    assert isinstance(store["X_scaler"], QuantileTransformer)
    result, store = _run(frame, scaler="minmax")
    assert isinstance(store["X_scaler"], MinMaxScaler) and store["X_scaler"].clip
