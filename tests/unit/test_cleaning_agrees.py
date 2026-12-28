"""The settings for blanks, zeros and outliers do the same in training, prediction and the folds.

Each test repeats a problem that a check of random settings found on 2026-12-28. The
runs go through the functions of the app, and the expected values come from the table.
"""

import io
import uuid

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import OrthogonalMatchingPursuit, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

from core.flask_app import app
from core.helpers import normalize_predict_preprocess_mode, read_table_bounded
from core.state import get_session_storage
from python_scripts import config, helpers
from python_scripts.app_exploration import handle_auto_detect_nan_zeros
from python_scripts.preprocessing.learning_curve import learning_curve_values
from python_scripts.preprocessing.model_comparison import compare_candidates
from python_scripts.preprocessing.outlier_handling import apply_outlier_handling, binary_columns
from python_scripts.preprocessing.progress_tracker import get_result, remove_tracker
from python_scripts.preprocessing.split_fill import FillPlan, FoldFill
from python_scripts.preprocessing.utilities import class_target
from tests.unit.test_pipelines import BASE


def _table(n=100):
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(10, 3, (n, 4)), columns=["a", "b", "c", "e"]).round(3)
    frame["y"] = (3 * frame.a - 2 * frame.b + frame.c + rng.normal(0, 1, n)).round(3) + 40
    frame["z"] = (frame.a + 5 * frame.e + rng.normal(0, 1, n)).round(3)
    return frame


def _run(frame, features, targets, model="Ridge", **settings):
    """Train in a session of the app. Returns (client, store, result, output folder)."""
    from python_scripts.app_model_training import run_model_training

    sid = uuid.uuid4().hex
    store = get_session_storage(sid)
    store.clear()
    store["data"] = frame.copy()
    names = list(frame.columns)
    payload = dict(BASE, indicators=[names.index(c) for c in features], predictors=[names.index(c) for c in targets])
    payload.update(models=model, seedValue=42, sigfig=6)
    payload.update(settings)
    token = config.set_session_scope(sid)
    try:
        run_model_training(sid, payload, sid, get_session_storage)
        result = get_result(sid)
        folder = config.VIS_DIR.current()
    finally:
        config.reset_session_scope(token)
    remove_tracker(sid)
    client = app.test_client()
    client.set_cookie("digiterra_session", sid)
    return client, store, result, folder


def _predict(client, folder, frame):
    r = client.post("/predict", data={"predictFile": (io.BytesIO(frame.to_csv(index=False).encode()), "new.csv")})
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    return body, pd.read_csv(folder / body.get("results_file", "predictions.csv"))


@pytest.mark.parametrize("constant", ["0", "0.01"])
def test_a_constant_fill_keeps_the_rows_and_fills_them_with_the_constant(constant):
    frame = _table()
    frame.loc[:29, "a"] = np.nan
    _, store, result, _ = _run(frame, ["a", "b"], ["y"], dropMissing="indicator", imputeStrategy=constant)
    assert int(result["train_n"]) + int(result["test_n"]) == 100
    assert store["impute_fill_values"] == {"a": float(constant), "b": float(constant)}
    # The model equals one that scikit-learn fits on the filled rows.
    filled = frame.fillna({"a": float(constant)})
    train, test = train_test_split(np.arange(100), test_size=0.2, random_state=42)
    x = StandardScaler().fit(filled.loc[train, ["a", "b"]])
    model = Ridge().fit(x.transform(filled.loc[train, ["a", "b"]]), filled.y[train])
    expected = r2_score(filled.y[test], model.predict(x.transform(filled.loc[test, ["a", "b"]])))
    assert float(result["valscore"]) == pytest.approx(expected, abs=2e-6)


def test_a_setting_for_the_targets_only_leaves_the_features_of_new_rows_alone():
    assert normalize_predict_preprocess_mode("target") == "none"
    assert normalize_predict_preprocess_mode("indicatorAndTarget") == "indicator"
    assert normalize_predict_preprocess_mode("all") == "all"
    frame = _table()
    frame.loc[::4, "a"] = 0.0
    client, _, _, folder = _run(frame, ["a", "b"], ["y"], dropZero="target", zeroHandle="mean")
    almost = frame.assign(a=frame.a.where(frame.a != 0, 1e-9))
    first = _predict(client, folder, frame)[1]["Predicted_y"]
    second = _predict(client, folder, almost)[1]["Predicted_y"]
    np.testing.assert_allclose(first, second, atol=1e-6)


@pytest.mark.parametrize(
    "settings",
    [
        dict(dropMissing="all", imputeStrategy="0.01"),
        dict(dropMissing="all", imputeStrategy="mean"),
        dict(dropMissing="all", imputeStrategy="none"),
        dict(dropZero="all", zeroHandle="mean"),
        dict(dropZero="all", zeroHandle="drop"),
    ],
    ids=["fill 0.01", "fill mean", "remove blanks", "zeros to mean", "remove zeros"],
)
@pytest.mark.parametrize("column", ["y", "y_measured"])
def test_the_measured_target_of_new_rows_is_not_cleaned(settings, column):
    """Each row gets a prediction, and only the rows with a measured value are scored."""
    frame = _table()
    client, _, _, folder = _run(frame, ["a", "b"], ["y"], **settings)
    new = frame[["a", "b", "y", "c"]].copy()
    new.loc[:19, "y"] = np.nan
    new.loc[20:24, "y"] = 0.0
    new = new.rename(columns={"y": column})
    body, written = _predict(client, folder, new)
    assert len(written) == 100 and written["Predicted_y"].notna().all()
    assert written[column].isna().sum() == 20 and (written[column] == 0).sum() == 5
    assert list(written.columns[:4]) == ["a", "b", column, "c"]
    assert body["check"]["n"] == 80 and body["check"]["dropped"] == 20


ORDERS = [
    dict(imputeStrategy="median", zeroHandle="median"),
    dict(imputeStrategy="median", zeroHandle="0.01"),
    dict(imputeStrategy="mode", zeroHandle="mean"),
    dict(imputeStrategy="median", zeroHandle="drop"),
    dict(imputeStrategy="0", zeroHandle="mean"),
]


@pytest.mark.parametrize("settings", ORDERS, ids=lambda s: f"{s['imputeStrategy']}-{s['zeroHandle']}")
def test_a_blank_and_a_zero_get_the_same_values_in_training_and_prediction(settings):
    """The median of a column with many zeros is 0. Training kept it, and prediction replaced it."""
    frame = _table()
    frame["b"] = [0, 0, 0, 1, 2] * 20
    frame.loc[::9, "b"] = np.nan
    frame["y"] = 5 * frame.b.fillna(0) + frame.a
    client, _, result, folder = _run(
        frame, ["a", "b"], ["y"], dropMissing="indicator", dropZero="indicator", **settings
    )
    body, written = _predict(client, folder, frame)
    # The rows of the run, by the rule of the run, and the test rows of the split.
    kept = np.arange(100)
    if settings["zeroHandle"] == "drop":
        kept = np.flatnonzero((frame.b != 0).to_numpy())
    assert len(written) == len(kept)
    _, test = train_test_split(np.arange(len(kept)), test_size=0.2, random_state=42)
    score = r2_score(frame.y.to_numpy()[kept][test], written["Predicted_y"].to_numpy()[test])
    assert score == pytest.approx(float(result["valscore"]), abs=1e-3)


def test_a_statistic_is_filled_in_after_the_zeros_without_a_plan_too():
    frame = pd.DataFrame({"b": [0.0, 0.0, 0.0, 4.0, 8.0, np.nan]})
    plan = FillPlan("median", ["b"], "mean", ["b"]).fit(frame)
    out = helpers.preprocess_data(
        frame,
        indicator_cols=["b"],
        drop_missing="indicator",
        impute_strategy="median",
        drop_zero="indicator",
        zero_handle="mean",
    )
    assert out["b"].tolist() == [6.0, 6.0, 6.0, 4.0, 8.0, 0.0]
    assert plan.transform(frame)["b"].tolist() == out["b"].tolist()


def _folds_by_hand(frame, fill):
    scores = []
    for train, test in KFold(3, shuffle=True, random_state=42).split(frame):
        x_train, x_test = fill(frame.iloc[train][["a", "b"]], frame.iloc[test][["a", "b"]])
        scaler = StandardScaler().fit(x_train)
        model = Ridge().fit(scaler.transform(x_train), frame.y.iloc[train])
        scores.append(r2_score(frame.y.iloc[test], model.predict(scaler.transform(x_test))))
    return float(np.mean(scores))


def _zeros_to_mean(x_train, x_test):
    mean = x_train.b[x_train.b != 0].mean()
    return tuple(x.assign(b=x.b.where(x.b != 0, mean)) for x in (x_train, x_test))


def _with_zeros():
    frame = _table()
    frame.loc[::4, "b"] = 0.0
    return frame


def test_cross_validation_replaces_zeros_in_each_fold(monkeypatch, tmp_path):
    """The folds had the zeros of the file, also when the run replaced them with a mean."""
    monkeypatch.setattr(helpers, "write_cross_validation_results", lambda *a, **k: tmp_path / "cv.xlsx")
    frame = _with_zeros()
    plan = FillPlan(zero_strategy="mean", zero_columns=["b"])
    _, summary = helpers.run_cross_validation(
        frame, ["a", "b"], ["y"], Ridge(), "standard", "KFold", 3, "No", [], 42, "regression", fill_plan=plan
    )
    mean = dict(zip(summary["Metric"].str.lower(), summary["Mean"], strict=True))["r2"]
    assert mean == pytest.approx(_folds_by_hand(frame, _zeros_to_mean), abs=1e-9)
    assert mean != pytest.approx(_folds_by_hand(frame, lambda *x: x), abs=1e-3)


def test_the_comparison_and_the_learning_curve_replace_zeros_too():
    frame = _with_zeros()
    plan = FillPlan(zero_strategy="mean", zero_columns=["b"])
    compared = compare_candidates(
        frame[["a", "b"]],
        frame["y"],
        "regression",
        StandardScaler(),
        candidates=["Ridge"],
        seeds=1,
        folds=3,
        fill_plan=plan,
    )
    expected = _folds_by_hand(frame, _zeros_to_mean)
    assert np.mean(compared["scores"]["Ridge"]) == pytest.approx(expected, abs=1e-9)
    curves = [
        learning_curve_values(
            frame, frame.index, ["a", "b"], ["y"], Ridge(), "standard", "No", [], 42, "regression", fill_plan=p
        )["points"][-1]["validation"]
        for p in (None, plan)
    ]
    assert curves[0] != pytest.approx(curves[1], abs=1e-3)


def test_the_zeros_of_a_target_are_replaced_in_the_folds_as_in_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(helpers, "write_cross_validation_results", lambda *a, **k: tmp_path / "cv.xlsx")
    frame = _table()
    frame.loc[::10, "y"] = 0.0
    plan = FillPlan(zero_strategy="mean", zero_columns=["y"]).fit(frame.iloc[:80])
    arguments = (["a", "b"], ["y"], Ridge(), "standard", "KFold", 3, "No", [], 42, "regression")
    _, summary = helpers.run_cross_validation(frame, *arguments, fill_plan=plan)
    replaced = frame.assign(y=frame.y.where(frame.y != 0, plan.zero_fills["y"]))
    _, expected = helpers.run_cross_validation(replaced, *arguments)
    pd.testing.assert_frame_equal(summary, expected)


def test_a_column_that_is_blank_in_a_whole_fold_does_not_stop_the_fold():
    step = FoldFill("mean", ("a",)).fit(pd.DataFrame({"a": [np.nan, np.nan]}))
    assert step.transform(pd.DataFrame({"a": [np.nan, 3.0]}))["a"].tolist() == [0.0, 3.0]


@pytest.mark.parametrize("scaler", ["none", "standard", "robust", "minmax", "quantile"])
@pytest.mark.parametrize("method", ["IQR", "ZScore"])
@pytest.mark.parametrize("action", ["cap", "remove"])
def test_outlier_handling_keeps_the_encoded_categories_with_each_scaler(scaler, method, action):
    frame = _table()
    frame["site"] = [["A", "B", "C", "D", "E"][i % 5] for i in range(100)]
    frame["y"] = frame.a + 10 * (frame.site == "A") - 10 * (frame.site == "B")
    _, _, result, _ = _run(
        frame,
        ["a", "b", "site"],
        ["y"],
        scaler=scaler,
        useTransformer="Yes",
        transformerCols=[6],
        outlierMethod=method,
        outlierAction=action,
    )
    assert float(result["valscore"]) > 0.9
    assert int(result["outlier_info"]["n_outliers"]) < 20


def test_binary_columns_are_read_before_scaling():
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"x": rng.normal(size=60), "site_A": [1.0] * 6 + [0.0] * 54})
    scaled = pd.DataFrame(StandardScaler().fit_transform(raw), columns=raw.columns)
    assert binary_columns(raw) == ["site_A"] and binary_columns(scaled) == []
    capped, _, _ = apply_outlier_handling(scaled, scaled, method="IQR", action="cap", binary=binary_columns(raw))
    assert capped["site_A"].tolist() == scaled["site_A"].tolist()


def _workbook(tmp_path, frame):
    path = tmp_path / "t.xlsx"
    frame.to_excel(path, index=False)
    return str(path)


@pytest.mark.parametrize("max_cells", [0, 1000])
def test_a_text_id_of_a_workbook_keeps_its_zeros(tmp_path, max_cells):
    frame = pd.DataFrame({"id": ["007", "7", None, "010"], "n": [1, 2, 3, 4], "x": [0.5, 0.05, None, 10]})
    out = read_table_bounded(_workbook(tmp_path, frame), max_cells=max_cells)
    assert out["id"].tolist()[:2] == ["007", "7"] and out["id"].iloc[3] == "010" and pd.isna(out["id"].iloc[2])
    assert pd.api.types.is_integer_dtype(out["n"]) and out["x"].iloc[1] == 0.05


def test_numbers_of_a_workbook_stay_numbers(tmp_path):
    import openpyxl

    frame = pd.DataFrame({"a": [0, 7, 100], "b": [0.5, 0.05, 0.0], "c": ["7", "8", "9"]})
    path = _workbook(tmp_path, frame)
    book = openpyxl.load_workbook(path)
    for row in range(2, 5):
        book.active.cell(row, 1).number_format = "000"  # shown as 007, stored as 7
    book.save(path)
    out = read_table_bounded(path)
    assert all(pd.api.types.is_numeric_dtype(kind) for kind in out.dtypes), out.dtypes


def test_each_target_has_its_combined_graphic():
    _, _, _, folder = _run(_table(), ["a", "b"], ["y", "z"])
    assert (folder / "target_plot_1.png").is_file() and (folder / "target_plot_2.png").is_file()
    assert (folder / "target_plot_1.png").read_bytes() != (folder / "target_plot_2.png").read_bytes()


@pytest.mark.parametrize("model, target", [("Ridge", "y"), ("Logistic_classifier", "flag")])
def test_a_bayesian_search_states_the_settings_of_the_reported_model(model, target):
    pytest.importorskip("skopt")
    frame = _table()
    frame["flag"] = np.where(frame.y > frame.y.median(), "high", "low")
    _, store, result, _ = _run(
        frame, ["a", "b"], [target], model, hyperparameterSearch="bayesian", searchNIter=6, searchCVFolds=3
    )
    settings = result["model_params"]
    assert "search_spaces" not in settings and "n_iter" not in settings
    assert set(settings) == set(store["model"].best_estimator_.get_params())


def test_a_true_false_target_with_a_blank_is_cross_validated():
    frame = _table()
    frame["flag"] = (frame.a + frame.b > 20).astype(object)
    frame.loc[3, "flag"] = np.nan
    settings = dict(crossValidationType="StratifiedKFold", crossValidationFolds=3, learningCurve=True)
    _, _, result, folder = _run(frame, ["a", "b"], ["flag"], "Logistic_classifier", **settings)
    assert "error" not in result, result
    # The result has the scores of the folds, and so do the model card and the workbook.
    assert result["cross_validation_summary"][0]["Mean"] > 0.8
    assert "<h2>Cross-validation</h2>" in (folder / "model_card.html").read_text()
    assert "Cross Validation" in pd.ExcelFile(folder / "model_performance.xlsx").sheet_names
    # The row with the blank target is not in the run, so no warning counts a class "nan".
    warnings = " ".join(w["message"] for w in result["data_checks"]["warnings"])
    assert "'nan'" not in warnings


def test_class_labels_of_one_kind_stay_as_they_are():
    for labels in (pd.Series(["b", "a"]), pd.Series([1, 2]), pd.Series([1.0, 2.0]), pd.Series([True, False])):
        assert class_target(labels) is labels
    assert class_target(pd.Series([10.5, 2.5, 10.5])).tolist() == [1, 0, 1]
    assert class_target(pd.Series([True, False], dtype=object)).tolist() == [1, 0]


def test_a_category_with_the_name_of_another_column_trains_and_predicts():
    frame = _table().rename(columns={"a": "site_A"})
    frame["site"] = ["A", "B"] * 50
    frame["y"] = frame.site_A + 10 * (frame.site == "A")
    client, store, result, folder = _run(
        frame, ["site_A", "b", "site"], ["y"], useTransformer="Yes", transformerCols=[6]
    )
    assert "error" not in result, result
    names = store["model"]._digiterra_feature_names
    assert names == ["site_A", "b", "site_A (category)", "site_B"]
    _, written = _predict(client, folder, frame)
    assert r2_score(frame.y, written["Predicted_y"]) > 0.99


def test_a_column_outside_the_table_is_refused_by_its_letter():
    body, status = handle_auto_detect_nan_zeros({"data": _table()}, {"indicators": [25], "predictors": [4]})
    assert status == 400 and "column Z" in body["error"]


def test_a_class_without_a_test_row_has_no_curve_and_no_nan(monkeypatch, tmp_path):
    from python_scripts.plotting import bundles

    shown = {}
    monkeypatch.setattr(
        bundles,
        "_save_graphic",
        lambda fig, path, pdf: shown.update({path.name: [t.get_text() for t in fig.axes[0].get_legend().get_texts()]}),
    )
    truth = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]])
    score = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.6, 0.3, 0.1], [0.3, 0.6, 0.1]])
    bundles._plot_precision_recall_per_class(truth, score, ["low", "mid", "high"], "Model", None)
    legend = shown["precision_recall_curve.png"]
    assert legend == ["low (AP=1.000)", "mid (AP=1.000)", "high (not in the test rows)"]
    assert bundles._why_no_curve([1, 1]) == "the only class in the test rows"


def test_the_scores_of_one_cluster_are_named_as_not_defined():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(0, 0.01, (60, 3)), columns=["a", "b", "c"])
    _, _, result, folder = _run(
        frame, ["a", "b", "c"], [], "dbscan", outputType="Cluster", scaler="none", estimatorParams={"eps": 5.0}
    )
    assert "error" not in result, result
    assert result["train_silhouette"] == "not defined (one cluster, or one row in each cluster)"
    card = (folder / "model_card.html").read_text()
    assert "not defined (one cluster, or one row in each cluster)" in card and ">nan<" not in card


def test_orthogonal_matching_pursuit_with_one_feature_and_two_targets_says_why():
    frame = _table()
    with pytest.raises(ValueError):
        OrthogonalMatchingPursuit().fit(frame[["a"]], frame[["y", "z"]]).predict(frame[["a"]])
    for settings in (
        dict(features=["a"]),
        dict(features=["a", "b"], featureSelectionMethod="RFE", featureSelectionK=1),
    ):
        settings = dict(settings)
        _, _, result, _ = _run(frame, settings.pop("features"), ["y", "z"], "OMP", **settings)
        assert "two or more features" in result["error"] and "matmul" not in result["error"]
