"""Calculations of the app compared with the same calculation written in scikit-learn.

Each test builds a small dataset on which a wrong calculation gives a different
number: recall differs from precision, the fold scores differ with and without the
scaler, and a median differs from a mean. The reference value comes from
scikit-learn or NumPy called directly in the test.
"""

import io
import uuid
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, TimeSeriesSplit, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from python_scripts import helpers
from python_scripts.preprocessing.calculate_all_metrics import (
    calculate_classification_metrics,
    calculate_regression_metrics,
)
from python_scripts.preprocessing.feature_selection import apply_feature_selection
from python_scripts.preprocessing.hyperparameter_search import apply_hyperparameter_search
from python_scripts.preprocessing.outlier_handling import apply_outlier_handling, get_cap_bounds
from python_scripts.preprocessing.split_fill import FillPlan
from python_scripts.preprocessing.splitting import SplitPlan
from tests.unit.test_pipelines import _train

warnings.filterwarnings("ignore")


@pytest.fixture(autouse=True)
def _short_shap(monkeypatch):
    monkeypatch.setenv("DIGITERRA_SHAP_MAX_SECONDS", "1")


# --- scores ------------------------------------------------------------------------


def _unbalanced_labels():
    """Three classes with unequal sizes and unequal errors, so recall is not precision."""
    y_true = np.array(["a"] * 12 + ["b"] * 6 + ["c"] * 4)
    y_pred = np.array(["a"] * 9 + ["b"] * 2 + ["c"] * 1 + ["b"] * 5 + ["c"] * 1 + ["c"] * 3 + ["a"] * 1)
    return y_true, y_pred


def test_recall_is_the_recall_of_scikit_learn_and_differs_from_precision():
    y_true, y_pred = _unbalanced_labels()
    scores = calculate_classification_metrics(y_true, y_pred, classes=np.array(["a", "b", "c"]))
    for average in ("macro", "micro", "weighted"):
        recall = recall_score(y_true, y_pred, average=average)
        precision = precision_score(y_true, y_pred, average=average)
        assert scores[f"recall_{average}"] == pytest.approx(recall)
        assert scores[f"precision_{average}"] == pytest.approx(precision)
    assert scores["recall_macro"] != pytest.approx(scores["precision_macro"])
    by_class_recall = recall_score(y_true, y_pred, average=None, labels=["a", "b", "c"])
    by_class_precision = precision_score(y_true, y_pred, average=None, labels=["a", "b", "c"])
    for position, name in enumerate(["a", "b", "c"]):
        assert scores["per_class"][f"recall_class_{name}"] == pytest.approx(by_class_recall[position])
        assert scores["per_class"][f"precision_class_{name}"] == pytest.approx(by_class_precision[position])
        assert by_class_recall[position] != pytest.approx(by_class_precision[position])


def test_r2_reads_the_measured_values_first_and_the_predictions_second():
    measured = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    predicted = np.array([1.5, 1.5, 3.5, 3.5, 5.5, 9.5])
    table = calculate_regression_metrics(measured, predicted, sigfig=8)
    reported = float(table.loc[table["Target"] == "Overall", "R²"].iloc[0])
    assert reported == pytest.approx(r2_score(measured, predicted), abs=1e-6)
    assert r2_score(measured, predicted) != pytest.approx(r2_score(predicted, measured), abs=1e-3)


def test_area_under_the_curve_reads_the_probability_column_of_the_second_class():
    rng = np.random.default_rng(3)
    y_true = np.array(["no"] * 30 + ["yes"] * 20)
    p_yes = np.clip(np.where(y_true == "yes", 0.7, 0.3) + rng.normal(0, 0.2, 50), 0.01, 0.99)
    y_score = np.column_stack([1 - p_yes, p_yes])
    y_pred = np.where(p_yes >= 0.5, "yes", "no")
    scores = calculate_classification_metrics(y_true, y_pred, y_score=y_score, classes=np.array(["no", "yes"]))
    reference = roc_auc_score(y_true == "yes", p_yes)
    assert reference > 0.8
    assert scores["roc_auc"] == pytest.approx(reference)


def test_area_under_the_curve_of_a_fitted_model_reads_its_probabilities_in_class_order():
    """Probabilities read in the reverse class order give one minus this area."""
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression

    X, y = make_classification(n_samples=240, n_features=4, n_informative=3, n_redundant=0, random_state=5)
    labels = np.where(y == 1, "yes", "no")
    model = LogisticRegression().fit(X[:160], labels[:160])
    X_test, y_test = X[160:], labels[160:]
    scores = calculate_classification_metrics(
        y_test, model.predict(X_test), classes=model.classes_, model=model, X_test=X_test
    )
    reference = roc_auc_score(y_test == "yes", model.predict_proba(X_test)[:, 1])
    assert reference > 0.8
    assert scores["roc_auc"] == pytest.approx(reference)


def test_area_under_the_curve_of_each_class_reads_the_column_of_that_class():
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression

    X, y = make_classification(
        n_samples=450, n_features=5, n_informative=4, n_redundant=0, n_classes=3, n_clusters_per_class=1, random_state=9
    )
    labels = np.array(["a", "b", "c"])[y]
    model = LogisticRegression().fit(X[:300], labels[:300])
    X_test, y_test = X[300:], labels[300:]
    scores = calculate_classification_metrics(
        y_test, model.predict(X_test), classes=model.classes_, model=model, X_test=X_test
    )
    probabilities = model.predict_proba(X_test)
    reference = [roc_auc_score(y_test == name, probabilities[:, i]) for i, name in enumerate(model.classes_)]
    reversed_order = [roc_auc_score(y_test == name, probabilities[:, 2 - i]) for i, name in enumerate(model.classes_)]
    assert abs(reference[0] - reversed_order[0]) > 0.2
    for position, name in enumerate(model.classes_):
        assert scores["per_class_roc_auc"][f"roc_auc_class_{name}"] == pytest.approx(reference[position])


# --- cross-validation --------------------------------------------------------------


def _summary_mean(summary, metric):
    return float(summary.loc[summary["Metric"] == metric, "Mean"].iloc[0])


def _run_cv(frame, features, model, scaler="none", folds=5, seed=11, **plans):
    path, summary = helpers.run_cross_validation(
        frame, features, ["y"], model, scaler, "KFold", folds, "No", None, seed, "regression", **plans
    )
    assert path is not None
    return summary


def _two_scale_frame():
    """One feature in units and one in thousands. The target follows the small feature."""
    rng = np.random.default_rng(8)
    small = rng.normal(0, 1, 120)
    large = rng.normal(0, 1000, 120)
    return pd.DataFrame({"small": small, "large": large, "y": 3 * small + rng.normal(0, 0.1, 120)})


def test_cross_validation_scales_the_features_inside_each_fold():
    frame = _two_scale_frame()
    summary = _run_cv(frame, ["small", "large"], KNeighborsRegressor(n_neighbors=3), scaler="standard")
    folds = KFold(n_splits=5, shuffle=True, random_state=11)
    scaled = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=3))])
    with_scaler = cross_validate(scaled, frame[["small", "large"]], frame["y"], scoring="r2", cv=folds)
    without = cross_validate(
        KNeighborsRegressor(n_neighbors=3), frame[["small", "large"]], frame["y"], scoring="r2", cv=folds
    )
    assert with_scaler["test_score"].mean() - without["test_score"].mean() > 0.3
    assert _summary_mean(summary, "r2") == pytest.approx(with_scaler["test_score"].mean())


def _repeated_sites_frame():
    """Thirty sites with four near-equal rows each, so a row's own site predicts the row."""
    rng = np.random.default_rng(21)
    site_x = rng.normal(0, 1, 30)
    site_y = rng.normal(0, 1, 30)
    rows = []
    for site in range(30):
        for _ in range(4):
            rows.append({"site": f"s{site}", "x": site_x[site] + rng.normal(0, 0.001), "y": site_y[site]})
    return pd.DataFrame(rows).sample(frac=1, random_state=4).reset_index(drop=True)


def test_cross_validation_of_a_grouped_run_keeps_each_group_in_one_fold():
    frame = _repeated_sites_frame()
    model = KNeighborsRegressor(n_neighbors=1)
    plan = SplitPlan(method="group", column="site")
    summary = _run_cv(frame, ["x"], model, split_plan=plan)
    grouped = cross_validate(
        model, frame[["x"]], frame["y"], scoring="r2", cv=GroupKFold(n_splits=5), groups=frame["site"].values
    )
    shuffled = cross_validate(
        model, frame[["x"]], frame["y"], scoring="r2", cv=KFold(n_splits=5, shuffle=True, random_state=11)
    )
    assert shuffled["test_score"].mean() > 0.9
    assert grouped["test_score"].mean() < 0.2
    assert _summary_mean(summary, "r2") == pytest.approx(grouped["test_score"].mean())


def _drifting_frame():
    """A target that follows the date, with rows stored in a mixed order."""
    rng = np.random.default_rng(13)
    t = np.arange(80)
    frame = pd.DataFrame({"t": t, "x": rng.normal(0, 1, 80), "y": 0.002 * t**2 + rng.normal(0, 0.3, 80)})
    return frame.sample(frac=1, random_state=2).reset_index(drop=True)


def test_cross_validation_of_a_time_ordered_run_tests_on_later_rows_only():
    frame = _drifting_frame()
    plan = SplitPlan(method="time", column="t")
    summary = _run_cv(frame, ["t", "x"], LinearRegression(), split_plan=plan)
    ordered = frame.sort_values("t", kind="stable")
    later = cross_validate(
        LinearRegression(),
        ordered[["t", "x"]],
        ordered["y"],
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=5),
    )
    shuffled = cross_validate(
        LinearRegression(),
        frame[["t", "x"]],
        frame["y"],
        scoring="neg_root_mean_squared_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=11),
    )
    forward_error = -later["test_score"].mean()
    assert forward_error > 1.2 * -shuffled["test_score"].mean()
    assert _summary_mean(summary, "rmse") == pytest.approx(forward_error)


def test_cross_validation_fills_blanks_with_the_median_of_each_fold():
    rng = np.random.default_rng(17)
    skewed = np.exp(rng.normal(0, 1.5, 100))
    frame = pd.DataFrame({"x": skewed, "y": np.log(skewed) + rng.normal(0, 0.05, 100)})
    frame.loc[frame.index[::3], "x"] = np.nan
    plan = FillPlan(nan_strategy="median", nan_columns=["x"])
    summary = _run_cv(frame, ["x"], LinearRegression(), fill_plan=plan)
    folds = KFold(n_splits=5, shuffle=True, random_state=11)
    scores = {}
    for strategy in ("median", "mean"):
        pipe = Pipeline([("fill", SimpleImputer(strategy=strategy)), ("model", LinearRegression())])
        scores[strategy] = cross_validate(pipe, frame[["x"]], frame["y"], scoring="r2", cv=folds)["test_score"].mean()
    assert abs(scores["median"] - scores["mean"]) > 0.01
    assert _summary_mean(summary, "r2") == pytest.approx(scores["median"])


# --- hyperparameter search ---------------------------------------------------------


def test_the_search_scores_each_setting_on_shuffled_folds():
    """The file is sorted by target, so unshuffled folds test on values outside the training range."""
    rng = np.random.default_rng(29)
    x = np.sort(rng.normal(0, 1, 90))
    X = pd.DataFrame({"x": x, "noise": rng.normal(0, 1, 90)})
    y = pd.Series(2 * x + rng.normal(0, 0.2, 90))
    grid = {"alpha": [0.01, 100.0]}
    search = apply_hyperparameter_search(
        Ridge(), X, y, "grid", param_grid=grid, cv_folds=3, scoring="r2", problem_type="regression", seed=6
    )
    shuffled = GridSearchCV(Ridge(), grid, cv=KFold(n_splits=3, shuffle=True, random_state=6), scoring="r2").fit(X, y)
    in_file_order = GridSearchCV(Ridge(), grid, cv=KFold(n_splits=3), scoring="r2").fit(X, y)
    assert np.abs(shuffled.cv_results_["mean_test_score"] - in_file_order.cv_results_["mean_test_score"]).max() > 0.1
    assert search.cv_results_["mean_test_score"] == pytest.approx(shuffled.cv_results_["mean_test_score"])


# --- fill, outlier rule, feature selection -----------------------------------------


def test_a_median_fill_stores_the_median_of_the_training_rows():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 500.0, np.nan], "b": [0.0, 0.0, 2.0, 4.0, 90.0, 6.0]})
    plan = FillPlan(nan_strategy="median", nan_columns=["a"], zero_strategy="median", zero_columns=["b"]).fit(train)
    assert plan.nan_fills["a"] == pytest.approx(np.nanmedian(train["a"]))
    assert plan.nan_fills["a"] != pytest.approx(np.nanmean(train["a"]))
    non_zero = train.loc[train["b"] != 0, "b"]
    assert plan.zero_fills["b"] == pytest.approx(non_zero.median())
    assert plan.zero_fills["b"] != pytest.approx(non_zero.mean())
    by_mean = FillPlan(nan_strategy="mean", nan_columns=["a"]).fit(train)
    assert by_mean.nan_fills["a"] == pytest.approx(np.nanmean(train["a"]))


def test_a_run_with_a_median_fill_stores_the_median_of_its_training_rows():
    rng = np.random.default_rng(41)
    skewed = np.exp(rng.normal(0, 1.5, 150))
    frame = pd.DataFrame({"x": skewed, "z": rng.normal(0, 1, 150), "y": np.log(skewed) + rng.normal(0, 0.1, 150)})
    frame.loc[frame.index[::5], "x"] = np.nan
    store = {"data": frame}
    result, _ = _train(store, None, [0, 1], [2], "Linear", dropMissing="indicator", imputeStrategy="median")
    stored = store["impute_fill_values"]["x"]
    assert abs(float(np.nanmedian(frame["x"])) - float(np.nanmean(frame["x"]))) > 1.0
    # The fill comes from the training rows alone, so the value lies near the median of the file.
    assert abs(stored - float(np.nanmedian(frame["x"]))) < 0.5
    assert abs(stored - float(np.nanmean(frame["x"]))) > 0.5
    assert result["train_n"] == 120


def _frame_with_one_far_value():
    """Quartiles 25 and 75 give limits of -50 and 150 at a factor of 1.5, and -125 and 225 at 3."""
    values = np.arange(0, 101, dtype=float)
    train = pd.DataFrame({"a": np.append(values, 200.0), "b": np.append(values[::-1], 50.0)})
    test = pd.DataFrame({"a": [10.0, 210.0], "b": [20.0, 30.0]})
    return train, test


def test_the_interquartile_rule_removes_a_value_past_one_and_a_half_ranges():
    train, test = _frame_with_one_far_value()
    q1, q3 = train["a"].quantile(0.25), train["a"].quantile(0.75)
    upper = q3 + 1.5 * (q3 - q1)
    assert upper < 200.0 < q3 + 3 * (q3 - q1)
    kept, test_out, mask = apply_outlier_handling(train, test, method="IQR", action="remove")
    assert list(np.flatnonzero(~np.asarray(mask))) == [101]
    assert len(kept) == 101
    assert len(test_out) == 2


def test_the_interquartile_rule_caps_at_one_and_a_half_ranges():
    train, test = _frame_with_one_far_value()
    q1, q3 = train["a"].quantile(0.25), train["a"].quantile(0.75)
    upper = q3 + 1.5 * (q3 - q1)
    capped, test_out, _ = apply_outlier_handling(train, test, method="IQR", action="cap")
    assert capped["a"].max() == pytest.approx(upper)
    assert test_out["a"].max() == pytest.approx(upper)
    bounds = get_cap_bounds()
    assert bounds is not None


def _selection_frame():
    """The target follows column c. Read in reverse row order, the target follows column a."""
    rng = np.random.default_rng(55)
    n = 80
    c = rng.normal(0, 1, n)
    y = 2 * c + rng.normal(0, 0.1, n)
    a = y[::-1] + rng.normal(0, 0.1, n)
    X = pd.DataFrame({"a": a, "b": rng.normal(0, 1, n), "c": c})
    return X, pd.Series(y, name="y")


def test_feature_selection_scores_each_feature_with_the_target_of_the_same_row():
    from sklearn.feature_selection import SelectKBest, f_regression

    X, y = _selection_frame()
    reference = SelectKBest(score_func=f_regression, k=1).fit(X, y)
    assert list(X.columns[reference.get_support()]) == ["c"]
    reversed_target = SelectKBest(score_func=f_regression, k=1).fit(X, y.values[::-1])
    assert list(X.columns[reversed_target.get_support()]) == ["a"]
    train, test, selector = apply_feature_selection(X.iloc[:60], X.iloc[60:], y.iloc[:60], "SelectKBest", 1)
    assert selector is not None
    assert list(train.columns) == ["c"]
    assert list(test.columns) == ["c"]


def test_a_run_with_feature_selection_keeps_the_feature_that_follows_the_target():
    rng = np.random.default_rng(63)
    n = 200
    signal = rng.normal(0, 1, n)
    frame = pd.DataFrame(
        {
            "n1": rng.normal(0, 1, n),
            "signal": signal,
            "n2": rng.normal(0, 1, n),
            "y": 3 * signal + rng.normal(0, 0.2, n),
        }
    )
    store = {"data": frame}
    result, _ = _train(
        store,
        None,
        [0, 1, 2],
        [3],
        "Linear",
        modelingMode="advanced",
        featureSelectionMethod="SelectKBest",
        featureSelectionK=1,
    )
    names = _find_list(result, "selected_features")
    assert names == ["signal"], result.get("feature_selection_info")


def _find_list(node, key):
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key and isinstance(value, list):
                return value
            inner = _find_list(value, key)
            if inner is not None:
                return inner
    return None


# --- bundle ------------------------------------------------------------------------


def test_a_reloaded_bundle_fills_a_blank_with_the_value_of_the_training_run(monkeypatch):
    """Without the fill values the reloaded model has no number for the blank cell."""
    from app import app
    from core.state import get_session_storage
    from tests.unit.test_bundle import DIABETES, _train_in_session

    app.config["TESTING"] = True
    client = app.test_client()
    first = uuid.uuid4().hex
    _train_in_session(first, {"dropMissing": "indicator", "imputeStrategy": "median"})
    fills = dict(get_session_storage(first)["impute_fill_values"])
    assert fills

    rows = pd.read_csv(DIABETES).iloc[:6, :-1].astype(object)
    rows.iloc[2, 2] = ""
    rows.iloc[4, 0] = ""
    payload = rows.to_csv(index=False).encode()

    def predict():
        answer = client.post("/predict", data={"predictFile": (io.BytesIO(payload), "rows.csv")})
        assert answer.status_code == 200, answer.get_json()
        table = pd.read_csv(io.BytesIO(client.get("/download/" + answer.get_json()["results_file"]).data))
        column = next(c for c in table.columns if c.startswith("Predicted_"))
        return table[column].tolist()

    client.set_cookie("digiterra_session", first)
    from_training_session = predict()
    bundle = client.get("/export-bundle")
    assert bundle.status_code == 200, bundle.get_json()
    from python_scripts.reporting.bundle import read_manifest

    recorded = read_manifest(io.BytesIO(bundle.data))["preprocessing"]["impute_fill_values"]
    assert recorded == pytest.approx(fills)

    second = uuid.uuid4().hex
    client.set_cookie("digiterra_session", second)
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    loaded = client.post("/import-bundle", data={"bundle": (io.BytesIO(bundle.data), "b.zip")})
    assert loaded.status_code == 200, loaded.get_json()
    assert get_session_storage(second)["impute_fill_values"] == pytest.approx(fills)
    from_bundle = predict()
    assert len(from_bundle) == 6
    assert not np.isnan(from_bundle).any()
    assert from_bundle == pytest.approx(from_training_session)


# --- lower limit of the interquartile rule, probability columns of a prediction file ---


def _frame_with_one_low_value():
    """Quartiles 25 and 75 give a lower limit of -50 at a factor of 1.5, and -125 at 3."""
    values = np.arange(0, 101, dtype=float)
    train = pd.DataFrame({"a": np.append(values, -100.0), "b": np.append(values[::-1], 50.0)})
    test = pd.DataFrame({"a": [10.0, -110.0], "b": [20.0, 30.0]})
    return train, test


def test_the_interquartile_rule_removes_a_value_below_the_lower_limit():
    train, test = _frame_with_one_low_value()
    q1, q3 = train["a"].quantile(0.25), train["a"].quantile(0.75)
    lower = q1 - 1.5 * (q3 - q1)
    assert q1 - 3 * (q3 - q1) < -100.0 < lower
    kept, _test_out, mask = apply_outlier_handling(train, test, method="IQR", action="remove")
    assert list(np.flatnonzero(~np.asarray(mask))) == [101]
    assert kept["a"].min() == 0.0


def test_the_interquartile_rule_caps_at_the_lower_limit():
    train, test = _frame_with_one_low_value()
    q1, q3 = train["a"].quantile(0.25), train["a"].quantile(0.75)
    lower = q1 - 1.5 * (q3 - q1)
    capped, test_out, _ = apply_outlier_handling(train, test, method="IQR", action="cap")
    assert capped["a"].min() == pytest.approx(lower)
    assert test_out["a"].min() == pytest.approx(lower)
    assert capped["a"].max() == 100.0


def test_each_probability_column_of_a_prediction_file_has_the_name_of_its_class():
    """Probability columns in another order put the highest probability under another class."""
    from sklearn.linear_model import LogisticRegression

    from python_scripts import config

    iris = pd.read_csv("examples/iris.csv")
    features = list(iris.columns[:4])
    labels = iris[iris.columns[4]].astype(str)
    model = LogisticRegression(max_iter=500).fit(iris[features].to_numpy(), labels)
    token = config.set_session_scope(uuid.uuid4().hex)
    try:
        helpers.prediction(
            iris[features].copy(),
            best_model=model,
            training_features=features,
            X_scaler=None,
            y_scaler=None,
            feature_order=features,
            target_names=["species"],
            model_type="classification",
        )
        written = pd.read_csv(config.VIS_DIR.current() / "predictions.csv")
    finally:
        config.reset_session_scope(token)
    reference = model.predict_proba(iris[features].to_numpy())
    assert len(set(model.classes_)) == 3
    for position, name in enumerate(model.classes_):
        assert written[f"probability_{name}"].to_numpy() == pytest.approx(reference[:, position], abs=1e-6)
    columns = [f"probability_{name}" for name in model.classes_]
    highest = written[columns].idxmax(axis=1).str.replace("probability_", "", regex=False)
    assert (highest == written["Predicted_species"].astype(str)).all()
    assert written["max_probability"].to_numpy() == pytest.approx(reference.max(axis=1), abs=1e-6)
