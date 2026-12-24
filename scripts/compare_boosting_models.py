"""Compare the LightGBM and CatBoost models of the boosting add-on with the boosting models of the base install.

Every model takes the settings of an empty form (the defaults of its library, with
the fold seed), is fitted on the same folds, and is scored on the held-out rows. The
script writes the score of each fold, a summary table and a text report. A second
pass tunes Gradient Boosting, LightGBM and CatBoost on the small tables with the
randomized search and the grids of the application.

    python scripts/compare_boosting_models.py --out docs/boosting_addon_comparison_2026-12-24
    python scripts/compare_boosting_models.py --out OUT --amd-regression A.csv --amd-classes B.csv

The AMD REE tables (acid drainage of coal sites) are not in the repository. Without the two paths the script
leaves them out. California housing and forest cover type are downloaded by
scikit-learn on first use. --no-download leaves them out.

Needs the boosting add-on: pip install -r requirements-boost.txt
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    AdaBoostClassifier,
    AdaBoostRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, log_loss, r2_score, root_mean_squared_error  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
    RandomizedSearchCV,
    StratifiedKFold,
)

from python_scripts.models.addon_boosting import (  # noqa: E402
    CatBoostClassifierModel,
    CatBoostRegressorModel,
    LightGBMClassifierModel,
    LightGBMRegressorModel,
)
from python_scripts.preprocessing.hyperparameter_search import get_param_grid  # noqa: E402

EXAMPLES = ROOT / "examples"
BASE = ("Gradient Boosting", "Histogram Gradient Boosting", "AdaBoost", "Random Forest")
ADDON = ("LightGBM", "CatBoost")
SEEDS = (0, 1, 2)
FOLDS = 5
TUNED_MAX_ROWS = 1000
TUNED_ITERATIONS = 10


def models(kind: str, seed: int) -> dict:
    if kind == "regression":
        return {
            "Gradient Boosting": GradientBoostingRegressor(random_state=seed),
            "Histogram Gradient Boosting": HistGradientBoostingRegressor(random_state=seed),
            "AdaBoost": AdaBoostRegressor(random_state=seed),
            "Random Forest": RandomForestRegressor(random_state=seed),
            "LightGBM": LightGBMRegressorModel(random_state=seed),
            "CatBoost": CatBoostRegressorModel(random_state=seed),
        }
    return {
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(random_state=seed),
        "AdaBoost": AdaBoostClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(random_state=seed),
        "LightGBM": LightGBMClassifierModel(random_state=seed),
        "CatBoost": CatBoostClassifierModel(random_state=seed),
    }


def _csv(name: str, target: str) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(EXAMPLES / name)
    return frame.drop(columns=[target]).to_numpy(dtype=float), frame[target].to_numpy()


def tables(args) -> list[dict]:
    out = []

    def add(name, kind, X, y, groups=None, group_name=None, source=""):
        out.append(dict(name=name, kind=kind, X=X, y=y, groups=groups, group_name=group_name, source=source))

    X, y = _csv("diabetes.csv", "target")
    add("diabetes", "regression", X, y, source="examples/diabetes.csv")
    keep = np.random.default_rng(0).permutation(len(y))[:60]
    add(
        "diabetes, 60 rows", "regression", X[keep], y[keep], source="60 rows of examples/diabetes.csv drawn with seed 0"
    )
    X, y = _csv("synthetic_regression.csv", "y")
    add("synthetic regression", "regression", X, y, source="examples/synthetic_regression.csv")
    X, y = _csv("breast_cancer.csv", pd.read_csv(EXAMPLES / "breast_cancer.csv", nrows=1).columns[-1])
    add("breast cancer", "classification", X, y, source="examples/breast_cancer.csv")
    X, y = _csv("wine.csv", "class")
    add("wine", "classification", X, y, source="examples/wine.csv")
    X, y = _csv("iris.csv", "species")
    add("iris", "classification", X, y, source="examples/iris.csv")
    features = ["pH", "log10_Fe_ugL", "log10_Mn_ugL", "log10_SO4_ugL", "log10_Al_ugL"]
    for path, target, kind in (
        (args.amd_regression, "log10_REE_ugL", "regression"),
        (args.amd_classes, "REE_class", "classification"),
    ):
        if not path:
            continue
        frame = pd.read_csv(path)
        X, y = frame[features].to_numpy(dtype=float), frame[target].to_numpy()
        label = "AMD REE" + (" classes" if kind == "classification" else "")
        add(label, kind, X, y, source=Path(path).name)
        add(f"{label}, split by site", kind, X, y, frame["Site"].to_numpy(), "Site", Path(path).name)
        add(f"{label}, split by study", kind, X, y, frame["Study"].to_numpy(), "Study", Path(path).name)
    if not args.no_download:
        from sklearn.datasets import fetch_california_housing, fetch_covtype

        data = fetch_california_housing()
        add("California housing", "regression", data.data, data.target, source="sklearn fetch_california_housing")
        data = fetch_covtype()
        keep = np.random.default_rng(0).permutation(len(data.target))[:10000]
        add(
            "forest cover type, 10,000 rows",
            "classification",
            data.data[keep],
            data.target[keep],
            source="10,000 rows of sklearn fetch_covtype drawn with seed 0",
        )
    return out


def splits(table: dict):
    """Yield (label, seed, train rows, test rows)."""
    X, y, groups = table["X"], table["y"], table["groups"]
    if groups is not None and table["group_name"] == "Study":
        counts = pd.Series(groups).value_counts()
        large = set(counts[counts >= 40].index)
        for train, test in LeaveOneGroupOut().split(X, y, groups):
            held = groups[test][0]
            if held in large:
                yield f"held out {held}", 0, train, test
        return
    if groups is not None:
        for i, (train, test) in enumerate(GroupKFold(n_splits=FOLDS).split(X, y, groups)):
            yield f"group fold {i}", 0, train, test
        return
    for seed in SEEDS:
        if table["kind"] == "classification":
            folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed).split(X, y)
        else:
            folds = KFold(n_splits=FOLDS, shuffle=True, random_state=seed).split(X, y)
        for i, (train, test) in enumerate(folds):
            yield f"seed {seed} fold {i}", seed, train, test


def score(kind: str, model, X_train, y_train, X_test, y_test) -> dict:
    start = time.perf_counter()
    model.fit(X_train, y_train)
    seconds = time.perf_counter() - start
    predicted = model.predict(X_test)
    if kind == "regression":
        return {
            "score": r2_score(y_test, predicted),
            "error": root_mean_squared_error(y_test, predicted),
            "fit_seconds": seconds,
        }
    labels = np.unique(y_train)
    known = np.isin(y_test, labels)
    loss = log_loss(y_test[known], model.predict_proba(X_test[known]), labels=labels) if known.any() else np.nan
    return {"score": accuracy_score(y_test, predicted), "error": loss, "fit_seconds": seconds}


def run_defaults(all_tables: list[dict], log) -> pd.DataFrame:
    rows = []
    for table in all_tables:
        for label, seed, train, test in splits(table):
            X, y = table["X"], table["y"]
            for name, model in models(table["kind"], seed).items():
                try:
                    result = score(table["kind"], model, X[train], y[train], X[test], y[test])
                except Exception as e:  # a model that fails on a fold is a result
                    result = {"score": np.nan, "error": np.nan, "fit_seconds": np.nan, "failure": str(e)[:200]}
                rows.append({"table": table["name"], "kind": table["kind"], "split": label, "model": name, **result})
        done = pd.DataFrame(rows)
        part = done[done["table"] == table["name"]].groupby("model")["score"].mean().round(4).to_dict()
        log(f"{table['name']}: {part}")
    return pd.DataFrame(rows)


def run_tuned(all_tables: list[dict], log) -> pd.DataFrame:
    rows = []
    grid_name = {
        "Gradient Boosting": {"regression": "gradient_boosting", "classification": "GradientBoosting_classifier"}
    }
    for table in all_tables:
        if table["groups"] is not None or len(table["y"]) > TUNED_MAX_ROWS:
            continue
        kind, X, y = table["kind"], table["X"], table["y"]
        outer = (
            StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=0)
            if kind == "classification"
            else KFold(n_splits=FOLDS, shuffle=True, random_state=0)
        )
        for i, (train, test) in enumerate(outer.split(X, y)):
            for name in ("Gradient Boosting", "LightGBM", "CatBoost"):
                grid = get_param_grid(grid_name.get(name, {}).get(kind, name), kind)
                search = RandomizedSearchCV(
                    clone(models(kind, 0)[name]),
                    grid,
                    n_iter=TUNED_ITERATIONS,
                    cv=3,
                    scoring="r2" if kind == "regression" else "accuracy",
                    random_state=0,
                    n_jobs=1,
                )
                try:
                    result = score(kind, search, X[train], y[train], X[test], y[test])
                    result["chosen"] = json.dumps(search.best_params_, default=str)
                except Exception as e:
                    result = {"score": np.nan, "error": np.nan, "fit_seconds": np.nan, "failure": str(e)[:200]}
                rows.append({"table": table["name"], "kind": kind, "split": f"fold {i}", "model": name, **result})
        done = pd.DataFrame(rows)
        part = done[done["table"] == table["name"]].groupby("model")["score"].mean().round(4).to_dict()
        log(f"tuned, {table['name']}: {part}")
    return pd.DataFrame(rows)


def summarize(folds: pd.DataFrame, all_tables: list[dict]) -> pd.DataFrame:
    """One row per table and model: mean score, and the paired difference from the best base model."""
    size = {t["name"]: (len(t["y"]), t["X"].shape[1]) for t in all_tables}
    out = []
    for table, part in folds.groupby("table", sort=False):
        wide = part.pivot(index="split", columns="model", values="score")
        means = wide.mean()
        base_names = [m for m in BASE if m in wide]
        best_base = means[base_names].idxmax() if base_names else None
        for model in wide.columns:
            of_model = part[part["model"] == model]
            row = {
                "table": table,
                "rows": size.get(table, (None, None))[0],
                "features": size.get(table, (None, None))[1],
                "kind": part["kind"].iloc[0],
                "model": model,
                "folds": int(wide[model].notna().sum()),
                "mean_score": means[model],
                "sd_score": wide[model].std(ddof=1),
                "mean_error": of_model["error"].mean(),
                "median_fit_seconds": of_model["fit_seconds"].median(),
                "best_base_model": best_base,
            }
            if best_base is not None and model != best_base:
                difference = (wide[model] - wide[best_base]).dropna()
                row["difference_from_best_base"] = difference.mean()
                row["sd_of_difference"] = difference.std(ddof=1)
                row["folds_above_best_base"] = int((difference > 0).sum())
            out.append(row)
    return pd.DataFrame(out)


def verdict(row) -> str:
    """Words for a paired difference: larger than two standard errors over the folds, or within them."""
    difference, sd, n = row.get("difference_from_best_base"), row.get("sd_of_difference"), row.get("folds")
    if difference is None or pd.isna(difference) or not n or pd.isna(sd):
        return ""
    standard_error = sd / np.sqrt(n)
    if abs(difference) <= 2 * standard_error:
        return "within the spread of the folds"
    return "higher" if difference > 0 else "lower"


def report(summary: pd.DataFrame, tuned: pd.DataFrame | None, sources: list[dict], versions: dict) -> str:
    lines = [
        "Comparison of the boosting add-on models with the boosting models of the base install",
        "",
        "Versions: " + ", ".join(f"{k} {v}" for k, v in versions.items()),
        f"Protocol: empty-form settings for every model. Tables without a group column: {FOLDS} folds, "
        f"repeated with the seeds {', '.join(map(str, SEEDS))} ({FOLDS * len(SEEDS)} test folds). Split by site: "
        f"{FOLDS} group folds. Split by study: each study with 40 or more rows is held out once.",
        "Score: R2 for regression, accuracy for classification.",
        "Error: RMSE for regression, log loss for classification.",
        "Base models: Gradient Boosting, Histogram Gradient Boosting and AdaBoost, with Random Forest as a reference.",
        "Difference: mean over the folds of (score of the model - score of the best base model on the same fold).",
        "A difference is called higher or lower when it is larger than two standard errors over the folds. The folds",
        "share training rows, so the standard error is too small and this rule calls a difference real too readily.",
        "",
    ]
    for table, part in summary.groupby("table", sort=False):
        first = part.iloc[0]
        lines.append(f"{table} ({first['kind']}, {first['rows']} rows, {first['features']} features)")
        for _, row in part.sort_values("mean_score", ascending=False).iterrows():
            text = (
                f"  {row['model']:28s} score {row['mean_score']:.4f} (sd {row['sd_score']:.4f})  "
                f"error {row['mean_error']:.4f}  fit {row['median_fit_seconds']:.2f} s"
            )
            if row["model"] == row["best_base_model"]:
                text += "  best base model"
            elif row["model"] in ADDON:
                text += (
                    f"  difference {row['difference_from_best_base']:+.4f} "
                    f"({int(row['folds_above_best_base'])} of {int(row['folds'])} folds above): {verdict(row)}"
                )
            lines.append(text)
        lines.append("")
    counts = {name: {"higher": 0, "lower": 0, "within the spread of the folds": 0} for name in ADDON}
    for _, row in summary[summary["model"].isin(ADDON)].iterrows():
        word = verdict(row)
        if word:
            counts[row["model"]][word] += 1
    lines.append("Count of tables by result, compared with the best base model (empty-form settings)")
    for name, c in counts.items():
        lines.append(
            f"  {name}: higher on {c['higher']}, within the spread on {c['within the spread of the folds']}, "
            f"lower on {c['lower']}"
        )
    lines.append("")
    if tuned is not None and len(tuned):
        lines.append(
            f"Tuned pass (tables of {TUNED_MAX_ROWS} rows or fewer, no group column): randomized search of the "
            f"application, {TUNED_ITERATIONS} draws, 3 inner folds, {FOLDS} outer folds with seed 0"
        )
        for table, part in tuned.groupby("table", sort=False):
            wide = part.pivot(index="split", columns="model", values="score")
            seconds = part.groupby("model")["fit_seconds"].median()
            text = ", ".join(
                f"{m} {wide[m].mean():.4f} (sd {wide[m].std(ddof=1):.4f}, {seconds[m]:.0f} s)" for m in wide.columns
            )
            lines.append(f"  {table}: {text}")
        lines.append("")
    lines.append("Tables")
    for t in sources:
        lines.append(f"  {t['name']}: {t['source']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--amd-regression")
    ap.add_argument("--amd-classes")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--no-tuned", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    def log(text: str) -> None:
        print(f"[{time.time() - start:6.0f} s] {text}", flush=True)

    all_tables = tables(args)
    versions = {"python": platform.python_version(), "machine": platform.machine()}
    for package in ("numpy", "scikit-learn", "lightgbm", "catboost"):
        versions[package] = metadata.version(package)
    folds = run_defaults(all_tables, log)
    folds.to_csv(out / "fold_scores.csv", index=False)
    summary = summarize(folds, all_tables)
    summary["result"] = summary.apply(verdict, axis=1)
    summary.to_csv(out / "summary.csv", index=False)
    tuned = None
    if not args.no_tuned:
        tuned = run_tuned(all_tables, log)
        tuned.to_csv(out / "tuned_fold_scores.csv", index=False)
    sources = [{"name": t["name"], "source": t["source"]} for t in all_tables]
    text = report(summary, tuned, sources, versions)
    (out / "REPORT.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
