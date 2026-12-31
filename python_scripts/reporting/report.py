"""The report of a session: one section for each tab of the app, in plain tables and plots.

The report has one fixed form. A tab that was used shows what was entered and the plots of that
tab, and a tab that was not used says so. Every number comes from the answers that the page
received (`report_exploration`, `report_run` and `report_prediction` in the session), so the report
and the page cannot differ, and nothing is computed again. `report_pdf` and `report_tex` write the
same sections as a PDF and as LaTeX source.
"""

import csv
import logging
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

from core.model_change import file_mark, run_of_session
from python_scripts.helpers import score_names

logger = logging.getLogger(__name__)

EXPLORATION_KEY = "report_exploration"
RUN_KEY = "report_run"
PREDICTION_KEY = "report_prediction"

TITLE = "DiGiTerra Report"
NOT_APPLICABLE = "Not applicable for this evaluation in DiGiTerra"
NOTE = "Includes the most recent settings and results, not everything explored."
MAX_NAMES = 40
MAX_PLOTS = 24
PREDICTION_ROWS = 15
_NOT_IN_RECORD = ("run_history", "run_history_file", "session_id")


@dataclass
class Table:
    """Rows of text. The first column is a name, and the other columns can be numbers."""

    rows: list[list[str]]
    title: str = ""
    head: list[str] | None = None
    # One letter for each column: l wraps, r is a number.
    align: str = "ll"


@dataclass
class Plot:
    """A plot, read when the report is built, so that a later request cannot put another one in its place."""

    name: str
    caption: str
    data: bytes


@dataclass
class Section:
    title: str
    tables: list[Table] = field(default_factory=list)
    plots: list[Plot] = field(default_factory=list)

    @property
    def used(self) -> bool:
        return bool(self.tables or self.plots)


@dataclass
class Report:
    made_at: datetime
    sections: list[Section]
    version: str | None = None
    citation: str = ""
    # The other files of the session for the zip: the name in the zip, the path, and the mark or None.
    files: list[tuple[str, Path, str | None]] = field(default_factory=list)
    model: str | None = None
    # Whether the session trained the model itself, in place of opening it from a file.
    trained: bool = False

    @property
    def stamp(self) -> str:
        return self.made_at.strftime("%Y-%m-%d %H:%M UTC")

    @property
    def not_applicable(self) -> str:
        return f"{NOT_APPLICABLE}, {self.stamp}"


# What the session keeps for the report


def _file_name(address) -> str:
    """The file name in an address of the page, such as /user-visualizations/a.png?v=1."""
    return Path(unquote(urlsplit(str(address or "")).path)).name


def _table_key(store) -> list:
    """The upload that the session has, without the changes that a later step makes to its table."""
    record = store.get("data_fingerprint") or {}
    return [record.get("sha256"), str(record.get("uploaded_at"))]


def _names(columns, positions) -> list[str]:
    out = []
    for position in positions if isinstance(positions, (list, tuple)) else [positions]:
        try:
            out.append(str(columns[int(position)]))
        except (TypeError, ValueError, IndexError):
            continue
    return out


def _safe(value):
    from python_scripts.reporting.bundle import _json_safe

    return _json_safe(value)


def keep_exploration(store, kind: str, request: dict, answer: dict, marks: dict) -> None:
    """Keep what Data Exploration showed. A new evaluation starts a new record."""
    record = store.get(EXPLORATION_KEY) or {}
    if kind == "evaluate" or record.get("upload") != _table_key(store):
        record = {"upload": _table_key(store), "steps": []}
    step = {"kind": kind, "request": dict(request), "answer": dict(answer), "marks": dict(marks)}
    if kind == "evaluate":
        columns = list(store["data"].columns)
        chosen = request.get("colsIgnore")
        step["columns"] = [str(c) for c in columns] if chosen == "all" else _names(columns, chosen)
        step["past_values_note"] = (store.get("past_values") or {}).get("note")
        step["detection_limits_note"] = (store.get("detection_limits") or {}).get("note")
        step["table"] = [len(store["data"]), len(columns)]
    # A plot that is made again has the same file, so the newer step replaces the older one.
    steps = [s for s in record["steps"] if s["kind"] != kind or not set(s["marks"]) & set(marks)]
    store[EXPLORATION_KEY] = {**record, "steps": _safe([*steps, step])}


def keep_run(store, request: dict, result: dict, trained_on: dict, scaler) -> None:
    """Keep what the results page shows for a run, with column names in place of positions."""
    columns = list(store["data"].columns) if store.get("data") is not None else []
    names = {
        "features": result.get("indicators") or _names(columns, request.get("indicators")),
        "targets": result.get("predictors") or _names(columns, request.get("predictors")),
        "text": _names(columns, request.get("transformerCols") or []),
        "stratify": _names(columns, request.get("stratifyColumn")) if request.get("stratifyBool") else [],
        "split": _names(columns, request.get("splitColumn")),
    }
    store[RUN_KEY] = _safe(
        {
            "run_id": result.get("run_id"),
            "upload": _table_key(store),
            "file": trained_on,
            "request": dict(request),
            "names": names,
            "scaler": scaler,
            "problem_type": store.get("model_type"),
            "result": {k: v for k, v in result.items() if k not in _NOT_IN_RECORD},
        }
    )
    store[PREDICTION_KEY] = None


def keep_prediction(store, run: str | None, answer: dict) -> None:
    store[PREDICTION_KEY] = _safe(
        {"run_id": run, "answer": {k: v for k, v in answer.items() if k != "predictions_preview"}}
    )


# Text of one cell


def show(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6g}"
    if isinstance(value, dict):
        return ", ".join(f"{k}: {show(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(show(v) for v in value)
    return " ".join(str(value).split())


def _places(value, digits) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return show(value)
    if math.isnan(number):
        return ""
    # A score of a fit that diverged can have hundreds of digits.
    return f"{number:.{digits}f}" if abs(number) < 1e15 else f"{number:.6g}"


def _cv_cells(row: dict, digits: int) -> list[str]:
    """Mean and Std of a cross-validation row. A row that counts folds has a whole number and no Std."""
    if row.get("Std") == "":
        return [show(row.get("Mean")), ""]
    return [_places(row.get("Mean"), digits), _places(row.get("Std"), digits)]


def _digits(request: dict) -> int:
    try:
        return max(0, min(10, int(request.get("sigfig"))))
    except (TypeError, ValueError):
        return 3


def name_list(names) -> str:
    names = [show(n) for n in names or []]
    more = len(names) - MAX_NAMES
    return ", ".join(names[:MAX_NAMES]) + (f", and {more} more" if more > 0 else "")


def _utc(value) -> str:
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return show(value)
    moment = moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def _pairs(title: str, pairs) -> list[Table]:
    """A table of names and values. A pair with no value is left out."""
    rows = [[name, show(value)] for name, value in pairs if show(value) != ""]
    return [Table(rows, title=title)] if rows else []


def _count(number, one: str) -> str:
    return f"{number:,} {one if number == 1 else one + 's'}"


# The option names are those of the page.
_BLANKS = {
    "none": "Don't apply",
    "indicator": "Feature columns only",
    "target": "Target columns only",
    "indicatorAndTarget": "Feature and target columns",
    "all": "All columns",
}
_FILL = {"none": "Remove rows with blanks", "mean": "Fill with column mean", "median": "Fill with column median"}
_ZEROS = {
    "none": "Don't apply",
    "drop": "Remove rows with zeros",
    "mean": "Replace zeros with column mean",
    "median": "Replace zeros with column median",
}
_SCALERS = {
    "standard": "Standard",
    "robust": "Robust",
    "quantile": "Quantile",
    "minmax": "Min-max",
    "none": "None",
}
_CROSS_VALIDATION = {
    "KFold": "K-fold",
    "StratifiedKFold": "Stratified k-fold",
    "RepeatedKFold": "Repeated k-fold",
    "RepeatedStratifiedKFold": "Repeated stratified k-fold",
    "ShuffleSplit": "Shuffle split",
    "StratifiedShuffleSplit": "Stratified shuffle split",
}
_SELECTION = {
    "SelectKBest": "Select k best",
    "RFE": "Recursive feature elimination",
    "SelectFromModel": "Select from model",
}
_OUTLIERS = {
    "IQR": "Interquartile range",
    "IsolationForest": "Isolation forest",
    "LocalOutlierFactor": "Local outlier factor",
    "ZScore": "Z-score",
}


def _off(value) -> bool:
    return str(value if value is not None else "none").strip().lower() in ("", "none", "no", "false")


def _named(labels: dict, value) -> str | None:
    return None if _off(value) else labels.get(str(value), show(value))


def _cleaning(request: dict, selected_only: str | None = None) -> list[tuple]:
    """The settings for blanks and zeros."""
    labels = {**_BLANKS, "indicator": selected_only} if selected_only else _BLANKS
    blanks, zeros = request.get("dropMissing"), request.get("dropZero")
    fill, replace = str(request.get("imputeStrategy") or "none"), str(request.get("zeroHandle") or "none")
    return [
        ("Blank cells", labels.get(str(blanks or "none"), show(blanks))),
        ("Rule for blanks", None if _off(blanks) else _FILL.get(fill, f"Fill with {fill}")),
        ("Zeros", labels.get(str(zeros or "none"), show(zeros))),
        ("Rule for zeros", None if _off(zeros) else _ZEROS.get(replace, f"Replace zeros with {replace}")),
    ]


# One function for each section


class _Plots:
    """The plots of a section. A file that a later request wrote again is left out."""

    def __init__(self, folder: Path, stale=()):
        self.folder, self.stale, self.items = Path(folder), set(stale), []
        # The captions of the plots that the run made, or lists, and that are not in the report.
        self.left_out: list[str] = []

    def add(self, name, caption: str, marks: dict | None = None, expected: bool = False) -> None:
        name = _file_name(name)
        path = self.folder / name
        if not name or name in [p.name for p in self.items]:
            return
        if name in self.stale or len(self.items) >= MAX_PLOTS or not path.is_file():
            if expected or path.is_file():
                self.left_out.append(caption)
            return
        try:
            data = path.read_bytes()
            made = file_mark(path)
        except OSError as error:
            logger.warning("A plot is not in the report: %s", error)
            self.left_out.append(caption)
            return
        if marks is None or marks.get(name) == made:
            self.items.append(Plot(name, caption, data))


def _upload_section(record: dict | None) -> Section:
    section = Section("Upload")
    if record:
        section.tables = _pairs(
            "",
            [
                ("File name", record.get("filename")),
                ("Rows", record.get("rows")),
                ("Columns", record.get("columns")),
                ("Uploaded", _utc(record["uploaded_at"]) if record.get("uploaded_at") else None),
            ],
        )
    return section


def _statistics(rows: list[dict], digits: int, title: str, first: str = "Column") -> Table:
    keys = ["n", "min", "max", "mean", "std", "25", "50", "75"]
    head = [first, "n", "Min", "Max", "Mean", "Std", "25%", "50%", "75%"]
    body = [
        [show(r.get("column")), *(_places(r.get(k), 0 if k == "n" else digits) for k in keys)] for r in rows[:MAX_NAMES]
    ]
    if len(rows) > MAX_NAMES:
        body.append([f"{len(rows) - MAX_NAMES} more columns", *[""] * len(keys)])
    return Table(body, title=title, head=head, align="l" + "r" * len(keys))


def _exploration_section(record: dict | None, upload: dict | None, folder: Path) -> Section:
    section, plots = Section("Data Exploration"), _Plots(folder)
    for step in (record or {}).get("steps") or []:
        request, answer, marks = step["request"], step["answer"], step["marks"]
        if step["kind"] == "evaluate":
            joined = [(j.get("second_file") or {}).get("filename") for j in (upload or {}).get("joins") or []]
            section.tables += _pairs(
                "Entered",
                [
                    ("Columns to explore", name_list(step.get("columns"))),
                    *_cleaning(request, "Selected columns only"),
                    ("Joined files", joined),
                    ("Past values", step.get("past_values_note")),
                    ("Detection limits", step.get("detection_limits_note")),
                ],
            )
            section.tables.append(_statistics(answer.get("descriptive_stats") or [], 3, "Descriptive statistics"))
            for method, address in (answer.get("correlation_images") or {}).items():
                plots.add(address, f"{method.capitalize()} correlation", marks)
            plots.add(answer.get("pairplot_image"), "Pairplot of {} and {}".format(*_first_two(answer)), marks)
        elif step["kind"] == "pairplot":
            plots.add(answer.get("pairplot_image"), f"Pairplot of {request.get('x')} and {request.get('y')}", marks)
        elif step["kind"] == "map":
            method = {"pca": "PCA", "tsne": "t-SNE"}.get(str(answer.get("method")), show(answer.get("method")))
            section.tables += _pairs(
                f"Sample Map, {method}",
                [
                    ("Rows", answer.get("rows")),
                    ("Color", answer.get("color_by")),
                    ("Perplexity", (answer.get("tsne") or {}).get("perplexity")),
                    ("Seed", answer.get("seed")),
                ],
            )
            plots.add(answer.get("image_file"), f"Sample map, {method}", marks)
    section.plots = plots.items
    return section


def _first_two(answer: dict) -> tuple[str, str]:
    names = [show(n) for n in answer.get("numeric_columns") or []]
    return (names + ["", ""])[0], (names + ["", ""])[1]


def _preprocessing_section(run: dict | None) -> Section:
    section = Section("Model Preprocessing")
    if not run:
        return section
    request, result, names = run["request"], run["result"], run["names"]
    bins = request.get("quantileBinDict") or {}
    checks = result.get("data_checks") or {}
    selection, outliers = result.get("feature_selection_info") or {}, result.get("outlier_info") or {}
    cluster = run.get("problem_type") == "cluster"
    section.tables += _pairs(
        "Entered",
        [
            ("Feature columns", name_list(names.get("features"))),
            ("Target columns", name_list(names.get("targets"))),
            ("Text columns converted", None if _off(request.get("useTransformer")) else name_list(names.get("text"))),
            *_cleaning(request),
            ("Scaling", _SCALERS.get(str(run.get("scaler") or "none"), show(run.get("scaler")))),
            ("Target transform", "Log (base 10)" if result.get("target_transform") == "log10" else None),
            ("Units", request.get("units")),
            ("Quantiles", bins.get("quantile") or None),
            ("Bins", bins.get("bin") or None),
            ("Feature selection", _named(_SELECTION, request.get("featureSelectionMethod"))),
            ("Selected features", name_list(selection.get("selected_features"))),
            ("Outlier method", _named(_OUTLIERS, request.get("outlierMethod"))),
            ("Outlier rows", _outlier_text(request, outliers)),
            ("Detection limits", result.get("detection_limits_note")),
            ("Codes for missing values", result.get("number_codes_note")),
            ("Joined files", result.get("join_note")),
            ("Past values", result.get("past_values_note")),
        ],
    )
    if cluster:
        section.tables[0].rows = [r for r in section.tables[0].rows if r[0] != "Target columns"]
    section.tables += _pairs(
        "Rows",
        [
            ("Rows in the file", (run.get("file") or {}).get("rows")),
            ("Rows in the run", checks.get("n_rows")),
            ("Training rows", result.get("train_n")),
            ("Test rows", result.get("test_n") or (result.get("score_ranges") or {}).get("rows")),
            *[(show(n.get("title")), show(n.get("message"))) for n in checks.get("notes") or []],
        ],
    )
    warnings = [show(w.get("message")) for w in [*(checks.get("blocking") or []), *(checks.get("warnings") or [])] if w]
    if checks.get("forced"):
        warnings.insert(0, "Trained past a blocking data check")
        if checks.get("override_reason"):
            warnings[0] += f": {show(checks['override_reason'])}"
    if warnings:
        title = "Data warning" if len(warnings) == 1 else "Data warnings"
        section.tables.append(Table([[w] for w in warnings], title=title, align="l"))
    return section


def _outlier_text(request: dict, info: dict) -> str | None:
    if _off(request.get("outlierMethod")):
        return None
    action = "capped" if request.get("outlierAction") == "cap" else "removed"
    number = info.get("n_outliers")
    return action.capitalize() if number is None else f"{number} {action}"


def _split_text(request: dict, result: dict, names: dict) -> str:
    if result.get("split_note"):
        return show(result["split_note"])
    return f"Random, stratified by {names['stratify'][0]}" if names.get("stratify") else "Random"


def _score_tables(run: dict) -> list[Table]:
    result, kind = run["result"], run.get("problem_type")
    if kind == "regression":
        rows = [
            [label, show(result.get(train)), show(result.get(test))]
            for label, train, test in (
                ("R²", "trainscore", "valscore"),
                ("RMSE", "trainrmse", "valrmse"),
                ("RMSE std", "trainrmsestd", "valrmsestd"),
                ("MAE", "trainmae", "valmae"),
                ("MAE std", "trainmaestd", "valmaestd"),
            )
            if label == "R²" or show(result.get(test)) not in ("", "N/A")
        ]
        tables = [Table(rows, title="Scores", head=["Score", "Training", "Test"], align="lrr")]
    elif kind == "cluster":
        rows = [
            [label, show(result.get(f"train_{key}")), show(result.get(f"test_{key}"))]
            for label, key in (
                ("Silhouette", "silhouette"),
                ("Calinski-Harabasz", "calinski_harabasz"),
                ("Davies-Bouldin", "davies_bouldin"),
            )
        ]
        tables = [Table(rows, title="Scores", head=["Score", "Training", "Test"], align="lrr")]
    else:
        rows = [
            ["Accuracy", show(result.get("accuracy")), show(result.get("accuracy"))],
            ["Precision", show(result.get("precision")), show(result.get("macro_precision"))],
            ["Recall", show(result.get("recall")), show(result.get("macro_recall"))],
            ["F1", show(result.get("f1score")), show(result.get("macro_f1score"))],
        ]
        rows[0][2] = ""
        tables = [Table(rows, title="Scores of the test rows", head=["Score", "Weighted", "Macro"], align="lrr")]
    return [t for t in tables if t.rows]


def _models_tried(entries: list[dict]) -> list[Table]:
    """The scores of every run in the run list of the session. One run is the run of the report."""
    if len(entries) < 2:
        return []
    rows = [
        [
            show(e.get("run")),
            show(e.get("file")),
            ", ".join(show(v) for v in (e.get("model"), e.get("mode")) if show(v)),
            ", ".join(show(t) for t in e.get("targets") or []),
            ", ".join(f"{s['label']} {s['value']}" for s in e.get("scores") or []),
        ]
        for e in entries[-MAX_NAMES:]
    ]
    return [Table(rows, "Models tried (scores only)", ["Run", "File", "Model", "Target", "Scores"], "rllll")]


def _modeling_section(run: dict | None, folder: Path, stale, tried: list[dict]) -> Section:
    from python_scripts.reporting.run_history import _MODE_LABELS, model_label

    section = Section("Modeling")
    if not run:
        return section
    request, result, names = run["request"], run["result"], run["names"]
    search, folds = request.get("hyperparameterSearch"), request.get("crossValidationFolds")
    folding = _named(_CROSS_VALIDATION, request.get("crossValidationType"))
    task = {"regression": "Regression", "classification": "Classification", "cluster": "Clustering"}
    mode = str(request.get("modelingMode") or "simple")
    test_share = request.get("testSize")
    section.tables += _pairs(
        "Entered",
        [
            ("Task", task.get(str(run.get("problem_type")), show(run.get("problem_type")))),
            ("Mode", _MODE_LABELS.get(mode, mode)),
            ("Model", model_label(result.get("model_name") or request.get("models"))),
            ("Clusters", result.get("best_k")),
            ("Test share", f"{float(test_share):.0%}" if test_share not in (None, "") else None),
            ("Split", _split_text(request, result, names)),
            ("Seed", request.get("seedValue")),
            ("Cross-validation", f"{folding}, {folds} folds" if folding and folds else folding),
            ("Hyperparameter search", None if _off(search) else show(search).capitalize()),
            ("Search folds", None if _off(search) else request.get("searchCVFolds")),
            ("Search iterations", request.get("searchNIter") if search in ("randomized", "bayesian") else None),
            ("Settings left out", result.get("skipped_options")),
        ],
    )
    section.tables += _score_tables(run)
    ranges = result.get("score_ranges") or {}
    if ranges.get("scores"):
        digits = ranges.get("digits", _digits(request))
        rows = [
            [s["label"], _places(s["value"], digits), _places(s["low"], digits), _places(s["high"], digits)]
            for s in ranges["scores"]
        ]
        title = f"Range of each test score ({float(ranges.get('level', 0.95)):.0%})"
        section.tables.append(Table(rows, title=title, head=["Score", "Value", "Low", "High"], align="lrrr"))
    base = result.get("baseline") or {}
    if base.get("metric"):
        section.tables.append(
            Table(
                [
                    [show(base.get("description")), _places(base.get("baseline_value"), _digits(request))],
                    ["Model", _places(base.get("model_value"), _digits(request))],
                ],
                title="Baseline",
                head=["Prediction", f"Test {show(base['metric'])}"],
                align="lr",
            )
        )
    section.tables += _pairs("Repeating the last value", [("Result", (result.get("last_value") or {}).get("sentence"))])
    if result.get("cross_validation_summary"):
        names = score_names(result["cross_validation_summary"])
        rows = [[names[str(r["Metric"])], *_cv_cells(r, _digits(request))] for r in result["cross_validation_summary"]]
        section.tables.append(Table(rows, title="Cross-validation", head=["Metric", "Mean", "Std"], align="lrr"))
    comparison = result.get("model_comparison") or {}
    if comparison.get("summary"):
        rows = [
            [model_label(r["model"]), _places(r["mean"], 3), _places(r["std"], 3), show(r["n"])]
            for r in comparison["summary"]
        ]
        section.tables.append(
            Table(rows, title="Models compared", head=["Model", "Mean score", "Std", "Folds"], align="lrrr")
        )
    groups = result.get("scores_by_group") or {}
    # A group with few test rows has no scores, so the names come from the first group that has them.
    scored = next((g["scores"] for g in groups.get("groups") or [] if g.get("scores")), None)
    if scored:
        labels = groups.get("labels") or {}
        keys = [k for k in (labels or scored) if k in scored]
        rows = [
            [show(g.get("group")), show(g.get("rows"))]
            + [_places((g.get("scores") or {}).get(k), groups.get("digits", 3)) for k in keys]
            for g in groups["groups"][:MAX_NAMES]
        ]
        head = [show(groups.get("column")), "Rows", *(show(labels.get(k, k)) for k in keys)]
        section.tables.append(Table(rows, title="Test scores by group", head=head, align="lr" + "r" * len(keys)))
    elif groups.get("reason"):
        section.tables += _pairs("Test scores by group", [("Result", groups["reason"])])
    section.tables += _pairs(
        "Hyperparameters",
        [(k, "None" if v is None else v) for k, v in sorted((result.get("model_params") or {}).items())],
    )
    section.tables += _models_tried(tried)
    plots = _model_plots(run, folder, stale)
    section.plots = plots.items
    if plots.left_out:
        names = "; ".join(plots.left_out[:MAX_NAMES])
        section.tables += _pairs("Plots", [("Not in this report", names)])
    return section


_CLASS_PLOTS = (
    ("confusion_matrix.png", "Confusion matrix"),
    ("roc_curve.png", "ROC curve (micro)"),
    ("roc_curve_per_class.png", "ROC curve (per class)"),
    ("precision_recall_curve.png", "Precision-recall curve"),
    ("calibration_curve.png", "Calibration curve"),
    ("shap_summary.png", "SHAP summary"),
)
_CLUSTER_PLOTS = (
    ("cluster_pca_train.png", "Cluster map, training rows"),
    ("cluster_pca_test.png", "Cluster map, test rows"),
    ("cluster_silhouette.png", "Silhouette, training rows"),
    ("cluster_sizes.png", "Cluster sizes, training rows"),
)


def _model_plots(run: dict, folder: Path, stale) -> _Plots:
    plots, result, kind = _Plots(folder, stale), run["result"], run.get("problem_type")
    plots.add((result.get("model_comparison") or {}).get("figure"), "Models compared", expected=True)
    if kind == "regression":
        targets = [show(t) for t in run["names"].get("targets") or []]
        for visual in result.get("regression_visuals") or []:
            label, name = show(visual.get("label")), show(visual.get("file"))
            if "combined" in label:
                continue
            # A run with feature selection or outlier handling names its files target_plot_residuals_1_advanced.png,
            # and the list has target_plot_residuals_advanced.
            ending = "_advanced" if name.endswith("_advanced") else ""
            label = label.split(" - ")[0].replace(" (per target)", "")
            if name.endswith(".png"):
                plots.add(name, label, expected=True)
            elif name.startswith("target_plot"):
                for number, target in enumerate(targets, start=1):
                    file = f"{name.removesuffix(ending)}_{number}{ending}.png"
                    plots.add(file, f"{label}, {target}", expected=True)
            else:
                plots.add(f"{name}.png", label, expected=True)
    else:
        for name, caption in _CLUSTER_PLOTS if kind == "cluster" else _CLASS_PLOTS:
            # The other plots need class probabilities, two classes, or test rows.
            plots.add(name, caption, expected=name in ("confusion_matrix.png", "cluster_pca_train.png"))
    plots.add((result.get("learning_curve") or {}).get("file"), "Learning curve", expected=True)
    return plots


def _prediction_rows(folder: Path, name: str, digits: int) -> tuple[Table | None, int]:
    """The first predictions of the file. The columns of the uploaded file are not shown."""
    path = Path(folder) / name
    if not name or not path.is_file():
        return None, 0
    rows, total = [], 0
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        # The columns of the model follow the columns of the uploaded file.
        first = max((i for i, c in enumerate(columns) if c.startswith("Predicted_")), default=len(columns))
        while first > 0 and columns[first - 1].startswith("Predicted_"):
            first -= 1
        shown = [
            c
            for c in columns[first:]
            if c.startswith(("Predicted_", "lower_", "upper_")) or c in ("max_probability", "novel_row")
        ][:7]
        for total, row in enumerate(reader, start=1):
            if total <= PREDICTION_ROWS:
                rows.append([str(total), *(_prediction_cell(c, row.get(c), digits) for c in shown)])
    if not rows or not shown:
        return None, total
    titles = {"max_probability": "Probability", "novel_row": "Unlike training rows"}
    head = ["Row", *(titles.get(c, _column_title(c)) for c in shown)]
    title = "Predictions" if total <= PREDICTION_ROWS else f"Predictions, first {PREDICTION_ROWS} of {total:,} rows"
    # A column of names starts at the left, and a column of numbers ends at the right.
    names = [any(row[i] and not _is_number(row[i]) for row in rows) for i in range(len(head))]
    return Table(rows, title=title, head=head, align="".join("l" if n else "r" for n in names)), total


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _column_title(name: str) -> str:
    for start, title in (("Predicted_", "Predicted "), ("lower_90", "Low 90%"), ("upper_90", "High 90%")):
        if name.startswith(start):
            return title + name[len(start) :].replace("_", " ", 1 if title != "Predicted " else 0)
    return name


def _prediction_cell(column: str, value, digits: int) -> str:
    if column == "novel_row":
        return "Yes" if str(value) == "True" else "No"
    if not _is_number(str(value)) or str(value).lstrip("-").isdigit():
        return show(value)
    return _places(value, digits)


def _inference_section(prediction: dict | None, digits: int, folder: Path) -> Section:
    section = Section("Inference")
    if not prediction:
        return section
    answer = prediction["answer"]
    summary, check = answer.get("summary") or [], answer.get("check") or {}
    rows, total = _prediction_rows(folder, _file_name(answer.get("results_file")), digits)
    novelty, uncertainty = answer.get("applicability_summary") or {}, answer.get("uncertainty_summary") or {}
    section.tables += _pairs(
        "Entered",
        [("File name", answer.get("filename")), ("Rows", total or novelty.get("rows"))],
    )
    for item in summary:
        counts = item.get("value_counts")
        name = show(item.get("column")).replace("Predicted_", "Predicted ", 1)
        if counts:
            section.tables.append(
                Table(
                    [[show(c["value"]), show(c["count"])] for c in counts[:MAX_NAMES]],
                    title="Summary of the predictions",
                    head=[name, "Rows"],
                    align="lr",
                )
            )
    numeric = [i for i in summary if not i.get("value_counts") and i.get("mean") is not None]
    if numeric:
        section.tables.append(_statistics(numeric, digits, "Summary of the predictions", "Prediction"))
    if rows:
        section.tables.append(rows)
    units = f" {show(uncertainty.get('units'))}" if uncertainty.get("units") else ""
    section.tables += _pairs(
        "Checks of the predictions",
        [
            ("Rows unlike the training rows", novelty.get("novel")),
            ("Rows outside the training range", novelty.get("out_of_range")),
            (
                f"{uncertainty.get('coverage', 90)}% interval",
                f"± {_places(uncertainty['half_width'], digits)}{units}"
                if uncertainty.get("half_width") is not None
                else (
                    f"Times or divided by {_places(uncertainty['factor'], digits)}"
                    if uncertainty.get("factor")
                    else None
                ),
            ),
            (
                "Lowest probability",
                _places(uncertainty["lowest"], digits) if uncertainty.get("lowest") is not None else None,
            ),
            ("Detection limits", answer.get("detection_limits_note")),
            ("Past values", answer.get("past_values_note")),
            ("Outliers", answer.get("outlier_capping_note")),
            ("Notes", answer.get("prediction_notes")),
        ],
    )
    if check.get("found"):
        labels = (("r2", "R²"), ("rmse", "RMSE"), ("mae", "MAE"), ("bias", "Bias"))
        labels += (("accuracy", "Accuracy"), ("macro_f1", "F1 (macro)"))
        section.tables += _pairs(
            "Predictions and measured values",
            [
                ("Measured column", check.get("column")),
                ("Rows", check.get("n")),
                *((label, _places(check[k], digits)) for k, label in labels if check.get(k) is not None),
            ],
        )
    plots, marks = _Plots(folder), answer.get("file_marks") or {}
    plots.add(answer.get("map_visualization"), "Feature space", marks)
    plots.add(answer.get("inference_visualization"), "Predicted and measured values", marks)
    plots.add(answer.get("spread_visualization"), "Feature spread", marks)
    section.plots = plots.items
    return section


def _shared_model_section(manifest: dict | None) -> Section:
    from python_scripts.reporting.bundle import model_summary
    from python_scripts.reporting.run_history import model_label

    section = Section("Uploaded Shared Model")
    if not manifest:
        return section
    summary = model_summary(manifest)
    sender = summary.get("sender") or {}
    section.tables += _pairs(
        "",
        [
            ("Model", model_label(summary.get("name")) if summary.get("name") else None),
            ("Estimator", summary.get("estimator")),
            ("Task", show(summary.get("problem_type")).capitalize()),
            ("Target columns", name_list(summary.get("targets"))),
            ("Units", summary.get("units")),
            ("Feature columns", name_list([i.get("name") for i in summary.get("inputs") or []])),
            ("Training file", summary.get("file_name")),
            ("Training rows", summary.get("training_rows")),
            ("Trained", _utc(summary["created_at"]) if summary.get("created_at") else None),
            ("DiGiTerra version", summary.get("digiterra")),
            ("Sender", sender.get("name")),
            ("Note of the sender", summary.get("note")),
        ],
    )
    scores = [(m["label"], m["value"]) for m in summary.get("metrics") or [] if show(m.get("value")) != ""]
    section.tables += _pairs("Scores in the model file", scores)
    return section


def _files(folder: Path, exploration, run, prediction, stale) -> list[tuple[str, Path, str | None]]:
    """The workbooks, tables and pages of the sections that the report has. The uploaded table is not one."""
    out = []

    def add(name, as_name=None, marks=None):
        name = _file_name(name)
        if not name or name in stale or not (folder / name).is_file():
            return
        if marks is None or marks.get(name):
            out.append((as_name or name, folder / name, (marks or {}).get(name)))

    for step in (exploration or {}).get("steps") or []:
        answer, marks = step["answer"], step["marks"]
        if step["kind"] == "evaluate":
            add("correlation_matrices.xlsx", marks=marks)
        add(answer.get("coordinates_file"), marks=marks)
        add((answer.get("pca") or {}).get("weights_file"), marks=marks)
    if run:
        result = run["result"]
        for name in ("model_performance.xlsx", result.get("cross_validation_file"), result.get("test_rows_file")):
            add(name)
        add("model_card.html")
        if result.get("model_comparison"):
            add("model_comparison.csv")
        if result.get("graphics_pdf") is not False:
            add("visualizations.pdf")
    if prediction:
        add(prediction["answer"].get("results_file"), "predictions.csv")
    return out


def build_report(store, folder: Path, now: datetime | None = None, run_with_results: str | None = None) -> Report:
    """The report of what the session has now: the upload, its exploration, the model and its predictions.

    `run_with_results` names the run whose results the page shows. That page gets its run and the file of the run also
    after another tab has uploaded a file.
    """
    from core.citation import citation
    from python_scripts.config import stale_outputs
    from python_scripts.reporting.bundle import package_versions
    from python_scripts.reporting.run_history import HISTORY_KEY

    folder, loaded = Path(folder), store.get("imported_manifest")
    current, run = _table_key(store), store.get(RUN_KEY) or None
    if loaded or (run and run.get("run_id") != store.get("run_id")):
        run = None
    has_table = store.get("data") is not None and bool(store.get("data_fingerprint"))
    # A run belongs to the file that it read. After an upload of another file, the report is about that file,
    # except on the page that still shows the run.
    if run and has_table and run["upload"] != current:
        if run_with_results and run_with_results == run.get("run_id"):
            current = run["upload"]
        else:
            run = None
    record = (run or {}).get("file") or (store.get("data_fingerprint") if has_table else None)
    # The session keeps its own file and exploration when a shared model is opened, before or after the upload.
    exploration = store.get(EXPLORATION_KEY) or None
    if not record or not exploration or exploration.get("upload") != current:
        exploration = None
    prediction = store.get(PREDICTION_KEY) or None
    if not prediction or not (run or loaded) or prediction.get("run_id") != run_of_session(store):
        prediction = None
    stale = stale_outputs(folder)
    digits = _digits(run["request"]) if run else 3
    return Report(
        made_at=now or datetime.now(UTC),
        version=package_versions().get("digiterra"),
        citation=citation()["text"],
        files=_files(folder, exploration, run, prediction, stale),
        model=run["result"].get("model_name") if run else (loaded or {}).get("model", {}).get("name"),
        trained=bool(run),
        sections=[
            _upload_section(record),
            _exploration_section(exploration, record, folder),
            _preprocessing_section(run),
            _modeling_section(run, folder, stale, store.get(HISTORY_KEY) or []),
            _inference_section(prediction, digits, folder),
            _shared_model_section(loaded),
        ],
    )
