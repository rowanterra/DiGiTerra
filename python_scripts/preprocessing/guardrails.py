"""Data-quality and leakage checks that run before a model is trained.

A high score on a leaky or degenerate dataset is worse than no score, because
it reads as a result. These checks look at the modeling columns the user chose
and report what would mislead: a feature that is the target in disguise,
duplicate rows that land on both sides of the split, constant columns,
identifiers, very high cardinality, heavy missingness, class imbalance, and too
few rows for the requested validation. Findings that make the score
meaningless are blocking; the run stops unless the request sets allowUnsafe.

Later checks, each from a probe file that trained with no finding on 2026-12-19:
a feature that is a monotonic copy of the target (rank correlation), rows that
are almost equal to another row (repeated measurements of one sample), more
features than training rows, a strongly skewed target, values that are infinite
or too large for the arithmetic, and a training score far above the test score.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

# Absolute Pearson correlation between a numeric feature and the target at or
# above which the feature is treated as the target itself.
LEAK_BLOCK_R = 0.999
LEAK_WARN_R = 0.95
HIGH_CARDINALITY_ABS = 100
HIGH_CARDINALITY_FRAC = 0.5
MISSING_WARN_FRAC = 0.5
IMBALANCE_WARN_FRAC = 0.10
MIN_ROWS = 30
MIN_TEST_ROWS = 10
# A numeric classification target with more distinct values than this, and with
# distinct values on more than this share of rows, is a measurement, not a label.
MAX_CLASSES_NUMERIC = 20
CONTINUOUS_CLASS_FRAC = 0.2
# A value above this magnitude overflows in the sums a scaler and an estimator compute.
TOO_LARGE = 1e100
# Tree models of scikit-learn hold the features as 32-bit numbers, whose smallest normal value is 1.2e-38.
TOO_SMALL = 1e-38
# Near-duplicate rows: the distance to the nearest row, as a share of the distance to
# the tenth nearest. In data with no repeats this ratio is below 0.01 for fewer than 1
# row in 1,000 when the rows spread over two or more dimensions.
NEAR_DUP_RATIO = 0.01
NEAR_DUP_NEIGHBORS = 10
NEAR_DUP_MIN_ROWS = 5
NEAR_DUP_MIN_FRAC = 0.02
NEAR_DUP_MAX_ROWS = 20000
# A positive target with sample skewness above this value, whose largest value is more
# than ten times the median, is reported as skewed.
SKEW_WARN = 2.0
SKEW_MAX_OVER_MEDIAN = 10.0
# Training R² above test R² by more than this margin is reported.
OVERFIT_GAP = 0.3
# A test score at or above these values is reported as something to examine. Measured
# data seldom gives such a score, and a feature computed from the target often does.
NEAR_PERFECT_R2 = 0.95
NEAR_PERFECT_ACCURACY = 0.99
# A column whose values repeat in small sets of rows can name the site or sample of
# each row. The mean count of rows per value is between these limits, and the column
# has at least this many values.
REPEAT_MIN_MEAN_ROWS = 2.0
REPEAT_MAX_MEAN_ROWS = 20.0
# Above REPEAT_MAX_MEAN_ROWS a column is reported only when the target is a measured
# number and the column passes REPEAT_MIN_TARGET_SHARE. A table of field readings joined
# to a site table has 40 or more rows for one site. Without the target a column with many
# rows for one value cannot be told from a category such as a soil type.
REPEAT_MIN_VALUES = 5
REPEAT_MIN_SHARED_FRAC = 0.5
# The standard deviation of the row counts of a whole-number column, as a share of the mean count.
REPEAT_MAX_COUNT_SPREAD = 0.5
# The share of the variance of a numeric target that is between the values of the column.
REPEAT_MIN_TARGET_SHARE = 0.5
# A whole-number column is a measurement, and not a site code, when a curve of degree 2 in
# the number explains at least this share of the spread of the target means.
REPEAT_MIN_ORDER_SHARE = 0.8
# A text value longer than this is not a category label. The value would become the name
# of an encoded column and a label on every figure.
MAX_CATEGORY_CHARS = 200


@dataclass
class Finding:
    code: str
    severity: str  # "block" or "warn"
    message: str
    columns: list[str] = field(default_factory=list)


@dataclass
class GuardrailReport:
    findings: list[Finding] = field(default_factory=list)
    n_rows: int = 0
    n_features: int = 0

    def add(self, code: str, severity: str, message: str, columns=None) -> None:
        self.findings.append(Finding(code, severity, message, list(columns or [])))

    @property
    def blocking(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "block"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warn"]

    def to_dict(self) -> dict:
        return {
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "blocking": [asdict(f) for f in self.blocking],
            "warnings": [asdict(f) for f in self.warnings],
        }

    def block_message(self) -> str:
        """What happened, then why, then what to do about it, in that order.

        The correction to the data comes first, because it is what a person can
        always do. The override is named only where it exists: it is off unless the
        deployment sets DIGITERRA_ALLOW_UNSAFE_OVERRIDE, which the desktop launcher
        does and a server installation does not, so a served page that offered it
        would name a control the operator has not turned on.
        """
        from core import constants as _constants

        lines = [f.message for f in self.blocking]
        if _constants.ALLOW_UNSAFE_OVERRIDE:
            last = " To run the model without this check, open Advanced, then Data Warnings, and give a reason."
        else:
            last = " This installation does not allow such a run, and the operator can turn that on."
        return (
            "DiGiTerra stopped the run, because the data have a problem that makes the result misleading. "
            + " ".join(lines)
            + last
        )


def _numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _count_phrase(n: int, one: str, many: str) -> str:
    return f"1 {one}" if n == 1 else f"{n:,} {many}"


def _near_duplicate_rows(df: pd.DataFrame, columns: list[str]) -> int:
    """Rows whose nearest row is far closer than the tenth nearest, exact copies excluded.

    The numeric modeling columns are scaled to unit variance. Returns 0 when the
    frame is too small, too large, or has fewer than two numeric columns that vary.
    """
    numeric = df[columns].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.loc[:, numeric.notna().all(axis=0)]
    numeric = numeric.loc[:, numeric.std(ddof=0) > 0]
    numeric = numeric.drop_duplicates()
    n = len(numeric)
    if numeric.shape[1] < 2 or n <= NEAR_DUP_NEIGHBORS + 1 or n > NEAR_DUP_MAX_ROWS:
        return 0
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.abs(values).max() > TOO_LARGE:
        return 0
    from sklearn.neighbors import NearestNeighbors

    z = (values - values.mean(axis=0)) / values.std(axis=0)
    distances, _ = NearestNeighbors(n_neighbors=NEAR_DUP_NEIGHBORS + 1).fit(z).kneighbors(z)
    nearest, tenth = distances[:, 1], distances[:, NEAR_DUP_NEIGHBORS]
    return int(((tenth > 0) & (nearest < NEAR_DUP_RATIO * tenth)).sum())


def overfit_finding(train_score, test_score, problem_type: str) -> Finding | None:
    """A warning when a regression fits the training rows far better than the test rows.

    The two scores are R² as the result reports them. Returns None for other tasks,
    for a score that does not parse, and for a gap inside the margin.
    """
    if problem_type != "regression":
        return None
    try:
        train, test = float(train_score), float(test_score)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(train) and np.isfinite(test)) or train - test <= OVERFIT_GAP:
        return None
    return Finding(
        "train_test_gap",
        "warn",
        f"The training R² is {train:.3f} and the test R² is {test:.3f}, "
        "so the model fits the training rows much better than new rows, which is overfitting. "
        "Use fewer features, a simpler model, or more rows.",
    )


def near_perfect_finding(test_score, problem_type: str) -> Finding | None:
    """A warning when the test score is close to 1. The score is R² or accuracy.

    The finding asks for a check of the columns and the split. A good model on clean
    data can produce the same score, so the finding does not state that a leak exists.
    """
    try:
        score = float(test_score)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(score):
        return None
    if problem_type == "regression":
        name, limit = "R²", NEAR_PERFECT_R2
    elif problem_type == "classification":
        name, limit = "accuracy", NEAR_PERFECT_ACCURACY
    else:
        return None
    if score < limit:
        return None
    return Finding(
        "score_near_perfect",
        "warn",
        f"The test {name} is {score:.3f}, and a score this close to 1 is uncommon for measured data. "
        "Check that no feature is computed from the target, alone or together with another feature, "
        "and that rows of one site or sample are not on both sides of the split.",
    )


def _means_follow_the_number(target: pd.Series, codes: pd.Series) -> bool:
    """True when a curve of degree 2 in the number explains most of the spread of the target means."""
    means = target.groupby(codes).mean()
    counts = target.groupby(codes).size().to_numpy(dtype=float)
    x = means.index.to_numpy(dtype=float)
    y = means.to_numpy(dtype=float)
    if len(x) < 4 or np.ptp(x) == 0:
        return False
    x = (x - x.mean()) / np.ptp(x)
    total = float((counts * (y - np.average(y, weights=counts)) ** 2).sum())
    if total <= 0:
        return False
    fitted = np.polyval(np.polyfit(x, y, 2, w=np.sqrt(counts)), x)
    return 1 - float((counts * (y - fitted) ** 2).sum()) / total >= REPEAT_MIN_ORDER_SHARE


def repeated_samples_finding(df: pd.DataFrame, targets: list[str], split_method: str = "random") -> Finding | None:
    """A warning when a column looks like the site or sample name of repeated rows.

    The check runs for a random split only. It reads text columns and whole-number
    columns that are not a target, and reports the column with the most values.
    """
    if str(split_method or "random").lower() != "random":
        return None
    n = len(df)
    if n < 2 * REPEAT_MIN_VALUES:
        return None
    best = None
    numeric_target = None
    if len(targets) == 1 and targets[0] in df.columns and pd.api.types.is_float_dtype(df[targets[0]]):
        numeric_target = df[targets[0]]
    for c in df.columns:
        if c in targets:
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            continue
        is_text = s.dtype == object or pd.api.types.is_string_dtype(s)
        if not (is_text or pd.api.types.is_integer_dtype(s)):
            continue
        counts = s.dropna().value_counts()
        k = len(counts)
        if k < REPEAT_MIN_VALUES or counts.sum() < n * 0.9:
            continue
        mean_rows = counts.sum() / k
        if mean_rows < REPEAT_MIN_MEAN_ROWS:
            continue
        if mean_rows > REPEAT_MAX_MEAN_ROWS and numeric_target is None:
            continue
        if counts[counts >= 2].sum() < REPEAT_MIN_SHARED_FRAC * n:
            continue
        # A whole-number measurement such as an age has values that repeat by chance,
        # and its counts vary more than the counts of a site column.
        if not is_text and counts.std(ddof=0) > REPEAT_MAX_COUNT_SPREAD * mean_rows:
            continue
        # For a numeric target, the rows of one value have to be alike in the target.
        if numeric_target is not None:
            ok = numeric_target.notna() & s.notna()
            total = float(((numeric_target[ok] - numeric_target[ok].mean()) ** 2).sum())
            if total <= 0:
                continue
            within = float(((numeric_target[ok] - numeric_target[ok].groupby(s[ok]).transform("mean")) ** 2).sum())
            if 1 - within / total < REPEAT_MIN_TARGET_SHARE:
                continue
            # A whole-number measurement such as an age, a month or a depth has a target mean
            # that follows the number. A site code has no such order.
            if not is_text and _means_follow_the_number(numeric_target[ok], s[ok]):
                continue
        if best is None or k > best[1]:
            best = (c, k, mean_rows)
    if best is None:
        return None
    c, k, mean_rows = best
    return Finding(
        "repeated_samples",
        "warn",
        f"The column '{c}' has {k:,} values, and one value is in {mean_rows:.1f} rows on average. "
        "If rows with one value are repeated samples of one site or sample, select the column as the "
        "Group Column under Train/Test Split, because a random split puts such rows on both sides and "
        "the test score is then higher than the score for a new site.",
        [str(c)],
    )


def log_back_transform_finding(train_score, test_score, target_transform: str) -> Finding | None:
    """A warning when a model fitted to the logarithm scores below 0 in the units of the data.

    A model that is a straight line on the logarithm multiplies its error when the
    prediction is converted back. One row at the edge of the feature range can then
    get a value far above every measured value, and the R² in data units falls below 0.
    """
    if target_transform != "log":
        return None
    scores = []
    for value in (train_score, test_score):
        try:
            scores.append(float(value))
        except (TypeError, ValueError):
            continue
    low = [s for s in scores if np.isfinite(s) and s < 0]
    if not low:
        return None
    return Finding(
        "log_back_transform",
        "warn",
        f"The model fits the logarithm of the target, and an R² in the units of the data is {min(low):.3f}, "
        "which means that some converted predictions are far from the measured values. "
        "Examine the predicted-against-measured figure, or select a tree model, "
        "which does not predict outside the measured range.",
    )


def _numbers_as_text_message(column: str, info: dict) -> str:
    """The message for a column of numbers that the file reader took as text."""
    examples = ", ".join(info["examples"])
    numbers = _count_phrase(info["numbers"], "number", "numbers")
    has = f"has {numbers} and" if info["numbers"] else "has"
    formatted = int(info.get("formatted", 0))
    tokens = int(info.get("tokens", 0))
    unknown = int(info.get("unknown", 0))
    as_text = "DiGiTerra reads the column as text, so each value would become a category."
    if formatted and not unknown:
        cells = _count_phrase(
            formatted,
            "cell that is a number written with other characters",
            "cells that are numbers written with other characters",
        )
        return (
            f"The column '{column}' {has} {cells}, such as {examples}. {as_text} "
            "Write each number with digits and a period as the decimal mark, with no separator, unit, or "
            "other character, then upload the file again."
        )
    if tokens and not unknown and not formatted:
        cells = _count_phrase(tokens, "detection-limit cell", "detection-limit cells")
        return (
            f"The column '{column}' {has} {cells}, such as {examples}. {as_text} "
            "Select a replacement rule for values below a detection limit in Model Preprocessing."
        )
    not_read = unknown + formatted
    cells = _count_phrase(
        not_read,
        "cell that is not a number or a detection limit that DiGiTerra knows",
        "cells that are not numbers or detection limits that DiGiTerra knows",
    )
    also = ""
    if tokens:
        limit_cells = _count_phrase(tokens, "detection-limit cell", "detection-limit cells")
        also = f" The column also has {limit_cells}. The rule in Model Preprocessing applies after the correction."
    return (
        f"The column '{column}' {has} {cells}, such as {examples}. {as_text} "
        f"Correct or remove those cells in the file, then upload the file again.{also}"
    )


def run_guardrails(
    df: pd.DataFrame,
    indicator_names: list[str],
    predictor_names: list[str],
    problem_type: str,
    test_size: float = 0.2,
    cv_folds: int | None = None,
    target_transform: str = "none",
) -> GuardrailReport:
    """Check the modeling columns and return every finding.

    problem_type is "regression", "classification", or "cluster". Clustering has
    no target, so the leakage and class checks are skipped for it.
    """
    report = GuardrailReport(n_rows=int(len(df)), n_features=len(indicator_names))
    features = [c for c in indicator_names if c in df.columns]
    targets = [c for c in predictor_names if c in df.columns] if problem_type != "cluster" else []
    n = len(df)

    # --- rows -----------------------------------------------------------------
    if n < MIN_ROWS:
        report.add(
            "few_rows", "warn", f"The file has {n} rows, and estimates from fewer than {MIN_ROWS} rows are unstable."
        )
    # The split takes ceil(test_size * n) rows (splitting._test_count, as scikit-learn does).
    test_rows = int(test_size) if test_size >= 1 else math.ceil(n * test_size)
    if test_rows < MIN_TEST_ROWS:
        report.add(
            "small_test_set",
            "warn",
            f"A test size of {test_size:.2f} gives {test_rows} test rows, "
            f"and a test metric on fewer than {MIN_TEST_ROWS} rows is not reliable.",
        )
    # R² compares the test rows with their mean, so one test row gives no number.
    # A table of three rows finished with a test R² of "nan" (Windows, 2026-12-24).
    if problem_type == "regression" and 0 < n and test_rows < 2:
        report.add(
            "one_test_row",
            "block",
            f"A test size of {test_size:.2f} gives {test_rows} test row of {n} rows, "
            "and R² needs 2 or more test rows. Add rows to the file, or increase Test Size.",
        )
    train_rows = n - test_rows
    if features and train_rows > 0 and len(features) > train_rows:
        report.add(
            "more_features_than_rows",
            "warn",
            f"The model has {len(features)} features and {train_rows} training rows, "
            "and with more features than rows a model can fit the training rows by chance. "
            "Select fewer features or add rows.",
        )
    bad_values = {}
    for c in features + targets:
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            values = df[c].to_numpy(dtype=float, na_value=np.nan)
            n_bad = int((np.isinf(values) | (np.abs(values) > TOO_LARGE)).sum())
            if n_bad:
                bad_values[c] = n_bad
    if bad_values:
        desc = ", ".join(f"'{c}' ({_count_phrase(k, 'value', 'values')})" for c, k in bad_values.items())
        report.add(
            "non_finite_values",
            "block",
            f"These columns have values that are infinite or larger than 1e100: {desc}. "
            "A model cannot be fitted to such a value, so remove or correct the values, then train again.",
            list(bad_values),
        )
    dup_cols = features + targets
    if dup_cols and not bad_values:
        n_near = _near_duplicate_rows(df, dup_cols)
        if n_near >= max(NEAR_DUP_MIN_ROWS, NEAR_DUP_MIN_FRAC * n):
            report.add(
                "near_duplicate_rows",
                "warn",
                f"{n_near:,} rows are almost equal to another row in the modeling columns, "
                "and repeated measurements of one sample or site on both sides of the split inflate the test score. "
                "If the file has a sample or site column, type its letter in Group Column under Train/Test Split.",
            )
    if dup_cols:
        n_dup = int(df.duplicated(subset=dup_cols).sum())
        if n_dup:
            report.add(
                "duplicate_rows",
                "warn",
                (f"{n_dup:,} rows are exact duplicates" if n_dup != 1 else "1 row is an exact duplicate")
                + " across the modeling columns, and a duplicate "
                "on both sides of the split inflates the test score.",
            )

    # --- features -------------------------------------------------------------
    constant = [c for c in features if df[c].nunique(dropna=True) <= 1]
    if constant:
        names = ", ".join(f"'{c}'" for c in constant)
        report.add(
            "constant_columns",
            "warn",
            f"These columns have one value and add no information: {names}.",
            constant,
        )
    tiny = []
    for c in features:
        if c in constant or not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        largest = df[c].abs().max()
        if 0 < largest < TOO_SMALL:
            tiny.append(c)
    if tiny:
        names = ", ".join(f"'{c}'" for c in tiny)
        report.add(
            "tiny_values",
            "warn",
            f"Every value of these columns is smaller than 1e-38: {names}. "
            "Tree models read such a value as 0, so the column adds nothing to them. "
            "Multiply the column by a constant, then train again.",
            tiny,
        )
    id_like = []
    for c in features:
        s = df[c]
        if pd.api.types.is_integer_dtype(s) and s.nunique(dropna=True) == n and n > 20:
            id_like.append(c)
    if id_like:
        report.add(
            "identifier_columns",
            "warn",
            f"These columns have one distinct integer per row, so a tree model can memorize them: "
            f"{', '.join(id_like)}.",
            id_like,
        )
    high_card = []
    for c in features:
        s = df[c]
        if not pd.api.types.is_numeric_dtype(s):
            k = s.nunique(dropna=True)
            if k > HIGH_CARDINALITY_ABS or (n and k / n > HIGH_CARDINALITY_FRAC):
                high_card.append(c)
    if high_card:
        report.add(
            "high_cardinality",
            "warn",
            f"These text columns have many distinct values, and one-hot encoding makes one column for each "
            f"value: {', '.join(high_card)}.",
            high_card,
        )
    from python_scripts.preprocessing.missing_codes import numbers_read_as_text

    as_text = numbers_read_as_text(df, features + (targets if problem_type == "regression" else []))
    for c, info in as_text.items():
        if "ambiguous" in info:
            cells = _count_phrase(info["ambiguous"], "cell", "cells")
            report.add(
                "digits_with_text",
                "warn",
                f"The column '{c}' has {cells} with digits and other characters, such as "
                f"{', '.join(info['examples'])}. "
                "DiGiTerra reads the column as text, so each value is a category. If the cells are measurements, "
                "write each number with digits and a period as the decimal mark, then upload the file again.",
                [c],
            )
            continue
        report.add("numbers_read_as_text", "block", _numbers_as_text_message(c, info), [c])
    long_text = {}
    for c in features:
        s = df[c]
        if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
            longest = int(s.dropna().astype(str).str.len().max() or 0) if s.notna().any() else 0
            if longest > MAX_CATEGORY_CHARS:
                long_text[c] = longest
    if long_text:
        desc = ", ".join(f"'{str(c)[:60]}' ({k:,} characters)" for c, k in long_text.items())
        report.add(
            "long_text_values",
            "block",
            f"These text columns have a value longer than {MAX_CATEGORY_CHARS} characters. {desc}. "
            "A value that long is free text and not a category, "
            "so leave the column out of the features, then train again.",
            list(long_text),
        )
    missing = {c: float(df[c].isna().mean()) for c in features + targets if df[c].isna().mean() > MISSING_WARN_FRAC}
    if missing:
        desc = ", ".join(f"{c} ({v:.0%})" for c, v in missing.items())
        report.add(
            "heavy_missingness", "warn", f"These columns have more than half the values missing: {desc}.", list(missing)
        )

    # --- target ---------------------------------------------------------------
    if problem_type == "regression" and targets:
        for t in targets:
            y = _numeric(df[t])
            if y.notna().sum() >= 2 and y.nunique(dropna=True) <= 1:
                report.add(
                    "constant_target",
                    "block",
                    f"The target '{t}' has one value in every row, so there is nothing to predict and R² is "
                    "undefined. Choose a target that varies, then train again.",
                    [t],
                )
                continue
            if y.notna().sum() < 3:
                continue
            y_present = y.dropna()
            if (
                target_transform != "log"
                and len(y_present) >= MIN_ROWS
                and float(y_present.min()) > 0
                and float(y_present.median()) > 0
            ):
                skew = float(y_present.skew())
                if skew > SKEW_WARN and float(y_present.max()) > SKEW_MAX_OVER_MEDIAN * float(y_present.median()):
                    report.add(
                        "skewed_target",
                        "warn",
                        f"The target '{t}' is strongly skewed to the right (skewness {skew:.1f}), "
                        "so the few largest values control the model and the R². "
                        "Set Target transform to Log to fit the logarithm of the target.",
                        [t],
                    )
            for c in features:
                if c == t:
                    report.add(
                        "target_as_feature",
                        "block",
                        f"'{c}' is both a feature and the target. "
                        "Remove the column from the features, then train again.",
                        [c],
                    )
                    continue
                x = _numeric(df[c])
                mask = x.notna() & y.notna()
                if mask.sum() < 3 or x[mask].std() == 0 or y[mask].std() == 0:
                    continue
                r = float(np.corrcoef(x[mask], y[mask])[0, 1])
                if abs(r) >= LEAK_BLOCK_R:
                    report.add(
                        "target_leakage",
                        "block",
                        f"'{c}' has |r| = {abs(r):.4f} with the target '{t}', "
                        "so the column is the target in another form. "
                        "Remove the column, then train again.",
                        [c],
                    )
                elif abs(r) >= LEAK_WARN_R:
                    report.add(
                        "near_target_leakage",
                        "warn",
                        f"'{c}' has |r| = {abs(r):.3f} with the target '{t}', "
                        "so check that the column is available before the "
                        "target is known.",
                        [c],
                    )
                if abs(r) >= LEAK_WARN_R:
                    continue
                # Pearson r misses a curved copy of the target, such as its square or its
                # logarithm. The rank correlation is 1 for every monotonic copy.
                rho = float(x[mask].rank().corr(y[mask].rank()))
                if not np.isfinite(rho):
                    continue
                if abs(rho) >= LEAK_BLOCK_R:
                    report.add(
                        "target_leakage",
                        "block",
                        f"'{c}' has a rank correlation of {abs(rho):.4f} with the target '{t}', "
                        "and the column puts the rows in the same order as the target, "
                        "so it is the target in another form. "
                        "Remove the column, then train again.",
                        [c],
                    )
                elif abs(rho) >= LEAK_WARN_R:
                    report.add(
                        "near_target_leakage",
                        "warn",
                        f"'{c}' has a rank correlation of {abs(rho):.3f} with the target '{t}', "
                        "so check that the column is available before the "
                        "target is known.",
                        [c],
                    )
    elif problem_type == "classification" and targets:
        t = targets[0]
        # A row with a blank target is not in the run, so a blank is not a class.
        y = df[t].dropna().astype(str)
        counts = y.value_counts()
        n_classes = int(len(counts))
        if n_classes < 2:
            report.add(
                "single_class",
                "block",
                f"The target '{t}' has one class, so a classifier has nothing to tell apart. "
                "Choose a target with two or more classes, then train again.",
                [t],
            )
        numeric_target = _numeric(df[t])
        if (
            n_classes > MAX_CLASSES_NUMERIC
            and numeric_target.notna().mean() > 0.95
            and n_classes > CONTINUOUS_CLASS_FRAC * n
        ):
            report.add(
                "continuous_target_as_classes",
                "block",
                f"The target '{t}' is numeric with {n_classes} distinct values in {n} rows, so each value would be "
                "its own class and most test classes would never appear in training. Choose Regression for a "
                "measured quantity, or bin the target into classes, then train again.",
                [t],
            )
        if n_classes >= 2:
            minority = counts.iloc[-1]
            frac = float(minority / len(y))
            if frac < IMBALANCE_WARN_FRAC:
                report.add(
                    "class_imbalance",
                    "warn",
                    f"The smallest class '{counts.index[-1]}' is {frac:.1%} of rows ({int(minority)} of {len(y)}), "
                    "so accuracy alone looks good for a model that never predicts it.",
                    [t],
                )
            if cv_folds and int(minority) < cv_folds:
                report.add(
                    "class_smaller_than_folds",
                    "warn",
                    f"Class '{counts.index[-1]}' has {int(minority)} rows, fewer than the {cv_folds} folds requested, "
                    "so stratified folds cannot each contain it.",
                    [t],
                )
            if int(minority) < 2:
                report.add(
                    "singleton_class",
                    "warn",
                    f"Class '{counts.index[-1]}' has one row, "
                    "which cannot appear in both the training set and the test set.",
                    [t],
                )
        for c in features:
            if c == t:
                report.add(
                    "target_as_feature",
                    "block",
                    f"'{c}' is both a feature and the target. Remove the column from the features, then train again.",
                    [c],
                )
                continue
            s = df[c]
            if s.astype(str).equals(y):
                report.add(
                    "target_leakage",
                    "block",
                    f"'{c}' is identical to the target '{t}', so remove the column, then train again.",
                    [c],
                )
                continue
            k = s.nunique(dropna=True)
            # Only a value seen at least twice is evidence of a mapping; with one row
            # per value every column maps one to one (probe of 2026-12-18, 5 rows).
            if 1 < k <= max(2 * n_classes, 4) and n >= 2 * k:
                per_value = df.groupby(s.astype(str), observed=True)[t].nunique()
                if int(per_value.max()) == 1 and n_classes > 1:
                    report.add(
                        "target_leakage",
                        "block",
                        f"Every value of '{c}' maps to exactly one class of '{t}', "
                        "so the column is the target in another form. "
                        "Remove the column, then train again.",
                        [c],
                    )
    return report
