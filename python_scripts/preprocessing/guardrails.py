"""Data-quality and leakage checks that run before a model is trained.

A high score on a leaky or degenerate dataset is worse than no score, because
it reads as a result. These checks look at the modeling columns the user chose
and report what would mislead: a feature that is the target in disguise,
duplicate rows that land on both sides of the split, constant columns,
identifiers, very high cardinality, heavy missingness, class imbalance, and too
few rows for the requested validation. Findings that make the score
meaningless are blocking; the run stops unless the request sets allowUnsafe.
"""

from __future__ import annotations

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
            last = " To run the model without this check, open Advanced, then Data Checks, and give a reason."
        else:
            last = " This installation does not allow a run past a data check. Ask the operator to turn one on."
        return (
            "DiGiTerra stopped the run. The data checks found a problem that makes the result misleading. "
            + " ".join(lines)
            + last
        )


def _numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def run_guardrails(
    df: pd.DataFrame,
    indicator_names: list[str],
    predictor_names: list[str],
    problem_type: str,
    test_size: float = 0.2,
    cv_folds: int | None = None,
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
            "few_rows", "warn", f"The file has {n} rows. Estimates from fewer than {MIN_ROWS} rows are unstable."
        )
    test_rows = int(round(n * test_size))
    if test_rows < MIN_TEST_ROWS:
        report.add(
            "small_test_set",
            "warn",
            f"A test size of {test_size:.2f} gives {test_rows} test rows. "
            f"A test metric on fewer than {MIN_TEST_ROWS} rows is not reliable.",
        )
    dup_cols = features + targets
    if dup_cols:
        n_dup = int(df.duplicated(subset=dup_cols).sum())
        if n_dup:
            report.add(
                "duplicate_rows",
                "warn",
                (f"{n_dup:,} rows are exact duplicates" if n_dup != 1 else "1 row is an exact duplicate")
                + " across the modeling columns. A duplicate in "
                "both sides of the split inflates the test score.",
            )

    # --- features -------------------------------------------------------------
    constant = [c for c in features if df[c].nunique(dropna=True) <= 1]
    if constant:
        report.add(
            "constant_columns",
            "warn",
            f"These columns have one value and add no information. {', '.join(constant)}.",
            constant,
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
            f"These columns have one distinct integer per row, so a tree model can memorize them. "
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
            f"These text columns have many distinct values. One-hot encoding makes one column for each value. "
            f"{', '.join(high_card)}.",
            high_card,
        )
    missing = {c: float(df[c].isna().mean()) for c in features + targets if df[c].isna().mean() > MISSING_WARN_FRAC}
    if missing:
        desc = ", ".join(f"{c} ({v:.0%})" for c, v in missing.items())
        report.add(
            "heavy_missingness", "warn", f"These columns have more than half the values missing. {desc}.", list(missing)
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
                        f"'{c}' has |r| = {abs(r):.4f} with the target '{t}'. "
                        "The column is the target in another form. "
                        "Remove the column, then train again.",
                        [c],
                    )
                elif abs(r) >= LEAK_WARN_R:
                    report.add(
                        "near_target_leakage",
                        "warn",
                        f"'{c}' has |r| = {abs(r):.3f} with the target '{t}'. "
                        "Check that the column is available before the "
                        "target is known.",
                        [c],
                    )
    elif problem_type == "classification" and targets:
        t = targets[0]
        y = df[t].astype(str)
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
            frac = float(minority / n)
            if frac < IMBALANCE_WARN_FRAC:
                report.add(
                    "class_imbalance",
                    "warn",
                    f"The smallest class '{counts.index[-1]}' is {frac:.1%} of rows ({int(minority)} of {n}). Accuracy "
                    "alone will look good for a model that never predicts it.",
                    [t],
                )
            if cv_folds and int(minority) < cv_folds:
                report.add(
                    "class_smaller_than_folds",
                    "warn",
                    f"Class '{counts.index[-1]}' has {int(minority)} rows, fewer than the {cv_folds} folds requested. "
                    "stratified folds cannot each contain it.",
                    [t],
                )
            if int(minority) < 2:
                report.add(
                    "singleton_class",
                    "warn",
                    f"Class '{counts.index[-1]}' has one row. "
                    "The row cannot appear in both the training set and the test set.",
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
                    f"'{c}' is identical to the target '{t}'. Remove the column, then train again.",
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
                        f"Every value of '{c}' maps to exactly one class of '{t}'. "
                        "The column is the target in another form. "
                        "Remove the column, then train again.",
                        [c],
                    )
    return report
