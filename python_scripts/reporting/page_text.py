"""Names and number signs for the files of a run, the same as on the pages.

The report, the model card and the workbook show the settings of a run. The option names are those
of the forms, and a number has a minus sign and a power of ten in place of a hyphen and the letter e.
"""

import re

BLANK_COLUMNS = {
    "indicator": "Feature columns only",
    "target": "Target columns only",
    "indicatorAndTarget": "Feature and target columns",
    "all": "All columns",
}
BLANK_ACTIONS = {
    "none": "Remove rows with blanks",
    "mean": "Fill with column mean",
    "median": "Fill with column median",
}
ZERO_ACTIONS = {
    "none": "Keep zeros",
    "drop": "Remove rows with zeros",
    "mean": "Replace zeros with column mean",
    "median": "Replace zeros with column median",
}
SCALERS = {
    "standard": "Standard",
    "robust": "Robust",
    "quantile": "Quantile",
    "minmax": "Min-max",
    "none": "None",
}
TARGET_TRANSFORMS = {"log": "Log (base 10)", "log10": "Log (base 10)", "none": "None"}
CROSS_VALIDATION = {
    "KFold": "K-Fold",
    "StratifiedKFold": "Stratified K-Fold",
    "RepeatedKFold": "Repeated K-Fold",
    "RepeatedStratifiedKFold": "Repeated Stratified K-Fold",
    "ShuffleSplit": "Shuffle Split",
    "StratifiedShuffleSplit": "Stratified Shuffle Split",
}
SELECTION = {
    "SelectKBest": "Select K Best",
    "RFE": "Recursive Feature Elimination",
    "SelectFromModel": "Select From Model",
}
OUTLIERS = {
    "IQR": "Interquartile Range (IQR)",
    "IsolationForest": "Isolation Forest",
    "LocalOutlierFactor": "Local Outlier Factor",
    "ZScore": "Z-Score (3σ rule)",
}
SEARCHES = {"grid": "Grid Search", "randomized": "Randomized Search", "bayesian": "Bayesian Optimization"}
TASKS = {"regression": "Regression", "classification": "Classification", "cluster": "Clustering"}

_NUMBER = re.compile(r"([-+]?)(\d+(?:\.\d+)?|\.\d+)(?:[eE]([-+]?\d+))?")
_RAISED = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def is_off(value) -> bool:
    """Whether a setting was left out: empty, or one of the words of the forms for it."""
    return str(value if value is not None else "none").strip().lower() in ("", "none", "no", "false")


def number_signs(text: str) -> str:
    """The text of a number with a minus sign and a power of ten: "-1e-05" is "−1 × 10⁻⁵". Other text stays."""
    found = _NUMBER.fullmatch(text)
    if not found:
        return text
    sign, digits, power = found.groups()
    sign = "−" if sign == "-" else sign
    return sign + digits + (f" × 10{str(int(power)).translate(_RAISED)}" if power else "")


def setting_value(value) -> str:
    """A hyperparameter as scikit-learn names it: True, False and None, and a list with commas."""
    if isinstance(value, dict):
        return ", ".join(f"{k}: {setting_value(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(setting_value(v) for v in value)
    if isinstance(value, float):
        # 1.0 and 1 are two settings of max_features: all features, and one feature.
        text = f"{value:.6g}"
        return number_signs(f"{text}.0" if text.lstrip("-").isdigit() else text)
    return number_signs(" ".join(str(value).split()))


def cleaning(blanks, fill, zeros, replace, columns: dict | None = None) -> list[tuple[str, str | None]]:
    """The settings for blanks and zeros in the order of the forms: the action, then the columns."""
    columns = columns or BLANK_COLUMNS
    fill, replace = str(fill or "none"), str(replace or "none")
    no_zeros = is_off(zeros) or replace == "none"
    return [
        ("Action for blanks", "Keep blanks" if is_off(blanks) else BLANK_ACTIONS.get(fill, f"Fill with {fill}")),
        ("Look for blanks in", None if is_off(blanks) else columns.get(str(blanks), str(blanks))),
        ("Action for zeros", "Keep zeros" if no_zeros else ZERO_ACTIONS.get(replace, f"Replace zeros with {replace}")),
        ("Look for zeros in", None if no_zeros else columns.get(str(zeros), str(zeros))),
    ]
