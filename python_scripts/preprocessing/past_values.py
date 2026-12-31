"""Past values of a column as new feature columns, for a forecast.

A table of repeated readings has one row for each time, and often for each site. A
model of DiGiTerra reads one row at a time, so it cannot use the reading of the day
before unless that reading is in a column of the row. This module adds such columns.
For each selected column it adds the value a number of time steps before the row, and
the mean of the readings over a number of steps. The smallest number of steps back is
the distance of the forecast: with a smallest value of 7 and daily readings the model
predicts 7 days ahead.

Rules that keep the value of the row and of later rows out of the new columns:

* A past value is looked up by time, not by row position. A reading is used for
  "n steps before" only when its time is within half a step of that time, so a gap in
  the record gives a blank and not the reading of some other time.
* Every reading that enters a new column is at least half a step earlier than the row.
* The lookup stays within one site. A reading of one site never enters a row of another.
* A mean ends at the smallest number of steps back, so the mean has no reading later
  than the newest single past value.

Rows whose past readings are missing keep a blank in the new column. The training run
and the prediction remove such rows when the column is a feature of the model, because
a column mean is not a stand-in for the reading of a missing day.
"""

from __future__ import annotations

import math
import re
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from python_scripts.preprocessing.dates import FORMS, compact_dates, number_dates, read_dates

STORE_KEY = "past_values"
MAX_STEPS = 10_000
MAX_NEW_COLUMNS = 200
# A mean is given when at least this share of the readings of its window are present.
MEAN_MIN_SHARE = 0.5

_LAST_VALUE: ContextVar = ContextVar("digiterra_last_value", default=None)


@dataclass
class PastValuesSpec:
    """The request for past-value columns, in the form a bundle stores.

    step is the time between two readings: seconds for a date column, the number
    itself for a numeric time column. None asks the module to measure the step.
    """

    time_column: str
    columns: list[str]
    lags: list[int]
    windows: list[int] = field(default_factory=list)
    site_column: str | None = None
    step: float | None = None
    time_kind: str | None = None
    # "day_first" or "month_first" when the time column has dates such as 31/01/2024.
    # A later table (the prediction file) is read in the same order.
    date_order: str | None = None

    def __post_init__(self):
        if not isinstance(self.date_order, str) or self.date_order not in ("day_first", "month_first"):
            self.date_order = None
        self.time_column = str(self.time_column or "").strip()
        self.site_column = str(self.site_column).strip() if self.site_column not in (None, "") else None
        self.columns = [str(c) for c in (self.columns or [])]
        self.lags = sorted({_whole_steps(v, "Steps back") for v in (self.lags or [])})
        self.windows = sorted({_whole_steps(v, "Mean over") for v in (self.windows or [])})
        if not self.time_column:
            raise ValueError("Select the time column.")
        if not self.columns:
            raise ValueError("Select one column or more whose past values become new columns.")
        if not self.lags:
            raise ValueError("Enter one number of steps back or more, such as 1, 2, 3.")
        if any(w < 2 for w in self.windows):
            raise ValueError("A mean needs 2 steps or more. Enter values such as 7, 30.")
        if self.time_column in self.columns:
            raise ValueError("The time column cannot also be a column for past values.")
        if self.site_column and self.site_column in self.columns:
            raise ValueError("The site column cannot also be a column for past values.")
        if self.site_column and self.site_column == self.time_column:
            raise ValueError("One column is selected as the time column and as the site column. Select two columns.")
        count = len(self.columns) * (len(self.lags) + len(self.windows))
        if count > MAX_NEW_COLUMNS:
            raise ValueError(
                f"This request adds {count} columns, and the limit is {MAX_NEW_COLUMNS}. "
                "Select fewer columns, steps, or means."
            )
        if self.step is not None:
            self.step = float(self.step)
            if not math.isfinite(self.step):
                raise ValueError("The time between readings is too large to use. Enter a smaller number.")
            if self.step <= 0:
                raise ValueError("The time between readings has to be a number above 0.")

    @property
    def horizon(self) -> int:
        """Steps between the newest past value and the row: the distance of the forecast."""
        return self.lags[0]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> PastValuesSpec:
        keys = ("time_column", "columns", "lags", "windows", "site_column", "step", "time_kind", "date_order")
        return cls(**{k: value.get(k) for k in keys if k in value})


def _whole_steps(value, label: str) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} takes whole numbers, such as 1, 2, 3. '{value}' is not a number.") from None
    if not math.isfinite(number) or number != int(number) or number < 1:
        raise ValueError(f"{label} takes whole numbers of 1 or more. {value} is not one.")
    if number > MAX_STEPS:
        raise ValueError(f"{label} takes values up to {MAX_STEPS:,}. {value} is larger.")
    return int(number)


def parse_steps(text, label: str) -> list[int]:
    """Read "1, 2, 7" or a list into whole numbers."""
    if text is None:
        return []
    if isinstance(text, (list, tuple)):
        items = list(text)
    else:
        items = [part for part in str(text).replace(";", ",").replace(" ", ",").split(",") if part.strip()]
    return [_whole_steps(item, label) for item in items]


def time_keys(values: pd.Series, column: str, order: str | None = None) -> tuple[np.ndarray, str]:
    """The times of a column as float64, and "number" or "datetime".

    A date column gives seconds since 1970 in UTC. A column of numbers is used as it is.
    """
    present = values.notna()
    if not present.all():
        raise ValueError(
            f"The time column '{column}' has {int((~present).sum()):,} blank cells. Each row needs a time."
        )
    if pd.api.types.is_bool_dtype(values):
        raise ValueError(f"The time column '{column}' has true and false values, which are not times.")
    compact = None if pd.api.types.is_datetime64_any_dtype(values) else compact_dates(values)
    if compact is not None:
        # 20240131 is a date. As a number the step from 31 January to 1 February would be 70.
        return compact.astype("datetime64[ns, UTC]").astype("int64").to_numpy() / 1e9, "datetime"
    if pd.api.types.is_numeric_dtype(values):
        keys = values.to_numpy(dtype=float)
        if not np.isfinite(keys).all():
            raise ValueError(f"The time column '{column}' has values that are not finite numbers.")
        return keys, "number"
    if not pd.api.types.is_datetime64_any_dtype(values):
        as_number = pd.to_numeric(values, errors="coerce")
        if as_number.notna().all():
            return as_number.to_numpy(dtype=float), "number"
    # The cells of the column settle together which number of 03/04/2024 is the day.
    as_time = read_dates(values, column, order)[0]
    if as_time.isna().any():
        sample = values[as_time.isna()].iloc[0]
        raise ValueError(
            f"The time column '{column}' has values such as '{sample}', which DiGiTerra does not read as a date "
            f"or as a number. Write the dates as {FORMS}."
        )
    seconds = as_time.astype("datetime64[ns, UTC]").astype("int64").to_numpy() / 1e9
    return seconds, "datetime"


# A zone counts only right after a clock time, so the day of "06:00 2024-01-05" is not read as one.
_ZONE_AT_END = re.compile(
    r"\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(Z|[A-Z]{3,5}|[+-]\d{2}(?::?\d{2})?)\s*$", re.IGNORECASE
)
_HAS_CLOCK = re.compile(r"\d{1,2}:\d{2}")


def time_zones(values: pd.Series) -> list[str]:
    """The time zones written in a column of date text, such as ["+05:00", "Z", "none"].

    "none" stands for cells with a time and no zone. A column of numbers, of dates
    without a time of day, or of dates that the file reader already parsed gives [].
    """
    if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
        return []
    found = set()
    for cell in values.dropna().astype(str).str.strip().unique():
        if not _HAS_CLOCK.search(cell):
            continue
        match = _ZONE_AT_END.search(cell)
        if match:
            zone = match.group(1).upper()
            if zone[0] in "+-":
                # +0530, +05:30 and +05 are one way each of writing an offset.
                digits = zone[1:].replace(":", "").ljust(4, "0")
                zone = f"{zone[0]}{digits[:2]}:{digits[2:]}"
            found.add("Z" if zone in {"Z", "UTC", "GMT", "+00:00", "-00:00"} else zone)
        else:
            found.add("none")
    return sorted(found)


def check_time_zones(values: pd.Series, column: str) -> str:
    """Stop for a column that mixes times with and without a zone. Returns a note for several zones."""
    zones = time_zones(values)
    named = [z for z in zones if z.isalpha() and z not in ("Z", "none")]
    if named:
        raise ValueError(
            f"The time column '{column}' has times with a time zone written as letters ({', '.join(named)}). "
            "DiGiTerra does not read such a name. Write the zone as an offset, such as 06:00-05:00, "
            "then upload the file again."
        )
    if "none" in zones and len(zones) > 1:
        stated = ", ".join(z for z in zones if z != "none")
        raise ValueError(
            f"The time column '{column}' has times with a time zone ({stated}) and times with no time zone. "
            "DiGiTerra cannot tell how far apart such times are. Write every time in one time zone, "
            "then upload the file again."
        )
    if len(zones) > 1:
        return (
            f" The times of the column state {len(zones)} offsets from UTC ({', '.join(zones)}), as two time "
            "zones or a daylight-saving change give. DiGiTerra places each time by its offset, and readings "
            "at one local hour are not always one step apart."
        )
    return ""


def parse_time_step(value) -> tuple[float | None, bool]:
    """The typed time between readings as (number, has_unit). With a unit the number is seconds.

    "" gives (None, False). 900 gives (900.0, False). "15 min", "1 h" and "1D" give seconds.
    """
    if value in (None, ""):
        return None, False
    if isinstance(value, bool):
        raise ValueError("The time between readings has to be a number above 0.")
    if isinstance(value, (int, float)):
        return float(value), False
    text = str(value).strip()
    match = re.fullmatch(r"([-+]?[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*([A-Za-z]*)", text)
    units = {"s": 1.0, "sec": 1.0, "second": 1.0, "min": 60.0, "minute": 60.0, "h": 3600.0, "hr": 3600.0}
    units.update({"hour": 3600.0, "d": 86400.0, "day": 86400.0, "w": 604800.0, "week": 604800.0})
    if match:
        unit = match.group(2).lower()
        unit = unit[:-1] if len(unit) > 1 and unit.endswith("s") else unit
        if not unit:
            return float(match.group(1)), False
        if unit in units:
            return float(match.group(1)) * units[unit], True
    raise ValueError(
        f"The time between readings '{text[:40]}' was not understood. Enter a number, or a number with "
        "s, min, h, or d, such as 15 min or 1 d. Leave the field empty to use the most common time between readings."
    )


def date_order(values: pd.Series, column: str, order: str | None = None) -> tuple[str, str | None]:
    """The note and the order of day and month of a column of date text (see dates.read_dates).

    Numbers and settled dates give ("", None). order is the order of an earlier table.
    """
    if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
        return "", None
    if pd.to_numeric(values, errors="coerce").notna().all():
        return "", None
    _read, note, used = read_dates(values, column, order)
    return note, used


def date_order_note(values: pd.Series, column: str) -> str:
    """The note of date_order alone."""
    return date_order(values, column)[0]


def _site_labels(df: pd.DataFrame, spec: PastValuesSpec) -> np.ndarray:
    if not spec.site_column:
        return np.zeros(len(df), dtype=int)
    sites = df[spec.site_column]
    if sites.isna().any():
        raise ValueError(
            f"The site column '{spec.site_column}' has {int(sites.isna().sum()):,} blank cells. Each row needs a site."
        )
    return sites.astype(str).to_numpy()


def measure_step(keys: np.ndarray, sites: np.ndarray) -> float:
    """The most common time between two consecutive readings of a site."""
    gaps = []
    for site in pd.unique(sites):
        times = np.sort(keys[sites == site])
        if len(times) > 1:
            gaps.append(np.diff(times))
    gaps = np.concatenate(gaps) if gaps else np.array([])
    gaps = gaps[gaps > 0]
    if gaps.size == 0:
        raise ValueError("There is no earlier reading to use because the table has fewer than 2 times for each site.")
    # Times written with rounding differ by small amounts. Gaps are counted in bins of
    # one thousandth of the median gap, and the step is the median of the fullest bin.
    median = float(np.median(gaps))
    bins = np.round(gaps / (median / 1000.0)).astype(np.int64)
    values, counts = np.unique(bins, return_counts=True)
    common = values[np.argmax(counts)]
    return float(np.median(gaps[bins == common]))


def duration_text(steps: int, step: float, kind: str) -> str:
    """A number of steps in words: "15 min", "2 d", or "3 steps" for a numeric time column."""
    if kind != "datetime":
        return "1 step" if steps == 1 else f"{steps} steps"
    seconds = steps * step
    for size, unit in ((86400.0, "d"), (3600.0, "h"), (60.0, "min")):
        count = seconds / size
        if count >= 1 and abs(count - round(count)) < 1e-6:
            return f"{int(round(count))} {unit}"
    if seconds >= 86400:
        return f"{seconds / 86400:.3g} d"
    if seconds >= 3600:
        return f"{seconds / 3600:.3g} h"
    if seconds >= 60:
        return f"{seconds / 60:.3g} min"
    return f"{seconds:.3g} s"


def lag_name(column: str, lag: int, step: float, kind: str) -> str:
    return f"{column} [{duration_text(lag, step, kind)} before]"


def mean_name(column: str, window: int, horizon: int, step: float, kind: str) -> str:
    return f"{column} [mean of {duration_text(window, step, kind)} to {duration_text(horizon, step, kind)} before]"


def _lookup(times: np.ndarray, values: np.ndarray, wanted: np.ndarray, tolerance: float) -> np.ndarray:
    """values at the reading nearest each wanted time, blank when none is within tolerance.

    times is sorted and has no repeats.
    """
    right = np.searchsorted(times, wanted, side="left")
    left = right - 1
    out = np.full(len(wanted), np.nan)
    best = np.full(len(wanted), np.inf)
    for candidate in (left, right):
        ok = (candidate >= 0) & (candidate < len(times))
        position = np.where(ok, candidate, 0)
        distance = np.where(ok, np.abs(times[position] - wanted), np.inf)
        better = distance < best
        out = np.where(better, values[position], out)
        best = np.where(better, distance, best)
    out[best >= tolerance] = np.nan
    return out


def _window_mean(times, values, low, high, need: int) -> np.ndarray:
    """Mean of the readings with low < time < high, blank with fewer than need readings."""
    present = np.isfinite(values)
    total = np.concatenate([[0.0], np.cumsum(np.where(present, values, 0.0))])
    count = np.concatenate([[0], np.cumsum(present.astype(int))])
    first = np.searchsorted(times, low, side="right")
    last = np.searchsorted(times, high, side="left")
    last = np.maximum(last, first)
    n = count[last] - count[first]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (total[last] - total[first]) / n
    mean[n < need] = np.nan
    return mean


def add_past_values(df: pd.DataFrame, spec: PastValuesSpec, stop_when_empty: bool = False) -> tuple[pd.DataFrame, dict]:
    """Return a copy of df with the past-value columns added, and a summary.

    The rows keep their order and their labels. spec.step and spec.time_kind are filled
    when they were empty, so a later table (the prediction file) uses the same step.
    """
    for name in [spec.time_column, *spec.columns] + ([spec.site_column] if spec.site_column else []):
        if name not in df.columns:
            raise ValueError(f"The table has no column '{name}'.")
    typed_step = spec.step is not None
    zone_note = check_time_zones(df[spec.time_column], spec.time_column)
    order_note, day_month = date_order(df[spec.time_column], spec.time_column, spec.date_order)
    zone_note += order_note + number_dates(df[spec.time_column], spec.time_column)
    keys, kind = time_keys(df[spec.time_column], spec.time_column, day_month)
    if spec.time_kind and spec.time_kind != kind:
        was = "dates" if spec.time_kind == "datetime" else "numbers"
        raise ValueError(
            f"The time column '{spec.time_column}' had {was} in the training table and does not in this table."
        )
    sites = _site_labels(df, spec)
    frame = pd.DataFrame({"site": sites, "time": keys})
    repeated = frame.duplicated(keep=False)
    if repeated.any():
        example = df[spec.time_column][repeated.to_numpy()].iloc[0]
        if spec.site_column:
            site = frame["site"][repeated].iloc[0]
            raise ValueError(
                f"{int(repeated.sum()):,} rows share a site and a time, for example site {site} at '{example}'. "
                f"Each site can have one row for a time.{order_note}"
            )
        raise ValueError(
            f"{int(repeated.sum()):,} rows share a time, for example '{example}'. Each time can have one row. "
            f"When the table has several sites, select the site column.{order_note}"
        )
    step = spec.step if spec.step else measure_step(keys, sites)
    tolerance = step / 2.0
    horizon = spec.horizon

    numeric = {}
    for column in spec.columns:
        values = pd.to_numeric(df[column], errors="coerce")
        bad = values.isna() & df[column].notna()
        if bad.any():
            raise ValueError(
                f"The column '{column}' has values such as '{df[column][bad].iloc[0]}', which are not numbers. "
                "Past values are made for columns of numbers."
            )
        numeric[column] = values.to_numpy(dtype=float)

    new_names: list[str] = []
    plan = []
    for column in spec.columns:
        for lag in spec.lags:
            plan.append((lag_name(column, lag, step, kind), column, "lag", lag))
        for window in spec.windows:
            plan.append((mean_name(column, window, horizon, step, kind), column, "mean", window))
    taken = set(map(str, df.columns))
    for name, *_rest in plan:
        if name in taken:
            raise ValueError(f"The table already has a column named '{name}'. Rename or remove that column.")
        taken.add(name)
        new_names.append(name)

    new = {name: np.full(len(df), np.nan) for name in new_names}
    gaps = 0
    site_rows = {}
    for site in pd.unique(sites):
        rows = np.flatnonzero(sites == site)
        order = rows[np.argsort(keys[rows], kind="mergesort")]
        times = keys[order]
        site_rows[str(site)] = int(len(order))
        if len(times) > 1:
            gaps += int((np.diff(times) > 1.5 * step).sum())
        for name, column, what, n in plan:
            values = numeric[column][order]
            if what == "lag":
                new[name][order] = _lookup(times, values, times - n * step, tolerance)
            else:
                # The n readings at horizon, horizon + 1, ... steps before the row.
                high = times - (horizon - 0.5) * step
                low = times - (horizon + n - 0.5) * step
                new[name][order] = _window_mean(times, values, low, high, max(1, math.ceil(n * MEAN_MIN_SHARE)))

    out = df.copy()
    added = pd.DataFrame(new, index=df.index)
    out = pd.concat([out, added], axis=1)
    complete = added.notna().all(axis=1)
    spec.step = float(step)
    spec.time_kind = kind
    spec.date_order = day_month
    target_lags = {column: lag_name(column, horizon, step, kind) for column in spec.columns}
    summary = {
        "spec": spec.to_dict(),
        "new_columns": new_names,
        "last_value_columns": target_lags,
        "rows": int(len(df)),
        "rows_complete": int(complete.sum()),
        "rows_incomplete": int((~complete).sum()),
        "sites": int(len(site_rows)),
        "gaps": gaps,
        "step_text": duration_text(1, step, kind) if kind == "datetime" else f"{step:g}",
        "horizon_text": duration_text(horizon, step, kind),
    }
    # The page stops here. A prediction file goes on, and its rows without history get their own message.
    if stop_when_empty and len(df) and not complete.any():
        typed = " Leave the time between readings empty to use the most common one." if typed_step else ""
        raise ValueError(
            f"No row has an earlier reading for every new column with {summary['step_text']} between readings. "
            f"Check the time column, the site column, and the steps back.{typed}{zone_note}"
        )
    summary["time_zone_note"] = zone_note.strip() or None
    summary["note"] = describe(summary)
    return out, summary


def describe(summary: dict | None) -> str | None:
    """One paragraph on the past-value columns of a table, for the page and the run record."""
    if not summary:
        return None
    spec = summary["spec"]
    sites = summary.get("sites", 1)
    site_part = (
        f" The values come from the same site (column '{spec['site_column']}', {sites:,} sites)."
        if spec.get("site_column")
        else ""
    )
    unit = "" if spec.get("time_kind") == "datetime" else " in the units of the time column"
    gap_part = ""
    if summary.get("gaps"):
        gap_part = f" The record has {summary['gaps']:,} gaps longer than one step."
    zone_part = f" {summary['time_zone_note']}" if summary.get("time_zone_note") else ""
    return (
        f"{len(summary['new_columns'])} past-value columns were added from column '{spec['time_column']}' "
        f"with {summary['step_text']}{unit} between readings. A model with these columns predicts "
        f"{summary['horizon_text']} ahead.{site_part}{gap_part}{zone_part} "
        f"{summary['rows_incomplete']:,} of {summary['rows']:,} rows have no earlier reading for a new column. "
        "A run that uses the column removes these rows."
    )


def remove_past_columns(df: pd.DataFrame, summary: dict | None) -> pd.DataFrame:
    """df without the columns an earlier call added, so a second request starts from the file."""
    if not summary:
        return df
    drop = [c for c in summary.get("new_columns", []) if c in df.columns]
    return df.drop(columns=drop) if drop else df


def add_next_rows(df: pd.DataFrame, spec: PastValuesSpec) -> tuple[pd.DataFrame, int]:
    """Append one row for each site at the time one forecast distance after its last reading.

    The new rows have the time and the site and blanks elsewhere. After add_past_values
    the rows have the past values of the newest readings, so the model gives a
    prediction for a time the file does not have yet. Returns the frame and the row count.
    """
    keys, kind = time_keys(df[spec.time_column], spec.time_column, spec.date_order)
    if spec.step is None:
        raise ValueError("The time between readings is not recorded.")
    sites = _site_labels(df, spec)
    rows = []
    for site in pd.unique(sites):
        mask = sites == site
        last_position = np.flatnonzero(mask)[np.argmax(keys[mask])]
        row = {c: np.nan for c in df.columns}
        last_time = df[spec.time_column].iloc[last_position]
        if kind == "datetime":
            stamp = pd.Timestamp(float(keys[last_position]), unit="s", tz="UTC") + pd.to_timedelta(
                spec.horizon * spec.step, unit="s"
            )
            original = df[spec.time_column]
            if compact_dates(original) is not None and stamp == stamp.normalize():
                # A column written as 20240131 gets its new date in the same form.
                row[spec.time_column] = int(stamp.strftime("%Y%m%d"))
            elif pd.api.types.is_datetime64_any_dtype(original):
                row[spec.time_column] = stamp if original.dt.tz is not None else stamp.tz_localize(None)
            else:
                # The new time is written year first, which has one reading beside any other date.
                has_zone = time_zones(pd.Series([str(last_time)])) not in ([], ["none"])
                written = original.dropna().astype(str)
                if stamp == stamp.normalize() and not has_zone and not written.str.contains(":").any():
                    # A column of dates without a time of day gets a date without one.
                    row[spec.time_column] = stamp.strftime("%Y-%m-%d")
                else:
                    row[spec.time_column] = (stamp if has_zone else stamp.tz_localize(None)).isoformat()
        else:
            row[spec.time_column] = float(keys[last_position]) + spec.horizon * spec.step
        if spec.site_column:
            row[spec.site_column] = df[spec.site_column].iloc[last_position]
        rows.append(row)
    extra = pd.DataFrame(rows, columns=df.columns)
    if pd.api.types.is_integer_dtype(df[spec.time_column]) and pd.api.types.is_numeric_dtype(extra[spec.time_column]):
        if (extra[spec.time_column] == extra[spec.time_column].round()).all():
            extra[spec.time_column] = extra[spec.time_column].astype(df[spec.time_column].dtype)
    out = pd.concat([df, extra], axis=0, ignore_index=True)
    return out, len(extra)


def forecast_distance(config: dict | None, features: list[str]) -> tuple[int, float, str]:
    """How far ahead a model with these features forecasts: (steps, one step, text).

    The distance is the smallest number of steps back among the past-value features
    of the model. A mean ends at the smallest steps back of the request. Returns
    (0, 0.0, "") for a model without past-value features.
    """
    if not isinstance(config, dict) or not isinstance(config.get("spec"), dict):
        return 0, 0.0, ""
    spec = PastValuesSpec.from_dict(config["spec"])
    if not spec.step:
        return 0, 0.0, ""
    features = {str(f) for f in features or []}
    step, kind = float(spec.step), spec.time_kind or "number"
    used = [lag for lag in spec.lags if any(lag_name(c, lag, step, kind) in features for c in spec.columns)]
    if any(mean_name(c, w, spec.horizon, step, kind) in features for c in spec.columns for w in spec.windows):
        used.append(spec.horizon)
    if not used:
        return 0, 0.0, ""
    steps = min(used)
    return steps, step, duration_text(steps, step, kind)


def prediction_file_columns(config: dict | None, features: list[str]) -> list[str] | None:
    """The columns that a prediction file needs for a model with past-value features.

    The past-value columns are made from the rows of the file, so the file needs the
    site column, the time column and the source columns in their place. Other features
    of the model follow. Returns None for a model without past-value features.
    """
    if not isinstance(config, dict) or not isinstance(config.get("spec"), dict):
        return None
    made = [str(c) for c in config.get("new_columns") or []]
    features = [str(f) for f in features or []]
    if not any(f in made for f in features):
        return None
    spec = PastValuesSpec.from_dict(config["spec"])
    names = ([spec.site_column] if spec.site_column else []) + [spec.time_column, *spec.columns]
    names += [f for f in features if f not in made]
    return list(dict.fromkeys(str(n) for n in names))


def prepare_prediction_table(data: pd.DataFrame, config: dict, features: list[str]) -> tuple[pd.DataFrame, str]:
    """The prediction file with the past-value columns of the training run, and a note.

    config is the "past_values" entry of the inference settings. The columns are made
    from the rows of the file, so the file needs the time column, the site column and
    the source columns, with the readings that come before the rows to predict.
    When every feature of the model is a past-value column, the site column or the
    time column, one row is added for each site at the next forecast time. Rows with a
    blank in a past-value feature are removed, because no earlier reading is in the file.
    """
    spec = PastValuesSpec.from_dict(config["spec"])
    made = list(config.get("new_columns") or [])
    used = [c for c in made if c in features]
    if not used:
        return data, ""
    if all(c in data.columns for c in used):
        return data, "The file has the past-value columns of the model, and they were used as they are."
    present = [c for c in made if c in data.columns]
    if present:
        raise ValueError(
            f"The file has some past-value columns of the model and lacks others, such as '{used[0]}'. "
            "Upload the file without past-value columns. DiGiTerra makes them from the time column."
        )
    needed = [spec.time_column, *spec.columns] + ([spec.site_column] if spec.site_column else [])
    missing = [c for c in needed if c not in data.columns]
    if missing:
        raise ValueError(
            f"The model uses past values. The prediction file needs these columns of the training table: "
            f"{missing}. Add the columns with the earlier readings, then upload the file again."
        )
    known_ahead = set(made) | {spec.time_column, spec.site_column}
    added = 0
    if all(f in known_ahead for f in features):
        data, added = add_next_rows(data, spec)
    stated = spec.date_order
    data, summary = add_past_values(data, spec)
    has_history = data[used].notna().all(axis=1)
    removed = int((~has_history).sum())
    # The added rows are the last rows. An added row without an earlier reading that the
    # model needs is removed with the other such rows, and its site has no forecast.
    is_added = np.arange(len(data)) >= len(data) - added
    without = is_added & ~has_history.to_numpy()
    no_forecast = int(without.sum())
    no_forecast_sites = [str(v) for v in data.loc[without, spec.site_column]] if spec.site_column else []
    if removed == len(data):
        furthest = max(spec.lags + [spec.horizon + w - 1 for w in spec.windows])
        raise ValueError(
            "No row of the prediction file has the earlier readings that the model needs. The file needs "
            f"readings up to {duration_text(furthest, spec.step, spec.time_kind)} before each row to predict."
            + (
                " Check also that the dates are written as in the training table."
                if spec.time_kind == "datetime"
                else ""
            )
        )
    data = data.loc[has_history].reset_index(drop=True)
    horizon = duration_text(spec.horizon, spec.step, spec.time_kind)
    parts = [f"The past-value columns of the model were made from the rows of this file ({horizon} ahead)."]
    forecasts = added - no_forecast
    if forecasts:
        rows = "1 row was added" if forecasts == 1 else f"{forecasts:,} rows were added"
        where = (
            (" for each site" if not no_forecast else ", one for each site with a forecast") if spec.site_column else ""
        )
        parts.append(f"{rows} for the time {horizon} after the last reading{where}, and the file has a forecast.")
    if no_forecast:
        reason = "because an earlier reading that the model needs is not in the file"
        if no_forecast_sites:
            listed = ", ".join(no_forecast_sites[:10]) + (" and others" if no_forecast > 10 else "")
            word = "site" if no_forecast == 1 else f"{no_forecast:,} sites"
            parts.append(f"No forecast for {word} {listed}, {reason}.")
        else:
            parts.append(f"The file has no forecast, {reason}.")
    removed -= no_forecast
    if removed:
        rows = "1 row has" if removed == 1 else f"{removed:,} rows have"
        parts.append(f"{rows} no prediction, because an earlier reading is not in the file.")
    if stated and summary["spec"].get("date_order"):
        words = "day first" if stated == "day_first" else "month first"
        parts.append(f"The dates of column '{spec.time_column}' were read with the {words}, as in the training table.")
    elif summary.get("time_zone_note"):
        parts.append(summary["time_zone_note"])
    return data, " ".join(parts)


# --- The score of repeating the last value -------------------------------------


def set_last_value(series: pd.Series | None):
    """Make series (the newest past value of the target, by row label) available to the pipeline."""
    return _LAST_VALUE.set(series)


def reset_last_value(token) -> None:
    try:
        _LAST_VALUE.reset(token)
    except (ValueError, RuntimeError):
        _LAST_VALUE.set(None)


def get_last_value() -> pd.Series | None:
    return _LAST_VALUE.get()


def last_value_score(y_test, y_pred, last_value: pd.Series, horizon_text: str = "") -> dict | None:
    """Score "the value does not change" on the test rows, next to the model.

    The forecast that repeats the newest past value needs no model. A model that does
    not have a smaller error than this forecast has not learned to forecast. R² alone
    does not show this: on a slowly changing record the repeated value has a high R².
    """
    measured = pd.Series(np.asarray(y_test, dtype=float).ravel(), index=getattr(y_test, "index", None))
    predicted = pd.Series(np.asarray(y_pred, dtype=float).ravel(), index=measured.index)
    last = pd.to_numeric(last_value.reindex(measured.index), errors="coerce")
    keep = np.isfinite(measured) & np.isfinite(predicted) & np.isfinite(last)
    n = int(keep.sum())
    if n < 2:
        return None
    m, p, r = measured[keep].to_numpy(), predicted[keep].to_numpy(), last[keep].to_numpy()
    model_rmse = float(np.sqrt(np.mean((m - p) ** 2)))
    last_rmse = float(np.sqrt(np.mean((m - r) ** 2)))
    model_mae = float(np.mean(np.abs(m - p)))
    last_mae = float(np.mean(np.abs(m - r)))
    spread = float(np.sum((m - m.mean()) ** 2))
    last_r2 = float(1 - np.sum((m - r) ** 2) / spread) if spread > 0 else None
    model_r2 = float(1 - np.sum((m - p) ** 2) / spread) if spread > 0 else None
    if last_rmse > 0:
        change = 100.0 * (1 - model_rmse / last_rmse)
    else:
        change = None
    better = bool(model_rmse < last_rmse)
    ahead = f" {horizon_text} ahead" if horizon_text else ""
    if change is None:
        sentence = "Repeating the last value has no error on the test rows, and no model can score higher."
    elif better:
        sentence = (
            f"The error of the model (RMSE {model_rmse:.4g}) is {abs(change):.0f}% smaller than the error of "
            f"repeating the last value (RMSE {last_rmse:.4g}) on {n:,} test rows{ahead}."
        )
    else:
        sentence = (
            f"The error of the model (RMSE {model_rmse:.4g}) is not smaller than the error of repeating the "
            f"last value (RMSE {last_rmse:.4g}) on {n:,} test rows{ahead}."
        )
    return {
        "description": "Repeating the last value",
        "test_rows": n,
        "model_rmse": model_rmse,
        "last_value_rmse": last_rmse,
        "model_mae": model_mae,
        "last_value_mae": last_mae,
        "model_r2": model_r2,
        "last_value_r2": last_r2,
        "rmse_change_percent": change,
        "model_beats_last_value": better,
        "sentence": sentence,
    }


__all__ = [
    "STORE_KEY",
    "PastValuesSpec",
    "add_next_rows",
    "add_past_values",
    "describe",
    "duration_text",
    "get_last_value",
    "lag_name",
    "last_value_score",
    "mean_name",
    "measure_step",
    "parse_steps",
    "forecast_distance",
    "prediction_file_columns",
    "parse_time_step",
    "prepare_prediction_table",
    "remove_past_columns",
    "reset_last_value",
    "set_last_value",
    "time_keys",
]
