"""Computer check: whether this computer has the memory, cores and disk for a run.

The check uses the standard library only. ``computer_summary`` describes the
computer once at launch. ``run_estimate`` compares one planned run (table
size, model, search and cross-validation settings) with that computer and
names a lighter setting when the run looks too heavy.

The memory figures are estimates from the size of the table and the model
family. They are conservative on purpose and are not measurements.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys
from pathlib import Path

GB = 1024**3

# Thresholds for the launch line.
RAM_FAIL_GB = 4
RAM_WARN_GB = 8
CORES_WARN = 4
DISK_FAIL_GB = 1
DISK_WARN_GB = 5

# Models whose memory grows with the square of the row count: a kernel,
# affinity or distance matrix of n x n doubles, or several of them.
QUADRATIC_MODELS = {
    "GaussianProcess": 3,
    "GaussianProcess_classifier": 3,
    "KernelRidge": 2,
    "spectral": 2,
    "affinity_propagation": 3,
    "agglo": 1,
}
# Models whose fit time grows with the square of the row count or faster.
# libsvm keeps a bounded kernel cache, so memory stays small.
SLOW_MODELS = {"SVM", "NuSVR", "SVC_classifier", "NuSVC_classifier", "meanshift"}
SLOW_ROWS = 20000
LINEAR_ALTERNATIVE = {
    "SVM": "LinearSVR",
    "NuSVR": "LinearSVR",
    "SVC_classifier": "LinearSVC",
    "NuSVC_classifier": "LinearSVC",
}
# Tree ensembles keep every tree in memory. Bytes per training row per tree,
# for fully grown trees (about two nodes per row, 64 bytes a node).
ENSEMBLE_MODELS = {
    "RF",
    "ExtraTrees",
    "RF_classifier",
    "ExtraTrees_classifier",
    "Bagging",
    "Bagging_classifier",
}
ENSEMBLE_BYTES_PER_ROW_TREE = 128
DEFAULT_TREES = 100

# Number of model fits for one run.
AUTOML_FITS = {"quick": 7 * 5 * 3 + 20 * 5, "medium": 7 * 5 * 3 + 50 * 5, "long": 7 * 5 * 3 + 200 * 5}
SAMPLE_ROWS = 5000


def _total_ram_bytes() -> int | None:
    if sys.platform == "win32":

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                _total_ram_bytes.available = int(status.ullAvailPhys)
                return int(status.ullTotalPhys)
        except (AttributeError, OSError):
            return None
        return None
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        pass
    if sys.platform == "darwin":
        try:
            import subprocess

            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    return None


def _available_ram_bytes(total: int | None) -> int | None:
    """Memory free for a new run. Linux reads MemAvailable, Windows reads the
    value GlobalMemoryStatusEx returned, and other systems use 60% of the
    total, because macOS reports most memory as in use by the file cache."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    available = getattr(_total_ram_bytes, "available", None)
    if available:
        return int(available)
    return int(total * 0.6) if total else None


def _system_name() -> str:
    """macOS 15.2, Windows 11, or the Linux distribution name."""
    name = platform.system()
    if name == "Darwin":
        version = platform.mac_ver()[0]
        return f"macOS {version}".strip()
    if name == "Windows":
        return f"Windows {platform.release()}".strip()
    if name == "Linux":
        try:
            return platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")
        except (OSError, AttributeError):
            return "Linux"
    return name or "Unknown system"


def _status(value: float | None, fail: float, warn: float) -> str:
    if value is None:
        return "unknown"
    if value < fail:
        return "fail"
    if value < warn:
        return "warn"
    return "pass"


def computer_summary(output_dir: Path | str | None = None) -> dict:
    """RAM, cores, free disk and system for the launch line on the Upload page."""
    total = _total_ram_bytes()
    available = _available_ram_bytes(total)
    cores = os.cpu_count()
    disk_path = Path(output_dir) if output_dir else Path.home()
    while not disk_path.exists() and disk_path != disk_path.parent:
        disk_path = disk_path.parent
    try:
        free_disk = shutil.disk_usage(disk_path).free
    except OSError:
        free_disk = None

    ram_gb = total / GB if total else None
    disk_gb = free_disk / GB if free_disk is not None else None
    checks = {
        "ram": _status(ram_gb, RAM_FAIL_GB, RAM_WARN_GB),
        "cores": "unknown" if cores is None else ("warn" if cores < CORES_WARN else "pass"),
        "disk": _status(disk_gb, DISK_FAIL_GB, DISK_WARN_GB),
    }
    order = {"fail": 3, "warn": 2, "unknown": 1, "pass": 0}
    overall = max(checks.values(), key=lambda s: order[s])
    if overall == "unknown":
        overall = "pass"

    parts = []
    if ram_gb is not None:
        parts.append(f"{ram_gb:.0f} GB RAM")
    if cores is not None:
        parts.append(f"{cores} CPU cores")
    if disk_gb is not None:
        parts.append(f"{disk_gb:.0f} GB free disk")
    system = _system_name()
    facts = ", ".join(parts)

    if overall == "fail":
        if checks["ram"] == "fail":
            advice = f"Less than {RAM_FAIL_GB} GB of RAM is too little for most model runs."
        else:
            advice = f"Less than {DISK_FAIL_GB} GB of free disk is too little for the run outputs."
    elif overall == "warn":
        notes = []
        if checks["ram"] == "warn":
            notes.append("large tables and searches can run out of memory")
        if checks["cores"] == "warn":
            notes.append("searches and AutoML run slowly")
        if checks["disk"] == "warn":
            notes.append("free disk is low for many runs")
        advice = "On this computer, " + " and ".join(notes) + "."
        advice = advice[0].upper() + advice[1:]
    else:
        advice = "This computer meets the recommended resources."

    return {
        "status": overall,
        "checks": checks,
        "ram_gb": round(ram_gb, 1) if ram_gb is not None else None,
        "available_ram_gb": round(available / GB, 1) if available else None,
        "cores": cores,
        "free_disk_gb": round(disk_gb, 1) if disk_gb is not None else None,
        "system": system,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "line": f"Computer check: {facts}, {system}. {advice}",
    }


def _fit_count(
    mode: str,
    search: str | None,
    iterations: int | None,
    search_folds: int | None,
    cv_folds: int | None,
    intensity: str | None,
) -> int:
    if mode == "automl":
        return AUTOML_FITS.get((intensity or "medium").lower(), AUTOML_FITS["medium"])
    fits = 1
    folds = max(2, int(search_folds or 5))
    if search in ("randomized", "bayesian"):
        fits += max(1, int(iterations or 50)) * folds
    elif search == "grid":
        fits += 100 * folds  # a grid is usually larger than a randomized search
    if cv_folds and int(cv_folds) > 1:
        fits += int(cv_folds)
    return fits


def _model_bytes(model: str | None, rows: int, features: int, trees: int | None) -> int:
    data = rows * max(1, features) * 8
    if model in QUADRATIC_MODELS:
        return QUADRATIC_MODELS[model] * rows * rows * 8 + 4 * data
    if model in ENSEMBLE_MODELS:
        return (trees or DEFAULT_TREES) * rows * ENSEMBLE_BYTES_PER_ROW_TREE + 4 * data
    return 10 * data


BOOSTING_MODELS = {
    "gradient_boosting",
    "GradientBoosting_classifier",
    "AdaBoost",
    "AdaBoost_classifier",
    "HistGradientBoosting",
    "HistGradientBoosting_classifier",
    "LightGBM",
    "LightGBM_classifier",
    "CatBoost",
    "CatBoost_classifier",
}
SLOW_RUN_SECONDS = 30 * 60


def _fit_seconds(model: str | None, rows: int, features: int, trees: int | None) -> float:
    """Rough single-core seconds for one fit. The rates come from scikit-learn
    timings on 48,000 rows x 10 features (Random Forest of 100 trees 26 s,
    gradient boosting 12 s, SVR on 12,000 rows 3.5 s). The value only
    separates minutes from hours."""
    cells = rows * max(1, features)
    if model in ENSEMBLE_MODELS:
        return (trees or DEFAULT_TREES) / 100 * cells / 2e4
    if model in BOOSTING_MODELS:
        return cells / 4e4
    if model in SLOW_MODELS or model in QUADRATIC_MODELS:
        return rows * rows * max(1, features) / 2e8
    return cells / 1e6


def _fmt_time(seconds: float) -> str:
    if seconds < 90:
        return "under 2 minutes"
    if seconds < 90 * 60:
        minutes = seconds / 60
        return f"about {minutes:.0f} minutes" if minutes < 20 else f"about {5 * round(minutes / 5)} minutes"
    return f"about {seconds / 3600:.0f} hours" if seconds >= 2 * 3600 else "about 1 to 2 hours"


def _fmt_gb(value: float) -> str:
    gb = value / GB
    if gb < 0.1:
        return "under 0.1 GB"
    return f"about {gb:.1f} GB" if gb < 10 else f"about {gb:.0f} GB"


def run_estimate(
    rows: int,
    features: int,
    model: str | None = None,
    mode: str = "simple",
    search: str | None = None,
    iterations: int | None = None,
    search_folds: int | None = None,
    cv_folds: int | None = None,
    intensity: str | None = None,
    trees: int | None = None,
    workers: int | None = None,
    computer: dict | None = None,
) -> dict:
    """Estimate the peak memory and the number of fits for one run, and name a
    lighter setting when the run looks too heavy for this computer."""
    computer = computer or computer_summary()
    workers = max(1, int(workers or 1))
    fits = _fit_count(mode, search, iterations, search_folds, cv_folds, intensity)
    if mode == "automl" and model in (None, "", "auto"):
        per_fit = max(_model_bytes("RF", rows, features, trees), _model_bytes("SVM", min(rows, 20000), features, None))
    else:
        per_fit = _model_bytes(model, rows, features, trees)
    parallel = min(workers, fits)
    if mode == "automl" and model in (None, "", "auto"):
        one_fit = _fit_seconds("RF", rows, features, trees)
    else:
        one_fit = _fit_seconds(model, rows, features, trees)
    seconds = one_fit * fits / parallel
    peak = per_fit * parallel + rows * max(1, features) * 8 * 4

    available_gb = computer.get("available_ram_gb") or computer.get("ram_gb")
    available = available_gb * GB if available_gb else None
    cores = computer.get("cores") or 1

    status = "pass"
    lighter = ""
    if available:
        if peak > 0.8 * available:
            status = "fail"
        elif peak > 0.5 * available:
            status = "warn"
    heavy_fits = seconds > SLOW_RUN_SECONDS or (fits > 300 and cores < CORES_WARN)
    slow_model = model in SLOW_MODELS and rows > SLOW_ROWS
    if status == "pass" and (heavy_fits or slow_model):
        status = "warn"

    if status != "pass":
        mem_problem = bool(available) and peak > 0.5 * available
        if mem_problem and model in QUADRATIC_MODELS and rows > SAMPLE_ROWS:
            sampled = _model_bytes(model, SAMPLE_ROWS, features, trees) * parallel
            lighter = (
                f"A random sample of {SAMPLE_ROWS:,} rows needs {_fmt_gb(sampled)}. "
                "A tree model such as Random Forest needs much less memory than this model."
            )
        elif mem_problem and parallel > 1 and per_fit * 2 < 0.5 * available:
            fewer = max(1, int((0.5 * available) // max(per_fit, 1)))
            lighter = (
                f"Running {fewer} fits at a time in place of {parallel} lowers the memory to "
                f"{_fmt_gb(per_fit * fewer)}. The DIGITERRA_JOB_CORES setting selects that number."
            )
        elif mem_problem and rows > SAMPLE_ROWS:
            lighter = f"A random sample of {SAMPLE_ROWS:,} rows uses much less memory."
        elif slow_model:
            alt = LINEAR_ALTERNATIVE.get(model)
            lighter = f"A random sample of {SAMPLE_ROWS:,} rows" + (
                f", or {alt}, fits much faster." if alt else " fits much faster."
            )
        elif mode == "automl" and (intensity or "medium") != "quick":
            quick = AUTOML_FITS["quick"]
            lighter = f"The Quick intensity runs {quick} fits, {_fmt_time(one_fit * quick / parallel)}."
        elif search in ("randomized", "bayesian", "grid"):
            lighter = (
                "A randomized search with 20 iterations and 3 folds runs 61 fits, "
                f"{_fmt_time(one_fit * 61 / parallel)}."
            )
        elif rows > SAMPLE_ROWS:
            lighter = f"A random sample of {SAMPLE_ROWS:,} rows runs faster and uses less memory."

    size = f"{rows:,} rows × {features:,} features"
    fit_word = "model fit" if fits == 1 else "model fits"
    if status == "fail":
        have = f"{available_gb:.0f} GB" if available_gb else "the free memory"
        line = f"Estimate for {size}: {_fmt_gb(peak)} of memory, more than the {have} free on this computer."
    else:
        line = f"Estimate for {size}: {_fmt_gb(peak)} of memory and {_fmt_time(seconds)} for {fits:,} {fit_word}."
    if lighter:
        line = f"{line} {lighter}"
    return {
        "status": status,
        "peak_gb": round(peak / GB, 2),
        "fits": fits,
        "workers": parallel,
        "minutes": round(seconds / 60, 1),
        "line": line,
    }
