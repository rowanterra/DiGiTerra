"""One way to put a finished file in its place, for every writer of a run's files."""

import errno
import logging
import os
import re
import shutil
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)


def move_file_over(source, target) -> None:
    """Move source over target, with a copy where the operating system refuses a rename.

    os.replace is tried first, and the target is then the earlier file or the complete
    new file. Windows refuses the rename with WinError 17 when the two paths are on
    different drives, and also for two names in one folder where the data folder is
    redirected. The file is then copied beside the target and renamed. If that rename
    is refused too, the file is copied over the target. The source is removed at the end.
    """
    source, target = Path(source), Path(target)
    try:
        os.replace(source, target)
        return
    except OSError:
        pass
    partial = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        shutil.copyfile(source, partial)
        try:
            os.replace(partial, target)
        except OSError:
            shutil.copyfile(partial, target)
    finally:
        try:
            if partial.exists():
                partial.unlink()
        except OSError:
            pass
    try:
        source.unlink()
    except OSError:
        pass


def copy_beside_then_replace(source, target) -> None:
    """Copy source to target. A copy that fails leaves an earlier file at target as it was.

    The copy goes to a new file in the folder of the target first, so a full disk ends
    the copy before the earlier file is touched. A target that is set to read-only, or
    that another program has open, raises PermissionError.
    """
    target = Path(os.path.realpath(target))
    token = uuid.uuid4().hex[:8]
    partial = target.with_name(f".digiterra-{token}.part")
    earlier = target.exists()
    if earlier:
        # A rename replaces a read-only file on Linux and macOS, so the file is asked here.
        if not target.stat().st_mode & 0o222:
            raise PermissionError(errno.EACCES, "The file is read-only", str(target))
        with open(target, "r+b"):
            pass
    record = _record_partial(partial, token)
    try:
        shutil.copyfile(source, partial)
        if earlier:
            try:
                shutil.copymode(target, partial)
            except OSError:
                pass
        try:
            os.replace(partial, target)
        except PermissionError:
            raise
        except OSError:
            # Windows refuses a rename in some redirected folders (see move_file_over).
            _copy_over(partial, target)
    finally:
        _remove(partial)
        if record is not None and not os.path.lexists(partial):
            _remove(record)


_PARTIAL_NAME = re.compile(r"\.digiterra-[0-9a-f]{8}\.part")
# A copy that another open window is writing has a recent change time.
_PARTIAL_IN_USE_SECONDS = 60
# A Save dialog can stay open for hours. The copy that it holds goes earlier only when the
# application that made the copy has ended. After this time the process id says nothing,
# because the system can have given the id to another program.
_PARTIAL_OF_A_RUNNING_COPY_SECONDS = 7 * 24 * 3600


def _unfinished_saves() -> Path:
    from python_scripts import config

    return config.APP_SUPPORT_DIR / "unfinished_saves"


def _record_partial(partial: Path, token: str) -> Path | None:
    """Write down where a partial copy is, so the next start can remove it.

    An application that is ended during a save, or a folder that does not allow a file
    to be deleted, leaves the partial copy beside the target.
    """
    record = _unfinished_saves() / f"{token}.txt"
    try:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(f"{partial}\n{os.getpid()}", encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    return record


class HeldCopyGone(OSError):
    """The copy that was made when the Save dialog opened is no longer there."""


def _of_another_open_window(owner: str) -> bool:
    """Whether another running copy of the application made the partial copy."""
    from python_scripts.config import _process_is_running

    if not owner.isdigit() or int(owner) == os.getpid():
        return False
    try:
        return _process_is_running(int(owner))
    except OverflowError:
        return False


@contextmanager
def as_it_is_now(source: Path):
    """A copy of source for the time that the Save dialog is open, or source itself when no copy can be made.

    A run or a prediction can write the file again while the dialog is open, and the new
    content was then saved under the name that the person chose for the earlier one. For
    the same reason, a copy that has gone is an error and source does not take its place.
    """
    token = uuid.uuid4().hex[:8]
    held = _unfinished_saves() / f".digiterra-{token}.part"
    record = _record_partial(held, token)
    try:
        shutil.copyfile(source, held)
    except OSError as error:
        logger.warning("No copy of %s for the Save dialog: %s", source.name, error)
        _remove(held)
        held = None

    def content() -> Path:
        if held is None:
            return source
        if not held.is_file():
            raise HeldCopyGone(errno.ENOENT, "The copy for the Save dialog has gone", str(held))
        return held

    try:
        yield content
    finally:
        if held is not None:
            _remove(held)
        if record is not None:
            _remove(record)


def remove_unfinished_saves(now: float | None = None) -> int:
    """Remove the partial copies that earlier saves left. Returns the number removed.

    Only a file with the name of a partial copy is removed, whatever a record states.
    """
    removed = 0
    try:
        records = sorted(_unfinished_saves().glob("*.txt"))
    except OSError:
        return 0
    for record in records:
        try:
            # The path of the copy, then the id of the process that made it. A folder name can
            # have a line break, so the id is what follows the last one.
            path, _, owner = record.read_text(encoding="utf-8").rpartition("\n")
            partial = Path(path or owner)
        except (OSError, UnicodeError):
            continue
        if not _PARTIAL_NAME.fullmatch(partial.name):
            _remove(record)
            continue
        try:
            age = (time.time() if now is None else now) - partial.stat().st_mtime
            if age < _PARTIAL_IN_USE_SECONDS:
                continue
            if age < _PARTIAL_OF_A_RUNNING_COPY_SECONDS and _of_another_open_window(owner):
                continue
            partial.unlink()
            removed += 1
        except FileNotFoundError:
            # The folder can be on a drive that is not connected, so the record stays then.
            if not partial.parent.is_dir():
                continue
        except OSError:
            continue
        _remove(record)
    return removed


def _copy_over(source: Path, target: Path) -> None:
    """Copy source over target, and put the earlier file back when the copy fails."""
    kept = None
    if target.exists():
        kept = target.with_name(f"{target.stem} (earlier file {uuid.uuid4().hex[:4]}){target.suffix}")
        try:
            shutil.copyfile(target, kept)
        except OSError:
            _remove(kept)
            raise
    try:
        shutil.copyfile(source, target)
    except OSError:
        # When the earlier file cannot be put back, its copy stays in the folder.
        if kept is None:
            _remove(target)
        else:
            shutil.copyfile(kept, target)
            _remove(kept)
        raise
    if kept is not None:
        _remove(kept)


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


_WINDOWS_DEVICES = re.compile(r"(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(COM|LPT)[1-9\u00b9\u00b2\u00b3])", re.IGNORECASE)


def windows_name_problem(name: str) -> str | None:
    """Why Windows does not save a file under this name, or None.

    Windows gives names such as CON and AUX to devices, with any extension. Text after a
    colon names a hidden stream of another file.
    """
    if ":" in name:
        return "A file name on Windows cannot contain a colon."
    device = re.split(r"[.]", name, maxsplit=1)[0].rstrip(" ")
    if _WINDOWS_DEVICES.fullmatch(device):
        return f"Windows reserves the name {device} for a device."
    return None


# The messages of a library that name no setting of the page, with the sentence that the page shows.
_LIBRARY_MESSAGES = (
    (
        "HuberRegressor convergence failed",
        "The Huber model found no stable result. The usual cause is a feature with a few values very far from the "
        "others, such as -9999 for a missing value. Correct the values, set Codes for missing values to Read as "
        "blanks, or select another scaler or model, then train again.",
    ),
    (
        "Negative values in data passed to MultinomialNB",
        "Multinomial Naive Bayes takes feature values of 0 or more, and a selected feature has negative values. "
        "Select a scaler, or select Gaussian Naive Bayes, then train again.",
    ),
    (
        "Negative values in data passed to ComplementNB",
        "Complement Naive Bayes takes feature values of 0 or more, and a selected feature has negative values. "
        "Select a scaler, or select Gaussian Naive Bayes, then train again.",
    ),
    (
        "is not full rank",
        "Quadratic Discriminant Analysis found features that repeat each other, such as a copied or constant column, "
        "or too few rows in a class. Remove such a feature, or enter a Reg Param above 0, such as 0.1, then train "
        "again.",
    ),
    (
        "value too large for dtype('float32')",
        "A feature has a value that is too large for this model, which reads numbers up to about 3.4e38. Correct the "
        "value, or select the standard scaler, then train again.",
    ),
    (
        "array must not contain infs or NaNs",
        "The model gave a value without a limit, so the fit has no result. Features or a target in large units are "
        "the usual cause, for example in Stochastic Gradient Descent. Select a scaler or a smaller learning rate, "
        "then train again.",
    ),
    (
        "specified nu is infeasible",
        "The value of Nu is too large for the smallest class. Enter a smaller Nu, then train again.",
    ),
    (
        "dual coefficients or intercepts are not finite",
        "The support vector machine found no boundary with these settings. In NuSVC, the usual cause is a Nu that is "
        "too large for classes that overlap, so enter a smaller Nu or select other features. In the other models, the "
        "usual cause is values in large units, so select a scaler or enter a smaller C.",
    ),
    (
        "covariance is ill defined",
        "Quadratic Discriminant Analysis needs two or more training rows of each class, and a class of the "
        "target has only one. Leave that class out of the file, or select another model.",
    ),
    (
        "loss='poisson' requires non-negative y",
        "The Poisson loss takes a target of 0 or more, and the scaled target has negative values. Select None"
        " or Quantile as the scaler, or select another loss.",
    ),
    (
        "not allowed for Poisson regression",
        "The Poisson criterion takes a target of 0 or more, and the scaled target has negative values. Select"
        " None or Quantile as the scaler, or select another criterion.",
    ),
    (
        "solver can be used only when positive=True",
        "The solver lbfgs of a ridge model works only with Positive set to True. Set Positive to True, or "
        "select another solver.",
    ),
    (
        "solver does not support multiclass classification",
        "The solver liblinear works with two classes, and the target has more. Select another solver.",
    ),
    (
        "supports only 'l2' or None penalties",
        "The selected solver works only with the penalty l2 or none. Select the solver saga for the penalty "
        "l1 or elasticnet, or liblinear for l1 with two classes.",
    ),
    (
        "supports only dual=False",
        "The selected solver works only with Dual set to False. Set Dual to False, or select the solver "
        "liblinear with the penalty l2.",
    ),
    (
        "l1_ratio must be specified when penalty is elasticnet",
        "The penalty elasticnet needs a value of L1 Ratio from 0 to 1. Enter a value, then train again.",
    ),
    (
        "Unsupported set of arguments",
        "The selected Penalty, Loss and Dual do not work together. Set Dual to Auto or True, or select the "
        "penalty l2, then train again.",
    ),
    (
        "Out of bag estimation only available if bootstrap=True",
        "The out-of-bag score needs resampled rows. Set Bootstrap to True, or set the out-of-bag score to False.",
    ),
    (
        "is only suitable for a binary classification problem",
        "The exponential loss works with two classes, and the target has more. Select Log Loss.",
    ),
    (
        "the resulting train set will be empty",
        "The split leaves no row for training. Enter a smaller test size, or use a file with more rows.",
    ),
    (
        "Ward can only work with euclidean distances",
        "The linkage ward works only with the metric euclidean. Select another linkage, or the metric euclidean.",
    ),
)


# scikit-learn has several texts for one class in the training rows.
_ONE_CLASS = re.compile(
    r"number of classes has to be greater than one|needs samples of at least 2 classes|y contains 1 class\b"
)


_QUANTILE_WITHOUT_RESULT = (
    "The solver of Quantile Regressor found no result. The usual cause is a feature with a few values very far from "
    "the others. Correct the values, or select the standard scaler, then train again."
)


def _quantile_without_result(error: BaseException) -> bool:
    """scikit-learn reads the result of the solver also when there is none, so its error names no reason."""
    text = str(error)
    if "'NoneType' object is not subscriptable" not in text:
        return False
    trace, last = error.__traceback__, ""
    while trace is not None:
        last, trace = str(trace.tb_frame.f_globals.get("__name__", "")), trace.tb_next
    return last == "sklearn.linear_model._quantile" or "_quantile.py" in text  # every fold failed


def plain_library_message(text: str) -> str:
    """The sentence of the page for a known message of a library, or the text as it is.

    When every fold fails, scikit-learn gives a page of text with the trace of each fit.
    The last error line of that text is the reason.
    """
    for known, sentence in _LIBRARY_MESSAGES:
        if known in text:
            return sentence
    too_few = re.search(r"n_samples=(\d+) should be >= n_clusters=(\d+)", text)
    if too_few:
        rows, clusters = too_few.groups()
        return (
            f"The model makes {clusters} clusters, and only {rows} training rows are left after the split and the "
            "preprocessing. Enter fewer clusters, or keep more rows for training."
        )
    too_many_drawn = re.search(r"`min_samples` may not be larger than number of samples: n_samples = (\d+)", text)
    if too_many_drawn:
        return (
            f"RANSAC draws more rows for each of its trials than the {too_many_drawn.group(1)} training rows that are "
            "left. Without a number in Min Samples, it draws one row more than there are features. Select fewer "
            "features, encode fewer category columns, or enter a smaller Min Samples in Advanced."
        )
    if _ONE_CLASS.search(text):
        return (
            "Only one class of the target is left in the training rows, and a classifier needs two or more. "
            "Select another split, or change the preprocessing settings that remove rows."
        )
    if "fits failed" in text:
        reasons = re.findall(r"^[\w.]+(?:Error|Exception): (.+)$", text, flags=re.MULTILINE)
        if reasons:
            return f"The model could not be fitted in any fold. The reason given is: {reasons[-1].strip()}"
    return text


def error_text(error: BaseException) -> str:
    """The text of an error for the page. The path of an operating system error stays in the log."""
    if _quantile_without_result(error):
        return _QUANTILE_WITHOUT_RESULT
    if not isinstance(error, OSError) or error.filename is None:
        return plain_library_message(str(error)) or type(error).__name__
    from python_scripts import config

    path = Path(os.path.abspath(os.fsdecode(error.filename)))
    base = Path(os.path.abspath(config.VIS_DIR.base))
    in_output = path == base or base in path.parents or path in base.parents
    what = "a file in its output folder" if in_output else f"the file {path.name}"
    if error.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
        reason = "The system denies access to the folder, or the file is open in another program."
    elif error.errno == errno.ENOSPC:
        reason = "The disk is full."
    else:
        reason = f"{error.strerror or 'The system gave no reason'}."
    return f"DiGiTerra could not use {what}. {reason} The log has the full path."
