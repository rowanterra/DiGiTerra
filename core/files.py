"""One way to put a finished file in its place, for every writer of a run's files."""

import errno
import os
import shutil
import uuid
from pathlib import Path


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
    the copy before the earlier file is touched.
    """
    target = Path(os.path.realpath(target))
    partial = target.with_name(f".digiterra-{uuid.uuid4().hex[:8]}.part")
    try:
        shutil.copyfile(source, partial)
        try:
            os.replace(partial, target)
        except PermissionError:
            raise
        except OSError:
            # Windows refuses a rename in some redirected folders (see move_file_over).
            shutil.copyfile(partial, target)
    finally:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass


def error_text(error: BaseException) -> str:
    """The text of an error for the page. The path of an operating system error stays in the log."""
    if not isinstance(error, OSError) or error.filename is None:
        return str(error) or type(error).__name__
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
