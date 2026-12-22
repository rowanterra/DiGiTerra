"""One way to put a finished file in its place, for every writer of a run's files."""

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
