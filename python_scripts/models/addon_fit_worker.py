"""Fit one LightGBM or CatBoost model in a process of its own.

Purpose: keep the compiled code of LightGBM and CatBoost out of the DiGiTerra process.
On macOS, LightGBM loads the OpenMP library of Homebrew, and scikit-learn and PyTorch
each load a copy of their own. With the three copies in one process, a LightGBM fit
after a network fit ended the server, and a network fit after a LightGBM fit did not
return (Mac record of 2026-12-24). A worker that loads one library and exits does not
share a process with the others.

Input: a folder with job.json (kind, classifier, settings, objective or loss) and
data.npz (X, y, and optional weight and check rows).
Output in the same folder: out.json (the model as the text or JSON export of the library,
its version, or an error) and out.npz (raw predictions of the library on the training
rows and on the check rows, and the feature importances).
Run: python addon_fit_worker.py FOLDER. DiGiTerra starts it (addon_boosting._fit_in_worker).

The file imports nothing of DiGiTerra, so the worker loads only NumPy and one library.
"""

import importlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time


def _lightgbm(job, X, y, weight, check):
    import lightgbm

    settings = dict(job["settings"], deterministic=True, force_row_wise=True, verbose=-1)
    if job["classifier"]:
        model = lightgbm.LGBMClassifier(**settings)
    else:
        model = lightgbm.LGBMRegressor(objective=job["objective"], **settings)
    model.fit(X, y, sample_weight=weight)
    booster = model.booster_
    out = {"model": booster.model_to_string(), "version": lightgbm.__version__}
    arrays = {
        "raw": booster.predict(X, raw_score=True),
        "importances": booster.feature_importance(importance_type="gain"),
    }
    if check is not None:
        arrays["check_raw"] = booster.predict(check, raw_score=True)
    return out, arrays


def _catboost(job, X, y, weight, check):
    import catboost

    settings = dict(job["settings"], allow_writing_files=False, verbose=0)
    if job["classifier"]:
        model = catboost.CatBoostClassifier(loss_function=job["loss"], **settings)
    else:
        model = catboost.CatBoostRegressor(loss_function=job["loss"], **settings)
    model.fit(X, y, sample_weight=weight)
    with tempfile.TemporaryDirectory(prefix="digiterra_catboost_") as folder:
        path = os.path.join(folder, "model.json")
        model.save_model(path, format="json")
        with open(path, encoding="utf-8") as f:
            exported = f.read()
    used = model.get_all_params().get("learning_rate")
    out = {
        "model": exported,
        "version": catboost.__version__,
        "learning_rate": float(used) if used is not None else None,
    }
    arrays = {
        "raw": model.predict(X, prediction_type="RawFormulaVal"),
        "importances": model.get_feature_importance(),
    }
    if check is not None:
        arrays["check_raw"] = model.predict(check, prediction_type="RawFormulaVal")
    return out, arrays


def main(folder: str) -> int:
    import numpy as np

    with open(os.path.join(folder, "job.json"), encoding="utf-8") as f:
        job = json.load(f)
    try:
        with np.load(os.path.join(folder, "data.npz"), allow_pickle=False) as data:
            X, y = data["X"], data["y"]
            weight = data["weight"] if "weight" in data.files else None
            check = data["check"] if "check" in data.files else None
        fit = {"lightgbm": _lightgbm, "catboost": _catboost}[job["kind"]]
        importlib.import_module(job["kind"])
        # DiGiTerra waits a limited time for this file, which states that NumPy and the
        # library are loaded and the fit begins.
        with open(os.path.join(folder, "started.txt"), "w", encoding="utf-8") as f:
            f.write(job["kind"])
        out, arrays = fit(job, X, y, weight, check)
        np.savez(os.path.join(folder, "out.npz"), **{k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()})
    except ImportError as e:
        out = {"error": str(e), "error_kind": "missing"}
    except OSError as e:
        out = {"error": str(e), "error_kind": "load"}
    except Exception as e:  # the message of the library goes back to the run
        out = {"error": str(e), "error_kind": "fit"}
    # The result appears under its name only when it is complete.
    part = os.path.join(folder, "out.json.part")
    with open(part, "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(part, os.path.join(folder, "out.json"))
    return 0


OWNER_FILE = "owner.txt"


def remove_fit_folder(folder: str, seconds: float = 2.0) -> bool:
    """Remove a job folder. Return False when a file in it is still open after this many seconds.

    Windows does not delete an open file, and a process that was ended closes its files a
    moment later. The file with the id of the owner goes last, so a folder that stays is
    known by its owner and the next start of DiGiTerra removes it.
    """
    end = time.monotonic() + seconds
    while True:
        try:
            names = os.listdir(folder)
        except FileNotFoundError:
            return True
        except OSError:
            names = None
        gone = names is not None
        for name in sorted(names or [], key=lambda n: n == OWNER_FILE):
            path = os.path.join(folder, name)
            if name == OWNER_FILE and not gone:
                break
            try:
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
            except OSError:
                gone = False
        if gone:
            try:
                os.rmdir(folder)
                return True
            except OSError:
                pass
        if time.monotonic() >= end:
            return False
        time.sleep(0.1)


def _wait_for_the_end_of(parent: int) -> bool:
    """Return True when the process with this id has ended, False when it cannot be watched."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        handle = kernel.OpenProcess(0x00100000, False, parent)  # SYNCHRONIZE
        if not handle:
            return False
        return kernel.WaitForSingleObject(handle, 0xFFFFFFFF) == 0  # INFINITE, WAIT_OBJECT_0
    # On POSIX the parent id of a process changes when its parent ends.
    while os.getppid() == parent:
        time.sleep(0.5)
    return True


def _end_with_the_parent(folder: str, parent: int) -> None:
    """End this process and remove the job folder when the DiGiTerra process ends.

    Without this, the fit ran to its end after DiGiTerra was closed or ended, and the
    folder, which contains the table of the run, stayed in the temporary folder of the
    computer. The watch uses the process id that DiGiTerra passes on the command line.
    An earlier version read the standard input until its end, and with that version the
    Windows jobs of the test workflow did not return (run 51545843212), so the worker
    does not read or inherit a pipe.
    """

    def watch():
        try:
            ended = _wait_for_the_end_of(parent)
        except Exception:
            ended = False
        if ended:
            if os.name == "nt":
                # The error text of this process goes to a file in the folder.
                try:
                    os.close(2)
                except OSError:
                    pass
            remove_fit_folder(folder)
            os._exit(3)

    threading.Thread(target=watch, daemon=True).start()


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[2] == "--parent":
        _end_with_the_parent(sys.argv[1], int(sys.argv[3]))
    code = main(sys.argv[1])
    sys.stderr.flush()
    # The interpreter is not finalized: a watch thread is still waiting, and the result is on disk.
    os._exit(code)
