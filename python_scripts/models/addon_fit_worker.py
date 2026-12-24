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

import json
import os
import shutil
import sys
import tempfile
import threading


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


def _end_with_the_parent(folder: str) -> None:
    """End this process and remove the job folder when the process that started it ends.

    DiGiTerra keeps the standard input of the worker open and writes nothing. The read
    below returns when DiGiTerra ends for any reason (closed, ended by a signal, ended by
    the task manager). Without this, the fit ran to its end and the folder, which contains
    the table of the run, stayed in the temporary folder of the computer.
    """

    def watch():
        try:
            sys.stdin.buffer.read()
        except (OSError, ValueError):
            pass
        shutil.rmtree(folder, ignore_errors=True)
        os._exit(3)

    threading.Thread(target=watch, daemon=True).start()


if __name__ == "__main__":
    if "--keep-running-without-parent" not in sys.argv[2:]:
        _end_with_the_parent(sys.argv[1])
    sys.exit(main(sys.argv[1]))
