# Dependencies and installs

## Python

Python 3.11, 3.12, or 3.13. CI runs the tests with the three versions.

## Install

From the project root:

```bash
pip install -r requirements.txt
```

For development and tests:

```bash
pip install -r requirements.txt -r requirements/dev.txt
```

## Pins

`requirements.txt` pins every package with `==` to the versions recorded by `pip freeze` on 2026-09-03 under Python 3.11: Flask 3.1.3, matplotlib 3.11.1, NumPy 2.4.6 (raised from 1.26.4 on 2026-12-23), openpyxl 3.1.5, pandas 3.1.2 (raised from 2.3.3 on 2026-12-31), scikit-learn 1.9.1 (raised from 1.9.0 on 2026-12-31), SciPy 1.17.1, scikit-optimize 0.10.2, seaborn 0.13.2, SHAP 0.49.1, Werkzeug 3.1.9 (raised from 3.1.8 on 2026-12-18 for advisory PYSEC-2026-4312), XlsxWriter 3.3.7 (raised from 3.2.9 on 2026-12-31), and waitress 3.0.2 (replaced gunicorn 23.0.0 on 2026-12-21), pywebview 5.4, and pyarrow 25.0.1 (added 2026-09-04 for Parquet). `requirements/dev.txt` adds pytest 9.2.0, ruff 0.16.6, and Playwright 1.66.0.

The tests have been run only with the pinned versions. NumPy 2.4.6 is the newest NumPy that installs on Python 3.11. With NumPy 2.4.6 on Python 3.11 and 3.13 under Linux, the test suite passed, 69 of 69 models trained and reloaded, and the first eight predictions of each model agreed with the NumPy 1.26.4 values within a relative difference of 1.4e-13. A model file saved under NumPy 1.26.4 loaded under NumPy 2.4.6 for the twelve models tried. scikit-learn 1.10.0 removed the two Passive Aggressive estimators, and the scikit-learn pin therefore stays below 1.10. With scikit-learn 1.9.1, XlsxWriter 3.3.7, and pytest 9.2.0, the test suite of version 0.4.1 passed on Windows and macOS. scikit-learn 1.9.1 divides the covariance of Linear and Quadratic Discriminant Analysis by the number of rows, so their class probabilities differ from 1.9.0 by up to about 0.01 on the example files; 66 other models gave the same predictions, and the model files of version 0.4.1 gave the same predictions in 1.9.1. The PyTorch and TabICL models were not part of this check. Before a pin is raised, `pytest tests/` and one training run per problem type are run with the new version.

## Optional boosting add-on

`requirements/boost.txt` pins lightgbm 4.7.0 and catboost 1.2.10. `pip install -r requirements/boost.txt` adds the packages to an environment that has `requirements.txt`. The base install does not import either package.

Install record of 2026-12-23 on Linux x86_64, where both packages were installed and each fitted a model: Python 3.11 with NumPy 1.26.4 and with NumPy 2.4.6, Python 3.12 with NumPy 1.26.4 and with NumPy 2.4.6, and Python 3.13 with NumPy 2.4.6. NumPy 1.26.4 has no package for Python 3.13. For Windows x64, macOS arm64, macOS Intel, and Linux arm64, `uv pip compile` found a binary package of both libraries for the same five pairs. No install or fit was run on Windows or macOS for this record.

LightGBM on macOS loads `libomp.dylib` from Homebrew (`brew install libomp`). LightGBM on Windows loads `VCOMP140.DLL` from the Microsoft Visual C++ Redistributable. The catboost package is about 100 MB on Linux and Windows and installs plotly, graphviz, matplotlib, pandas, and six. LightGBM 4.7.0 has the open advisory GHSA-fhjh-xqqj-cjf5, which concerns a model file read by LightGBM. DiGiTerra does not read a model file with LightGBM (`docs/SECURITY_REVIEW.md`).

`pip-audit` in CI and `scripts/check_requirements.py` read `requirements.txt` only. The CI job `boosting-addon` installs the add-on on Ubuntu, macOS, and Windows with Python 3.11, 3.12, and 3.13 and runs `tests/unit/test_addon_boosting.py`.

## Install check

```bash
python scripts/check_requirements.py
```

The script imports the packages in `requirements.txt` and lists those that fail to import. The script does not search the source code for other imports.

## Builds

The desktop build (PyInstaller) uses the environment where `pip install -r requirements.txt` ran. The build files exclude PyTorch, LightGBM, and CatBoost, and the optional installs are not part of a desktop application. `docs/BUILD_INSTRUCTIONS.md` has the platform steps.
