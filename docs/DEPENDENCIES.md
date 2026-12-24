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
pip install -r requirements.txt -r requirements-dev.txt
```

## Pins

`requirements.txt` pins every package with `==` to the versions recorded by `pip freeze` on 2026-09-03 under Python 3.11: Flask 3.1.3, matplotlib 3.11.1, NumPy 2.4.6 (raised from 1.26.4 on 2026-12-23), openpyxl 3.1.5, pandas 2.3.3, scikit-learn 1.9.0, SciPy 1.17.1, scikit-optimize 0.10.2, seaborn 0.13.2, SHAP 0.49.1, Werkzeug 3.1.9 (raised from 3.1.8 on 2026-12-18 for advisory PYSEC-2026-4312), XlsxWriter 3.2.9, and waitress 3.0.2 (replaced gunicorn 23.0.0 on 2026-12-21), pywebview 5.4, and pyarrow 25.0.1 (added 2026-09-04 for Parquet). `requirements-dev.txt` adds pytest 8.4.2, ruff 0.16.6, and Playwright 1.66.0.

The tests have been run only with the pinned versions. NumPy 2.4.6 is the newest NumPy that installs on Python 3.11. With NumPy 2.4.6 on Python 3.11 and 3.13 under Linux, the test suite passed, 69 of 69 models trained and reloaded, and the first eight predictions of each model agreed with the NumPy 1.26.4 values within a relative difference of 1.4e-13. A model file saved under NumPy 1.26.4 loaded under NumPy 2.4.6 for the twelve models tried. scikit-learn 1.10.0 removed the two Passive Aggressive estimators, so the scikit-learn pin stays at 1.9.0. Before a pin is raised, `pytest tests/` and one training run per problem type are run with the new version.

## Install check

```bash
python scripts/check_requirements.py
```

The script imports the packages in `requirements.txt` and lists those that fail to import. The script does not search the source code for other imports.

## Builds

The desktop build (PyInstaller) uses the environment where `pip install -r requirements.txt` ran. `docs/BUILD_INSTRUCTIONS.md` has the platform steps.
