# DiGiTerra 0.2.1

[![tests](https://github.com/rowanterra/DiGiTerra/actions/workflows/tests.yml/badge.svg)](https://github.com/rowanterra/DiGiTerra/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-forestgreen.svg)](https://github.com/rowanterra/DiGiTerra/blob/main/LICENSE)
[![DOI: 10.5281/zenodo.25490756](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25490756-forestgreen.svg)](https://doi.org/10.5281/zenodo.25490756)
![Python 3.11 and 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-forestgreen.svg)

DiGiTerra is a Flask application for data exploration, preprocessing, model training, and inference on tabular data (CSV, delimited text, Excel, and Parquet files). A desktop wrapper runs the same application on macOS, Windows, and Linux.

DiGiTerra is written for researchers who need predictive models of tabular data and have little or no coding experience. The application was first written for biogeochemical researchers at the U.S. Department of Energy National Energy Technology Laboratory. Each run writes a record of the input file, settings, data checks, and package versions, so that another person can repeat the run. `paper/paper.md` compares DiGiTerra with eleven other interfaces and states why a new application was written.

## Install and run

From the project root (the directory with `app.py` and `requirements.txt`):

```bash
pip install -r requirements.txt
```

| Goal | Command |
|------|---------|
| Web app in the browser | `python app.py`, then open http://127.0.0.1:5000 |
| Guided page | `python app.py`, then open http://127.0.0.1:5000/guided |
| Desktop window | `python desktop_app.py` |

The desktop window is drawn by the web view of the operating system (pywebview). Windows needs the Microsoft Edge WebView2 Runtime, which Windows 11 includes. Linux needs GTK 3, WebKit2GTK, and PyGObject, and `docs/BUILD_INSTRUCTIONS.md` lists the packages. macOS needs no extra package. The two browser commands need none of these.

The guided page has four steps: upload a table, choose the target, train a model, and read the result. Full mode shows additional model and preprocessing options.

Tests run with `pip install -r requirements-dev.txt` and then `MPLBACKEND=Agg pytest tests/ -q`, or with `make test`. `make check` runs lint, tests, bundle check, and requirements check.

## First run

1. Start the application with `python app.py` and open http://127.0.0.1:5000.
2. Select Try an Example on the welcome screen and choose Penguins, which is a classification example.
3. Open Data Exploration and select Evaluate to read the descriptive statistics and figures.
4. Open Model Preprocessing, keep the suggested settings, and continue to Modeling.
5. Select Run This Model in Simple mode. The results page shows the metrics, figures, and download buttons.
6. Continue to Inference on New Data and select Use the Example Rows to predict new rows.

The Documentation tab in the application has a screen recording of these steps.

## Desktop application without a terminal

A built desktop application includes Python and the Python packages that DiGiTerra uses, so the application opens without a terminal. One script for each platform builds the application from this repository, and `docs/BUILD_INSTRUCTIONS.md` has the details. The web view requirements of the operating system, listed under Install and run, still apply.

| Platform | Build command | Result |
|----------|---------------|--------|
| macOS | `./build/build_macos.sh` | `dist/DiGiTerra.app` |
| Windows | `build\build_windows.bat` | `dist\DiGiTerra\DiGiTerra.exe` |
| Linux | `./build/build_linux.sh` | `dist/DiGiTerra/DiGiTerra` |

## Example datasets

`examples/` contains 16 CSV files. Ten are datasets: 4 for classification (Iris, Penguins, Wine, Breast cancer), 3 for regression (Diabetes, Synthetic, Linnerud), and 3 feature-only copies for clustering. Six are the training and new-row files of the welcome screen examples. Penguins has categorical columns and missing values. `examples/README.md` lists the column setup for each file.

## Documentation

| Topic | File |
|-------|------|
| How to use the application | The Documentation tab in the application |
| Web server, environment variables, command-line scripts | `docs/CONFIGURATION.md` |
| Repository layout | `.github/CONTRIBUTING.md` |
| Verification records, run records, model bundles | `docs/VERIFICATION.md` |
| Desktop build for each platform | `docs/BUILD_INSTRUCTIONS.md` |
| Docker and Helm | `deploy/README.md` |
| Version pins and the install check | `docs/DEPENDENCIES.md` |
| Accessibility | `docs/ACCESSIBILITY.md` |
| Software and datasets that DiGiTerra uses, with references | `docs/ACKNOWLEDGEMENTS.md` and `docs/THIRD_PARTY_NOTICES.md` |
| Contributions, conduct, and security reports | `.github/CONTRIBUTING.md`, `.github/CODE_OF_CONDUCT.md`, and `.github/SECURITY.md` |

## Configuration

The desktop launcher selects a random open port. `DIGITERRA_PORT` sets a fixed port, for example `export DIGITERRA_PORT=5050` (`set DIGITERRA_PORT=5050` on Windows).

A desktop app that closes at once writes the cause to the log file when `DIGITERRA_DEBUG=1` is set.

| Platform | Log file | Generated files |
|----------|----------|-----------------|
| macOS | `~/Library/Logs/DiGiTerra/digiterra.log` | `~/Library/Application Support/DiGiTerra/user_visualizations/` |
| Windows | `%APPDATA%\DiGiTerra\Logs\digiterra.log` | `%APPDATA%\DiGiTerra\user_visualizations\` |
| Linux | `~/.cache/DiGiTerra/logs/digiterra.log` (under `XDG_CACHE_HOME` when set) | `~/.local/share/DiGiTerra/user_visualizations/` (under `XDG_DATA_HOME` when set) |

## Help, contributions, and citation

Problems, questions, and feature requests go to the issue tracker at https://github.com/rowanterra/DiGiTerra/issues. `.github/CONTRIBUTING.md` describes the branch and pull request steps and the tests to run. `.github/SECURITY.md` describes how to report a suspected vulnerability.

A publication that uses DiGiTerra can cite the archived release, https://doi.org/10.5281/zenodo.25490756. `CITATION.cff` has the authors and title.

## Acknowledgements

DiGiTerra is built on scikit-learn, NumPy, pandas, SciPy, matplotlib, seaborn, SHAP, and Flask. `docs/ACKNOWLEDGEMENTS.md` has the references for these packages and for the example datasets.

## License

MIT. See `LICENSE`.
