# DiGiTerra 0.3.0

[![tests](https://github.com/rowanterra/DiGiTerra/actions/workflows/tests.yml/badge.svg)](https://github.com/rowanterra/DiGiTerra/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-forestgreen.svg)](https://github.com/rowanterra/DiGiTerra/blob/main/LICENSE)
[![DOI: 10.5281/zenodo.25490756](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25490756-forestgreen.svg)](https://doi.org/10.5281/zenodo.25490756)
![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-forestgreen.svg)

DiGiTerra is a graphical interface for data exploration and machine learning on tabular data (CSV, delimited text, Excel, and Parquet files). It runs in a browser or as a desktop application on macOS, Windows, and Linux.

DiGiTerra is written for researchers who would like to produce predictive models but do not have coding experience. It was originally written for biogeochemical researchers at the U.S. Department of Energy National Energy Technology Laboratory. A run is saved with a record of the input file, settings, data checks, and package versions, so that the run can be repeated. `paper/paper.md` compares DiGiTerra with other interfaces.

## Install and run

DiGiTerra runs on Python 3.11, 3.12, and 3.13. Python 3.14 is not supported yet.

From the project root (the directory with `app.py` and `requirements.txt`), on macOS or a Linux system that has Python 3.11, 3.12, or 3.13 with pip:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Ubuntu 24.04 the `venv` module is a separate package. `sudo apt install python3.12-venv` installs the package before the first command.

On Windows, where a newer Python can be the default, the `py` launcher selects the version. With Python 3.14 as the default, `pip install` fails while it builds NumPy.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

These commands call the Python of the environment by path, because a default PowerShell does not run the activation script. On Windows the commands in the table below start the same way, for example `.venv\Scripts\python app.py`.

Ubuntu 26.04 includes Python 3.14 and no pip, so the commands above fail there. [uv](https://docs.astral.sh/uv/) installs Python 3.12 and the packages beside the system Python:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

| Goal | Command |
|------|---------|
| Web app in the browser | `python app.py`, then open http://127.0.0.1:5000 |
| Guided page | `python app.py`, then open http://127.0.0.1:5000/guided |
| Desktop window | `python desktop_app.py` |

The commands in the table run inside the environment made above, where `python` is the Python of that environment. Outside an environment, macOS has `python3` and no `python`.

On macOS, AirPlay Receiver uses port 5000, and `python app.py` then stops with "Port 5000 is in use by another program". `DIGITERRA_PORT` selects another port: `DIGITERRA_PORT=5050 python app.py`, then open http://127.0.0.1:5050.

The desktop window uses the web view of the operating system (pywebview). Windows needs the Microsoft Edge WebView2 Runtime, which Windows 11 includes. Linux needs GTK 3, WebKit2GTK, and PyGObject (`docs/BUILD_INSTRUCTIONS.md` lists the packages). macOS and the browser commands need no extra package.

The guided page has four steps: upload a table, choose the target, train a model, and read the result. Full mode shows additional model and preprocessing options.

### Optional boosting add-on (LightGBM and CatBoost)

The base install has 69 models and does not include LightGBM or CatBoost. A second requirements file adds both libraries to the same environment:

```bash
pip install -r requirements-boost.txt
```

After a restart of the application, the model lists of Advanced mode have a group "Boosting Add-on" with LightGBM and CatBoost for regression and for classification. Without the add-on the group is absent and every other part of the application is unchanged. The add-on models are not on the Simple page, on the guided page, or in the AutoML comparison, and the "Code for this run" region has no code for the add-on models.

- macOS: LightGBM needs the OpenMP library, which the LightGBM package does not contain. `brew install libomp` installs the library. Without the library, a LightGBM run stops with a message that states this command.
- Windows: LightGBM needs the Microsoft Visual C++ Redistributable (2015 or later), which most Windows computers have.
- Size: the CatBoost package is about 100 MB on Windows and Linux and about 30 MB on macOS, and installs plotly and graphviz with it. The LightGBM package is 1.5 to 3.5 MB.
- The desktop applications that the build scripts write do not contain the add-on, also when the build environment has LightGBM and CatBoost. The build files exclude both libraries.

LightGBM and CatBoost fit the model. DiGiTerra then copies the fitted trees into number arrays, computes every prediction from the arrays with NumPy, and stops the run if the predictions from the arrays differ from the predictions of the library on the training rows. A model file of an add-on model therefore opens on a copy of DiGiTerra without the add-on, and no file from another person is read by LightGBM or CatBoost. `docs/SECURITY_REVIEW.md` has the reason, and `docs/boosting_addon_comparison_2026-12-24/REPORT.txt` compares the add-on models with Gradient Boosting, Histogram Gradient Boosting, AdaBoost, and Random Forest on 14 tables with empty-form settings. Compared with the best of the four base models on each table, CatBoost scored higher on 4 tables (by 0.005 to 0.018 in R² or accuracy), lower on 1, and within the spread of the folds on 9. LightGBM scored higher on 1 table (by 0.001) and within the spread of the folds on 13. With folds by study on the AMD REE tables, Random Forest had the highest score. The record was written on Linux with Python 3.12.

Tests need the packages in `requirements-dev.txt`, which include pytest. On macOS and Linux, tests run with `pip install -r requirements-dev.txt` and then `MPLBACKEND=Agg pytest tests/ -q`, or with `make test`. `make check` runs lint, tests, bundle check, and requirements check.

In Windows PowerShell, which has no `make`:

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
$env:MPLBACKEND = "Agg"
.venv\Scripts\python -m pytest tests/ -q
```

## Optional neural network models

Two neural network models, a dense network and a residual network, are an optional install, because they need PyTorch. After the command below, Advanced mode lists the two models for regression and for classification under Neural Networks.

```bash
pip install -r requirements-nn.txt
```

Without this install DiGiTerra has its 69 scikit-learn models and does not use PyTorch. The desktop builds do not include the network models. `docs/NEURAL_NETWORKS.md` has a smaller CPU-only install for Linux, the settings, and a comparison of the networks with the other models.

## First run

1. Start the application with `python app.py` and open http://127.0.0.1:5000.
2. Select Try an Example on the welcome screen and choose Penguins, which is a classification example.
3. Open Data Exploration and select Evaluate to read the descriptive statistics and figures.
4. Open Model Preprocessing, keep the suggested settings, and continue to Modeling.
5. Select Run This Model in Simple mode. The results page shows the metrics, figures, and download buttons. The page also shows a data-check warning that the test accuracy is close to 1. The warning is expected for this example, because the three penguin species differ clearly in the measured features. The warning appears for every score that high and asks for a check of the features and the split.
6. Continue to Inference on New Data and select Use the Example Rows to predict new rows.

The Documentation tab in the application has a screen recording of these steps.

## Desktop application without a terminal

A built desktop application includes Python and the packages that DiGiTerra uses, so it opens without a terminal. The build scripts below make the application from this repository, and `docs/BUILD_INSTRUCTIONS.md` has the details. The web view requirements under Install and run still apply.

| Platform | Build command | Result |
|----------|---------------|--------|
| macOS | `./build/build_macos.sh` | `dist/DiGiTerra.app` |
| Windows | `build\build_windows.bat` | `dist\DiGiTerra\DiGiTerra.exe` |
| Linux | `./build/build_linux.sh` | `dist/DiGiTerra/DiGiTerra` |

## Example datasets

`examples/` contains 16 CSV files. Ten are datasets: 4 for classification (Iris, Penguins, Wine, Breast cancer), 3 for regression (Diabetes, Synthetic, Linnerud), and 3 feature-only copies for clustering. Six are the training and new-row files of the welcome screen examples. Penguins has categorical columns and missing values. `examples/README.md` lists the column setup of the files.

## Documentation

| Topic | File |
|-------|------|
| How to use the application | The Documentation tab in the application |
| Web server, environment variables, command-line scripts | `docs/CONFIGURATION.md` |
| Repository layout | `.github/CONTRIBUTING.md` |
| Verification records, run records, model bundles | `docs/VERIFICATION.md` |
| Desktop build | `docs/BUILD_INSTRUCTIONS.md` |
| Docker and Helm | `deploy/README.md` |
| Version pins and the install check | `docs/DEPENDENCIES.md` |
| Optional neural network models | `docs/NEURAL_NETWORKS.md` |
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
