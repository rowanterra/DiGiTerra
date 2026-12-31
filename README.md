# DiGiTerra

DiGiTerra is a graphical interface for data exploration and machine learning on tabular data (CSV, delimited text, Excel, and Parquet files). It is a desktop application for macOS, Windows, and Linux, and it also opens in a browser.

## Download DiGiTerra

Each link downloads the newest version. Python is included.

| System | Download | Install |
|--------|----------|------|
| Windows 10 and 11 | [**Download .exe**](https://github.com/rowanterra/DiGiTerra/releases/latest/download/DiGiTerra-Windows-Setup.exe) | Open the file and follow the steps. |
| Mac (M1 or later) | [**Download .dmg**](https://github.com/rowanterra/DiGiTerra/releases/latest/download/DiGiTerra-Mac-AppleSilicon.dmg) | Open the file and drag DiGiTerra to Applications. |
| Ubuntu 22.04, 24.04, 26.04 | [**Download .deb**](https://github.com/rowanterra/DiGiTerra/releases/latest/download/DiGiTerra-Ubuntu.amd64.deb) | `sudo apt install ./DiGiTerra-Ubuntu.amd64.deb` |
| Red Hat Enterprise Linux 9, 10 | [**Download .rpm**](https://github.com/rowanterra/DiGiTerra/releases/latest/download/DiGiTerra-RedHat.x86_64.rpm) | `sudo dnf install ./DiGiTerra-RedHat.x86_64.rpm` |

On Linux, run the command in the folder with the downloaded file.

Windows and macOS show a warning at the first start, because the files have no paid signature. On Windows, select More info, then Run anyway. On macOS, open System Settings, Privacy & Security, and select Open Anyway.

The green Code button on this page downloads the source code and not the application. Older versions are on the [release page](https://github.com/rowanterra/DiGiTerra/releases).

## About

[![tests](https://github.com/rowanterra/DiGiTerra/actions/workflows/tests.yml/badge.svg)](https://github.com/rowanterra/DiGiTerra/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-forestgreen.svg)](https://github.com/rowanterra/DiGiTerra/blob/main/LICENSE)
[![DOI: 10.5281/zenodo.25490756](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25490756-forestgreen.svg)](https://doi.org/10.5281/zenodo.25490756)
![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-forestgreen.svg)

DiGiTerra is written for researchers who would like to produce predictive models but do not have coding experience. It was originally written for biogeochemical researchers at the U.S. Department of Energy National Energy Technology Laboratory. A run is saved with a record of the input file, settings, data warnings, and package versions, so that the run can be repeated. `paper/paper.md` compares DiGiTerra with other interfaces.

## Install and run from the source code

DiGiTerra runs on Python 3.11, 3.12, and 3.13. Python 3.14 is not supported yet.

From the project root (the directory with `app.py` and `requirements.txt`), on macOS or a Linux system that has Python 3.11, 3.12, or 3.13 with pip:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Ubuntu 24.04 the `venv` module is a separate package. `sudo apt install python3.12-venv` installs the package before the first command.

On Red Hat Enterprise Linux and similar systems, such as AlmaLinux and Rocky Linux, the first command installs Python 3.12. The last one opens DiGiTerra in the browser:

```bash
sudo dnf install python3.12
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python desktop_app.py
```

On a Linux desktop, one more command puts DiGiTerra in the application menu of the user:

```bash
.venv/bin/python desktop_app.py --add-to-menu
```

On Windows, where a newer Python can be the default, the `py` launcher selects the version. With Python 3.14 as the default, `pip install` fails while it builds NumPy.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

These commands call the Python of the environment by path, because a default PowerShell does not run the activation script. On Windows, the commands in the table below also start with this path, for example `.venv\Scripts\python app.py`.

The commands above fail on Ubuntu 26.04, which includes Python 3.14 and no pip. [uv](https://docs.astral.sh/uv/) installs Python 3.12 and the packages beside the system Python:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

| Goal | Command |
|------|---------|
| Web app in the browser, with the limits of a server | `python app.py`, then open http://127.0.0.1:5000 |
| Guided page | `python app.py`, then open http://127.0.0.1:5000/guided |
| Desktop window | `python desktop_app.py` |
| Same as the desktop window, in the browser | `python desktop_app.py --browser` |

The commands in the table run inside the environment made above, where `python` is the Python of that environment. Outside an environment, macOS has `python3` and no `python`.

On macOS, AirPlay Receiver uses port 5000, and `python app.py` then stops with "Port 5000 is in use by another program". `DIGITERRA_PORT` selects another port: `DIGITERRA_PORT=5050 python app.py`, then open http://127.0.0.1:5050.

The desktop application has one window. A second start brings the open window to the front.

The desktop window uses the web view of the operating system (pywebview). Windows needs the Microsoft Edge WebView2 Runtime, which Windows 11 includes. Linux needs GTK 3, WebKit2GTK, and PyGObject (`docs/BUILD_INSTRUCTIONS.md` lists the packages). macOS and the browser commands need no extra package.

On a Linux computer without these packages, `python desktop_app.py` opens the default browser in place of the window. Everything that the window offers is there, such as Open a Shared Model and the larger file limits. The terminal shows the address, and Ctrl+C in the terminal closes DiGiTerra. Files go to the download folder of the browser. `python app.py` keeps the lower limits of a server and opens no model files.

The guided page has four steps: upload a table, choose the target, train a model, and read the result. Full mode shows additional model and preprocessing options.

### Optional boosting add-on (LightGBM and CatBoost)

The base install has 69 models and does not include LightGBM or CatBoost. A second requirements file adds both libraries to the same environment:

```bash
pip install -r requirements-boost.txt
```

After a restart of the application, the model lists of Advanced mode have a group "Boosting Add-on" with LightGBM and CatBoost for regression and for classification. The add-on models are not in Simple mode, the guided page, the AutoML comparison, or "Code for this run".

- macOS: LightGBM needs the OpenMP library, which the LightGBM package does not contain. `brew install libomp` installs the library. Without the library, a LightGBM run stops with a message that states this command.
- Windows: LightGBM needs the Microsoft Visual C++ Redistributable (2015 or later), which most Windows computers have.
- Size: the CatBoost package is about 100 MB on Windows and Linux and about 30 MB on macOS, and installs plotly and graphviz with it. The LightGBM package is 1.5 to 3.5 MB.
- Desktop applications do not contain the add-on because the build files exclude LightGBM and CatBoost.

LightGBM and CatBoost fit in a worker process, one for each fit, and are not loaded into the DiGiTerra process, which adds about one second to a fit. DiGiTerra copies the fitted trees into number arrays and computes predictions from the arrays with NumPy. A model file of an add-on model therefore also opens on a copy of DiGiTerra without the add-on. `docs/SECURITY_REVIEW.md` describes the copy and the checks.

On 14 tables with default settings, the add-on models scored about the same as the best of Gradient Boosting, Histogram Gradient Boosting, AdaBoost, and Random Forest. CatBoost was higher on 4 tables (by 0.005 to 0.018 in R² or accuracy), lower on 1, and within the spread of the folds on 9. LightGBM was higher on 1 (by 0.001) and within the spread on 13. `docs/boosting_addon_comparison_2026-12-24/REPORT.txt` has the record.

Tests need the packages in `requirements-dev.txt`, which include pytest. On macOS and Linux, tests run with `pip install -r requirements-dev.txt` and then `MPLBACKEND=Agg pytest tests/ -q`, or with `make test`. `make check` runs lint, tests, bundle check, and requirements check.

In Windows PowerShell, which has no `make`:

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
$env:MPLBACKEND = "Agg"
.venv\Scripts\python -m pytest tests/ -q
```

## Optional neural network models

A dense network and a residual network need PyTorch, which is an optional install. After the command below, Advanced mode lists the two networks for regression and for classification under Neural Networks.

```bash
pip install -r requirements-nn.txt
```

The same command installs TabICL 2, a pretrained model for tables. Advanced mode lists TabICL for regression and for classification. The first TabICL run downloads a weights file of about 110 MB from huggingface.co.

The desktop builds do not include the network models or TabICL. `docs/NEURAL_NETWORKS.md` has a smaller CPU-only install for Linux, the settings, and a comparison of the networks with the other models.

## First run

1. Start the application with `python app.py` and open http://127.0.0.1:5000.
2. Select Try an Example on the welcome screen and choose Penguins, which is a classification example.
3. Open Data Exploration and select Evaluate to read the descriptive statistics and figures.
4. Open Model Preprocessing, keep the suggested settings, and continue to Modeling.
5. Select Run This Model in Simple mode. The results page shows the metrics, figures, and download buttons. The page also shows a data-check warning that the test accuracy is close to 1. The warning is expected for this example, because the three penguin species differ clearly in the measured features. The warning appears for every score that high and asks for a check of the features and the split.
6. Continue to Inference on New Data and select Use the Example Rows to predict new rows.

The Documentation tab in the application has a screen recording of these steps.

## Desktop application without a terminal

A built desktop application includes Python and the packages that DiGiTerra uses, and opens without a terminal. The build scripts below make the application from this repository, and `docs/BUILD_INSTRUCTIONS.md` has the details. The web view requirements under Install and run still apply.

| Platform | Build command | Result |
|----------|---------------|--------|
| macOS | `./build/build_macos.sh` | `dist/DiGiTerra.app` |
| Windows | `build\build_windows.bat` | `dist\DiGiTerra\DiGiTerra.exe` |
| Linux | `./build/build_linux.sh` | `dist/DiGiTerra/DiGiTerra` |
| Red Hat Enterprise Linux 9 and 10, AlmaLinux, Rocky Linux | `./build/build_redhat.sh` | `dist/DiGiTerra-<version>-RedHat-x86_64.tar.xz` |

The Red Hat application has its own window library and needs no other install. Extract the file, open the folder, and double-click `DiGiTerra`. The first start also puts DiGiTerra in the application menu.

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
