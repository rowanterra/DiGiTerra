# DiGiTerra 0.2.0

[![tests](https://github.com/rowanterra/DiGiTerra/actions/workflows/tests.yml/badge.svg)](https://github.com/rowanterra/DiGiTerra/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-forestgreen.svg)](https://github.com/rowanterra/DiGiTerra/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25490756.svg)](https://doi.org/10.5281/zenodo.25490756)
![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20to%203.13-forestgreen.svg)

DiGiTerra is a Flask application for data exploration, preprocessing, model training, and inference on tabular data (CSV, delimited text, Excel, and Parquet files). A desktop wrapper runs the same application on macOS, Windows, and Linux.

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

## Desktop application without a terminal

The prebuilt application includes Python and the Python packages that DiGiTerra uses. The web view requirements of the operating system, listed under Install and run, still apply.

| Platform | Steps |
|----------|-------|
| macOS | Download `DiGiTerra.app` or the `.dmg` from Releases, drag the app into `/Applications`, and open the app. |
| Windows | Download the `DiGiTerra` folder from Releases, extract the folder, and open `DiGiTerra.exe`. |
| Linux | Download the `DiGiTerra` folder from Releases, extract the folder, run `chmod +x DiGiTerra/DiGiTerra`, and open `DiGiTerra`. |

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

## Acknowledgements

DiGiTerra is built on scikit-learn, NumPy, pandas, SciPy, matplotlib, seaborn, SHAP, and Flask. `docs/ACKNOWLEDGEMENTS.md` has the references for these packages and for the example datasets.

## License

MIT. See `LICENSE`.
