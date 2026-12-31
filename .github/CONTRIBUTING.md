# Contributing to DiGiTerra

## Reporting a problem and asking for help

Bug reports, questions, and feature requests go to the issue tracker at
https://github.com/rowanterra/DiGiTerra/issues, which has a form for each. The bug report form asks for
the DiGiTerra version (the first line of `README.md`, or `environment.digiterra` in a run's
`manifest.json`), operating system, Python version, page and mode, the smallest file that shows the
problem, and the message on the page. Please report a suspected security vulnerability by email as
`SECURITY.md` describes, not in a public issue.

## Branches and pull requests

1. Create a feature branch from `main`.
2. Push the branch and open a pull request into `main`.
3. Fix any CI failure before merging.

## Tests

From the project root:

```bash
pip install -r requirements.txt -r requirements/dev.txt
MPLBACKEND=Agg pytest tests/ -q
```

Integration tests under `tests/integration/` use the Flask test client and, for the browser tests, Playwright. The test of the example flow is skipped when `examples/iris.csv` is missing.

`tests/conftest.py` sets `DIGITERRA_APP_SUPPORT_DIR` and `DIGITERRA_OUTPUT_DIR` to a directory under the system temp directory before the app is imported, which keeps uploads and generated files out of the real app-support directory. The log directory is not redirected. A test run writes to `LOG_DIR` from `python_scripts/config.py` (on Linux `~/.cache/DiGiTerra/logs`, on macOS `~/Library/Logs/DiGiTerra`, on Windows `%APPDATA%\DiGiTerra\Logs`).

A new feature needs a test of what the feature does. A fix needs a test that fails without the fix. The tests are in the pull request with the code.

## Repository layout

| Path | Contents |
|------|----------|
| `app.py` | Web entry point. Imports the Flask app from `core/flask_app.py`. |
| `desktop_app.py` | Desktop entry point. Checks for an open window (`core/one_window.py`), then calls `core/desktop.py`. |
| `core/` | `flask_app.py` (app object, session cookie, upload size limit), `desktop.py` (pywebview window and save dialog), `errors.py` (JSON error handlers), `state.py` (bounded session store), `constants.py`, `helpers.py`. |
| `routes/` | Blueprints: `main.py` (index, progress SSE), `upload.py`, `exploration.py`, `preprocess.py`, `modeling.py`, `prediction.py`, `assets.py`, `guided.py`. |
| `python_scripts/` | `config.py` (paths, URL prefix, session output scope), `model_registry.py`, `app_model_training.py`, `app_exploration.py`, `app_prediction.py`, `helpers.py`, `models/`, `preprocessing/`, `plotting/`. |
| `templates/index.html`, `templates/guided.html` | The classic page and the guided page. |
| `static/js/` | `init.js`, `core.js`, `upload.js`, `preprocess.js`, `modeling.js`, `inference.js`, `app.js`, and the built `app.bundle.js`. |
| `scripts/` | Maintainer scripts that the app does not import. `frontend/` has the npm packages and the lint settings of the page scripts. |
| `requirements/` | Optional packages (`boost.txt`, `nn.txt`) and the packages for tests (`dev.txt`). |
| `tests/` | `unit/` and `integration/`. |
| `deploy/` | Dockerfile and Helm chart. |
| `docs/` | Guides. |

`core.js` defines the API root, fetch wrapper, `showTab`, and shared helpers such as `formatDateTimeForFilename` and `downloadFile`. `upload.js` has the code for upload and exploration, `preprocess.js` the preprocess form, `modeling.js` training and results, `inference.js` prediction and the AutoML and advanced forms, and `app.js` the welcome screen, navigation, and popups.

Training runs in `python_scripts/app_model_training.py`, which looks up the model in `python_scripts/model_registry.py`. Exploration is in `python_scripts/app_exploration.py`, inference in `python_scripts/app_prediction.py`, and paths and the URL prefix in `python_scripts/config.py`. `apply_plot_style()` in `python_scripts/plotting/plot_style.py` applies one style to training and export figures. Tests and scripts refer to the dated records in `docs/` by name. `docs/CHANGELOG.md` is the project record.

## Frontend bundle

The commands of the page scripts are in `scripts/frontend/package.json` and run from the project root:

```bash
npm --prefix scripts/frontend ci
npm --prefix scripts/frontend run build
npm --prefix scripts/frontend run lint
npm --prefix scripts/frontend run check-bundle
```

`build` writes `static/js/app.bundle.js` from the split files. `lint` builds the bundle, lints the split files, and lints the bundle with `no-undef` on. `check-bundle` fails when the committed bundle differs from a fresh build. After editing a file under `static/js/`, run `build` and commit the bundle with the change.

## Adding a model

1. Add an entry to `MODEL_REGISTRY` in `python_scripts/model_registry.py`. The key is the model name the page sends (for example `"Ridge"`), and the value is the tuple `(train_function, problem_type)`, where `problem_type` is `"regression"`, `"classification"`, or `"cluster"`.
2. Extend `get_model_kwargs(model_key, ...)` to return the constructor kwargs for the key, including `random_state` where the estimator accepts one.
3. Add a unit test in `tests/unit/test_model_registry.py` for the key and the kwargs.

`app_model_training.py` dispatches through the registry and needs no new branch.

## Style and CI

`ruff check .` and `ruff format --check .` use the configuration in `pyproject.toml` (line length 120, rule sets E, F, I, B, and UP), and CI fails on a finding from either. The checks before a pull request, from the project root:

```bash
npm --prefix scripts/frontend run lint
npm --prefix scripts/frontend run check-bundle
ruff check .
ruff format --check .
python scripts/check_language.py
python scripts/check_requirements.py
MPLBACKEND=Agg pytest tests/ -q
```

CI (`.github/workflows/tests.yml`) runs on each push and pull request to `main`, on Ubuntu, macOS, and Windows with Python 3.11, 3.12, and 3.13. Each job installs the requirements, runs `scripts/check_requirements.py`, the `lint` and `check-bundle` commands above, `ruff check .`, `ruff format --check .`, `scripts/check_language.py`, the notices check, and `npm audit`, installs a Chromium for Playwright, and runs `pytest tests/` with `DIGITERRA_REQUIRE_BROWSER=1`, which counts a skipped browser test as a failure. The check for known vulnerabilities in the pinned packages (`pip-audit`) is a workflow of its own, `.github/workflows/vulnerabilities.yml`, and does not change the tests badge of the README.

The JSON response shape is described in `docs/API_RESPONSES.md`.

## The guided page and accessibility

`/guided` is a second front end on the same routes (`templates/guided.html`, `static/js/guided.js`, `routes/guided.py`). The guided page is plain HTML and one script with no bundle step. `docs/ACCESSIBILITY.md` describes the page's WCAG 2.2 AA features. Before a release, a person goes through the guided page (upload, target, model, run, result, predict) once with the keyboard alone and once with VoiceOver on macOS, and `tests/integration/test_browser_guided.py` and `tests/integration/test_browser_advanced.py` run in Chromium through Playwright (`requirements/dev.txt`) with axe-core (`npm --prefix scripts/frontend ci`). On a local machine the Chromium is the one `python -m playwright install chromium` downloads, or the browser named in `DIGITERRA_CHROMIUM`, for example `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome` on macOS.

## Code of conduct

Contributors follow the Contributor Covenant, version 2.1, in `.github/CODE_OF_CONDUCT.md`.
