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
pip install -r requirements.txt -r requirements-dev.txt
MPLBACKEND=Agg pytest tests/ -q
```

`make test` runs the same command. Integration tests under `tests/integration/` use the Flask test client and, for the browser tests, Playwright. The test of the example flow is skipped when `examples/iris.csv` is missing.

`tests/conftest.py` sets `DIGITERRA_APP_SUPPORT_DIR` and `DIGITERRA_OUTPUT_DIR` to a directory under the system temp directory before the app is imported, so uploads and generated files stay out of the real app-support directory. The log directory is not redirected. A test run writes to `LOG_DIR` from `python_scripts/config.py` (on Linux `~/.cache/DiGiTerra/logs`, on macOS `~/Library/Logs/DiGiTerra`, on Windows `%APPDATA%\DiGiTerra\Logs`).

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
| `scripts/` | Maintainer scripts that the app does not import. |
| `tests/` | `unit/` and `integration/`. |
| `deploy/` | Dockerfile and Helm chart. |
| `docs/` | Guides. |

`core.js` defines the API root, fetch wrapper, `showTab`, and shared helpers such as `formatDateTimeForFilename` and `downloadFile`. `upload.js` handles upload and exploration, `preprocess.js` the preprocess form, `modeling.js` training and results, `inference.js` prediction and the AutoML and advanced forms, and `app.js` the welcome screen, navigation, and popups.

Training runs in `python_scripts/app_model_training.py`, which looks up the model in `python_scripts/model_registry.py`. Exploration is in `python_scripts/app_exploration.py`, inference in `python_scripts/app_prediction.py`, and paths and the URL prefix in `python_scripts/config.py`. `apply_plot_style()` in `python_scripts/plotting/plot_style.py` applies one style to training and export figures. Tests and scripts refer to the dated records in `docs/` by name. `docs/NOTEBOOK.md`, `docs/RERUN_LOG.md`, and `CHANGELOG.md` are the project records.

## Frontend bundle

`npm run build` writes `static/js/app.bundle.js` from the split files. `npm run lint` builds the bundle, lints the split files, and lints the bundle with `no-undef` on. `npm run check-bundle` fails when the committed bundle differs from a fresh build, so after editing a file under `static/js/`, run `npm run build` and commit the bundle with the change.

## Adding a model

1. Add an entry to `MODEL_REGISTRY` in `python_scripts/model_registry.py`. The key is the model name the page sends (for example `"Ridge"`), and the value is the tuple `(train_function, problem_type)`, where `problem_type` is `"regression"`, `"classification"`, or `"cluster"`.
2. Extend `get_model_kwargs(model_key, ...)` to return the constructor kwargs for the key, including `random_state` where the estimator accepts one.
3. Add a unit test in `tests/unit/test_model_registry.py` for the key and the kwargs.

`app_model_training.py` dispatches through the registry, so no new branch is needed there.

## Style and CI

`ruff check .` and `ruff format --check .` use the configuration in `pyproject.toml` (line length 120, rule sets E, F, I, B, and UP), and CI fails on a finding from either.

CI (`.github/workflows/tests.yml`) runs on each push and pull request to `main`, on Ubuntu, macOS, and Windows with Python 3.11, 3.12, and 3.13. Each job installs the requirements, runs `scripts/check_requirements.py`, `npm run lint`, `npm run check-bundle`, `ruff check .`, `ruff format --check .`, `scripts/check_language.py`, the notices check, and `npm audit`, installs a Chromium for Playwright, and runs `pytest tests/` with `DIGITERRA_REQUIRE_BROWSER=1`, so a browser test that skips is counted as a failure.

The JSON response shape is described in `docs/API_RESPONSES.md`.

## The guided page and accessibility

`/guided` is a second front end on the same routes (`templates/guided.html`, `static/js/guided.js`, `routes/guided.py`). The guided page is plain HTML and one script with no bundle step. `docs/ACCESSIBILITY.md` describes the page's WCAG 2.2 AA features. Before a release, a person goes through the guided page (upload, target, model, run, result, predict) once with the keyboard alone and once with VoiceOver on macOS, and `tests/integration/test_browser_guided.py` and `tests/integration/test_browser_advanced.py` run in Chromium through Playwright (`requirements-dev.txt`) with axe-core (`npm ci`). On a local machine the Chromium is the one `python -m playwright install chromium` downloads, or the browser named in `DIGITERRA_CHROMIUM`, for example `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome` on macOS.

## Code of conduct

Contributors follow the Contributor Covenant, version 2.1, in `.github/CODE_OF_CONDUCT.md`.
