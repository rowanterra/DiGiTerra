# DiGiTerra documentation

## Workflow

1. Upload a CSV file. The file becomes the working dataset.
2. Data Exploration computes correlation matrices, pairplots, and descriptive statistics.
3. Model Preprocessing selects targets and indicators, cleaning, and transformations.
4. Modeling trains the model and computes metrics.
5. Inference applies the trained model to a new dataset. The Inference Results page shows the inference summary, training plot (Predicted vs Actual and Residuals) with the inference points drawn on the scatter panel, and inference distribution histogram.
6. Downloads provide PDF figures and spreadsheet summaries.

## Terms

Indicators are the input columns. Targets are the output columns to predict or cluster. Transformers encode non-numeric columns for modeling. Stratification balances the split or the evaluation on a selected variable.

## Regression stability across seeds

`python_scripts/preprocessing/evaluate_regression_robustness.py` repeats the train/test split and cross-validation over a set of seeds, keeps the split consistent within each seed, and writes per-seed metrics for every model and feature-set combination together with aggregate statistics (median, mean, standard deviation, and 95% empirical interval). The guide example uses 30 seeds, and the summary file reports the spread across seeds. A model selected this way is evaluated on an independent dataset before conclusions about generalization are drawn.

```bash
python python_scripts/preprocessing/evaluate_regression_robustness.py \
  --input /path/to/data.xlsx \
  --sheet Literature \
  --target TREE \
  --features pH,Fe,Mn,Al,SO4 \
  --keep-feature pH \
  --stratify-col pH \
  --seed-start 0 \
  --seed-count 30 \
  --output-dir output \
  --output-stem tree_robustness
```

The script writes `output/tree_robustness_per_seed.csv` (one row per seed, model, and feature set) and `output/tree_robustness_summary.csv` (median, mean, standard deviation, and 95% empirical interval).

## File format and column entry

DiGiTerra reads CSV, tab-separated text (.tsv), delimited text (.txt), Excel (.xlsx and .xlsm, first sheet only), and Parquet files. A .tsv file is read with tabs. The separator of a .csv or .txt file is detected as a comma, tab, semicolon, or vertical bar. The first row of a text or Excel file is the header, and the Parquet schema names the columns.

Columns are selected with spreadsheet-style letters (A, B, C, ...). A range is written `A-D`, and several selections are separated with commas, for example `A-D, F, H`.

## Values below a detection limit

A laboratory reports a value below its detection limit as text, such as `<0.5`. On upload, DiGiTerra reads each text column in which every other cell is a number or a blank. The upload counts such values and leaves the cells as read. Model Preprocessing then shows four rules for a value below a limit: half the limit, the limit, 0, or no replacement. No rule is preset, and the page does not continue until a rule is selected. The guided page sends the rule with the file. `scripts/score_bundle.py` applies the rule that the bundle recorded at training. A value above an upper limit, such as `>100`, becomes the limit under each of the three replacement rules. A cell such as `ND` or `BDL`, which states no limit, becomes a blank, and the blank follows the cleaning settings of Model Preprocessing. The upload summary, the run notes and `manifest.json` (`preprocessing.detection_limits`) state the rule, the columns and the counts. A file of new rows on the Inference page gets the rule of the training file in the same columns. Substitution is a simple approximation. A high share of values below the limit in one column biases the statistics of that column.

## Target transform

For regression, Target Transform under Scaling on the Model Preprocessing page has the options None and Log (base 10). With Log, the model fits the base 10 logarithm of the target, and the stored model converts each prediction back. The metrics, figures and predictions stay in the units of the data. Log needs a target above 0 in every row, and a run with a target at or below 0 stops with a message. The prediction interval of such a model is measured on the logarithm. The interval of a new row is the prediction divided and multiplied by one factor, so the lower bound stays above 0.

## Group column

Group Column under Train/Test Split takes the column letter of a site, well or sample id. All rows of one group go to the same side of the split in the Simple, Advanced and AutoML modes, and the model comparison of AutoML and the hyperparameter search use grouped folds. The rows of one site are then all in the training set or all in the test set.

## Process map

```
Upload  ->  Data Exploration  ->  Model Preprocessing  ->  Modeling  ->  Outputs
              |                        |                      |
              +------ Backend pipelines +---------------------+
```

## Repository layout

| Path | Contents |
| --- | --- |
| `app.py`, `desktop_app.py` | entry points |
| `core/`, `routes/`, `python_scripts/` | application code: state, jobs, and security in `core/`, Flask routes in `routes/`, and models, preprocessing, plotting, and reporting in `python_scripts/` |
| `static/`, `templates/` | browser assets and page templates |
| `tests/` | pytest suite with unit and integration tests (`make test`) |
| `scripts/` | one-purpose scripts: adversarial check, roundtrip check, trainer defaults, every-model sweep, language check, bundle rerun |
| `examples/` | example datasets |
| `docs/` | documentation and dated verification records (adversarial checks, roundtrips, sweeps, `differential_test_E1/`, `audit_2026-09-25/`, `tree_platform_difference_2026-09-25/`), named by tests and scripts; `docs/reviews/` has the review and audit notes |
| `build/`, `deploy/`, `dist/` | PyInstaller build files and specs; Docker and Kubernetes files; build output (not tracked) |
| `paper/` | JOSS manuscript |
| `docs/NOTEBOOK.md`, `docs/RERUN_LOG.md`, `CHANGELOG.md` | project records (CMP-004) |
| `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `package.json`, `package-lock.json`, `Makefile` | environment and build commands (CMP-003) |
| `LICENSE`, `CITATION.cff`, `docs/THIRD_PARTY_NOTICES.md`, `.github/CONTRIBUTING.md`, `.github/SECURITY.md` | release and policy files (CMP-006) |

## Code map

- Page: `templates/index.html`, with `static/js/` modules (`init.js`, `core.js`, `upload.js`, `preprocess.js`, `modeling.js`, `inference.js`, `app.js`) or `static/js/app.bundle.js` when `DIGITERRA_USE_JS_BUNDLE=1`.
- Styling: `static/style.css`.
- Application object, session cookie, and upload size limit: `core/flask_app.py`.
- Routes: `routes/` (`main.py`, `upload.py`, `exploration.py`, `preprocess.py`, `modeling.py`, `prediction.py`, `assets.py`).
- Session store, error handlers, constants: `core/state.py`, `core/errors.py`, `core/constants.py`.
- Training orchestration: `python_scripts/app_model_training.py`, with the model lookup in `python_scripts/model_registry.py`.
- Data exploration (correlation, pairplot, auto-detect): `python_scripts/app_exploration.py`.
- Inference: `python_scripts/app_prediction.py`.
- Preprocessing and plotting: `python_scripts/preprocessing/`, `python_scripts/plotting/`.
- Plot style: `python_scripts/plotting/plot_style.py`. `apply_plot_style()` runs at the start of `visualize_predictions()` and `plot_regression_bundle()`, so training and export figures share one style.
- Paths and URL prefix: `python_scripts/config.py`.

## Running the web app

`python app.py` starts the Flask development server on `127.0.0.1:5000`. `DIGITERRA_HOST` and `DIGITERRA_PORT` override the address.

For production, gunicorn with one worker:

```bash
gunicorn --bind 0.0.0.0:5000 --workers 1 --worker-class gthread --threads 8 --timeout 120 app:app
```

Session state is in process memory, so a second worker would answer "No data uploaded" for a session the first worker created.

`URL_PREFIX` serves the app under a prefix as well as at the root:

```bash
export URL_PREFIX=digiterra
python app.py
```

The page is then at `http://127.0.0.1:5000/digiterra/` and at `http://127.0.0.1:5000/`. The Dockerfile sets `URL_PREFIX=digiterra`.

### Environment variables

The defaults below are those of `python app.py`. The desktop launcher (`desktop_app.py`) changes six defaults and selects a free port, and the tables show the desktop value where it differs. A boolean variable is on when its value is `1`, `true`, `yes`, or `on`. A limit of `0` turns that limit off. `docs/SECURITY_REVIEW.md` describes the threat each limit addresses.

Paths and logging

| Variable | Default | Desktop | Description |
| --- | --- | --- | --- |
| `DIGITERRA_BASE_DIR` | repository root | application directory | Directory with `templates/` and `static/`. |
| `DIGITERRA_APP_SUPPORT_DIR` | per-platform application data directory | same | Directory for the signing key, session files, and queue database. |
| `DIGITERRA_OUTPUT_DIR` | `user_visualizations/` in the support directory | same | Directory for figures, run records, and predictions. |
| `LOG_LEVEL` | `INFO` | same | Python logging level. |
| `DIGITERRA_DEBUG` | off | same | Desktop only. Set to `1` to write a startup failure to the log file. |

Server and profile

| Variable | Default | Desktop | Description |
| --- | --- | --- | --- |
| `DIGITERRA_PROFILE` | `desktop` | `desktop` | `server` turns on authentication, CSRF checks, rate limits, worker isolation, the run queue, and disk sessions, unless a variable below sets one of them. A value other than `desktop` or `server` stops the start with an error. |
| `DIGITERRA_HOST` | `127.0.0.1` | `127.0.0.1` | Address the server listens on. |
| `DIGITERRA_PORT` | `5000` | a free port | Port the server listens on. |
| `URL_PREFIX` | none | none | Path prefix for a hosted instance, for example `digiterra`. |
| `DIGITERRA_SESSION_BACKEND` | `memory` (`disk` under `server`) | `memory` | Where session data is stored. |
| `DIGITERRA_STALE_SESSION_HOURS` | `24` | same | Age after which a session folder is removed. |
| `DIGITERRA_USE_JS_BUNDLE` | off | same | Serve `static/js/app.bundle.js` in place of the separate scripts. |

Upload and memory limits

| Variable | Default | Desktop | Description |
| --- | --- | --- | --- |
| `DIGITERRA_MAX_UPLOAD_MB` | `0` (uses the next row) | `1024` | Largest request body in MB. |
| `DIGITERRA_DEFAULT_MAX_UPLOAD_MB` | `32` | not used | Request body limit when `DIGITERRA_MAX_UPLOAD_MB` is `0`. |
| `DIGITERRA_ENFORCE_UPLOAD_LIMIT` | off | off | Refuse a file larger than `DIGITERRA_MAX_UPLOAD_MB` with a message, before parsing. |
| `DIGITERRA_WARN_UPLOAD_MB` | `1` | same | File size in MB above which the upload page shows a size note. |
| `DIGITERRA_MAX_CELLS` | `5000000` | `200000000` | Most cells the reader parses from one file. |
| `DIGITERRA_MAX_FRAME_MB` | `256` | `4096` | Largest parsed table in memory, in MB. |
| `DIGITERRA_MAX_TOTAL_FRAME_MB` | `1024` | `0` | Total memory for parsed tables across sessions, in MB. |
| `DIGITERRA_MAX_SESSIONS` | `32` | same | Most sessions kept in memory at once. A session record on disk stays after its session leaves memory. |

Training limits

| Variable | Default | Description |
| --- | --- | --- |
| `DIGITERRA_MIN_TEST_SIZE` | `0.05` | Smallest test fraction accepted. |
| `DIGITERRA_MAX_TEST_SIZE` | `0.90` | Largest test fraction accepted. |
| `DIGITERRA_MAX_CV_FOLDS` | `20` | Most cross-validation folds. |
| `DIGITERRA_MAX_SEARCH_CV_FOLDS` | `10` | Most folds in a hyperparameter search. |
| `DIGITERRA_MAX_SEARCH_ITERATIONS` | `100` | Most candidates in a randomized search. |
| `DIGITERRA_ALLOW_UNSAFE_OVERRIDE` | off (on in the desktop app) | Allow a blocking data check to be overridden with a written reason. Accepts `1`, `true`, or `yes`. |

Workers, queue, and progress

| Variable | Default | Description |
| --- | --- | --- |
| `DIGITERRA_MAX_CONCURRENT_TRAINING` | `2` | Training runs at once. |
| `DIGITERRA_JOB_CORES` | CPU cores divided by concurrent runs (1 in the built app) | CPU cores per run. |
| `DIGITERRA_ISOLATE_WORK` | off (on under `server`) | Parse uploads and train in a child process with memory and time limits. |
| `DIGITERRA_WORKER_MEMORY_MB` | `4096` | Memory limit of a training child process, in MB. |
| `DIGITERRA_WORKER_BASE_MB` | `768` | Memory for the interpreter and libraries in a parsing child process, in MB, added to the data limit. |
| `DIGITERRA_WORKER_TIMEOUT_SECONDS` | `1800` | Time limit of a training child process. |
| `DIGITERRA_PARSE_TIMEOUT_SECONDS` | `300` | Time limit of a parsing child process. |
| `DIGITERRA_QUEUE` | off (on under `server`) | Queue runs in a SQLite database. |
| `DIGITERRA_QUEUE_PATH` | `queue.sqlite3` in the support directory | Location of the queue database. |
| `DIGITERRA_MAX_QUEUE_DEPTH` | `50` | Most waiting runs. |
| `DIGITERRA_QUEUE_STALE_SECONDS` | `7200` | Age after which a running job with no heartbeat returns to the queue. |
| `DIGITERRA_MAX_CONCURRENT_STREAMS` | `4` | Progress streams open at once on the server. |
| `DIGITERRA_PROGRESS_TIMEOUT_SECONDS` | `900` | Longest a progress stream stays open. |
| `DIGITERRA_RESULT_WAIT_SECONDS` | `120` | Time the progress stream waits for a result after progress reaches 100. |

Authentication and request limits

| Variable | Default | Description |
| --- | --- | --- |
| `DIGITERRA_REQUIRE_AUTH` | off (on under `server`) | Require an identity from a trusted proxy or the shared secret. |
| `DIGITERRA_AUTH_HEADER` | `X-Forwarded-User` | Header that contains the user name from the proxy. |
| `DIGITERRA_TRUSTED_PROXIES` | none | Comma-separated addresses or networks whose identity header is accepted. |
| `DIGITERRA_SHARED_SECRET` | none | Token accepted in the `X-DiGiTerra-Token` header. |
| `DIGITERRA_REQUIRE_CSRF` | off (on under `server`) | Require the CSRF token on requests that change state. |
| `DIGITERRA_COOKIE_SECURE` | off | Mark cookies as Secure when the request itself is not HTTPS. |
| `DIGITERRA_RATE_LIMIT` | off (on under `server`) | Limit requests per client. |
| `DIGITERRA_RATE_PER_MINUTE` | `120` | Sustained request rate per client. |
| `DIGITERRA_RATE_BURST` | `40` | Requests allowed in a burst. |

Bundles

| Variable | Default | Description |
| --- | --- | --- |
| `DIGITERRA_ALLOW_BUNDLE_IMPORT` | off (on in the desktop app) | Allow `POST /import-bundle`. |
| `DIGITERRA_BUNDLE_KEY` | a key file created in the support directory | Signing key. Installations with the same key can exchange bundles. |
| `DIGITERRA_MAX_BUNDLE_MEMBER_MB` | `512` | Largest file inside an imported bundle, in MB. |
| `DIGITERRA_MAX_BUNDLE_TOTAL_MB` | `1024` | Largest unpacked bundle, in MB. |
| `DIGITERRA_ALLOW_LEGACY_PICKLE` | off | Read bundles from before the skops format. |

Testing

| Variable | Default | Description |
| --- | --- | --- |
| `DIGITERRA_CHROMIUM` | none | Path to a Chromium binary for the browser tests when Playwright's own browser is absent. |
| `DIGITERRA_REQUIRE_BROWSER` | off | Set to `1` to fail, rather than skip, the browser tests when no browser is found. |

## Novelty and range columns

A model returns a prediction for any row whose columns parse, including a row unlike the
training data. Two sets of columns in `predictions.csv` mark rows that differ from the
training data.

`novelty_score` comes from an IsolationForest fitted on the training rows, on the same
features the model uses. A higher score means a row more like the training rows.
`novel_row` is true when the score falls below the first percentile of the training
rows' own scores. That threshold is recorded when the model is trained and is not
recomputed from the new file, because a file of unusual rows would otherwise look
ordinary compared with itself. `out_of_range_columns` lists the numeric columns whose value
for that row falls outside the range seen in training, and is empty when none do.
A run with outlier capping also writes `capped_columns`, the feature columns whose value
the capping limited to the bounds of the training rows in that row.

A regression run also writes `lower_90` and `upper_90`, a 90 percent interval from
split conformal. The half-width is the quantile of the absolute residuals on the
validation rows, in the units of the target. Coverage of at least nine rows in ten depends on
the new rows being exchangeable with the calibration rows. Novelty scores can mark unusual
inputs but cannot verify this assumption.

A classification run writes one `probability_` column per class and `max_probability`.
An estimator with no probability of its own writes neither, and the model card records
that it could not.

The model card records the detector, the threshold, the training ranges, alpha and the
validation size, so a reader of a run sees the same numbers without the file.

## Accessibility

### ARIA attributes

`templates/index.html` uses `role="navigation"` on the navigation, `role="status"` on status messages, and `role="region"` with labels on the main sections. Dynamic updates use `aria-live` regions (`polite` for general updates, `assertive` for errors). Controls without visible text have `aria-label`. Form inputs reference help text with `aria-describedby`, required fields have `aria-required="true"`, and the scripts set `aria-invalid="true"` on a field that fails validation.

### Keyboard navigation

A "Skip to main content" link appears on focus. The scripts move focus to the active tab and to error messages. Interactive elements have visible focus outlines, and the tab order follows the page order.

### Screen readers

Status changes and errors are announced through the live regions. Every form control and button has an accessible name. Extra descriptions use the `sr-only` class, which hides the text visually. Toggle switches receive ARIA labels from the adjacent text.

### Visual structure

Focus states use a high-contrast outline. Headings follow a hierarchy, and the document declares `lang="en"`.
