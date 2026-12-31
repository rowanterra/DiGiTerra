# Configuration

This page covers running DiGiTerra as a web service or from the command line. The Documentation tab in the app describes the app itself.

## Running the web app

`python app.py` starts the Flask development server on `127.0.0.1:5000`. `DIGITERRA_HOST` and `DIGITERRA_PORT` override the address.

For production, waitress with eight threads:

```bash
waitress-serve --listen=0.0.0.0:5000 --threads=8 --connection-limit=1000 --channel-timeout=60 --no-clear-untrusted-proxy-headers app:app
```

waitress removes the `X-Forwarded-For` and `X-Forwarded-Host` headers by default. The `--no-clear-untrusted-proxy-headers` option keeps both headers, and the application reads them only from an address in `DIGITERRA_TRUSTED_PROXIES`. Without the option, a proxy that replaces the `Host` header gets a 403 answer for each write, and the rate limit counts the proxy as one client.

Rate limits and part of the run coordination are in process memory, and waitress runs one process. In the server profile the application writes one access line for each request, with the identity, to the `digiterra.access` logger. The `desktop` profile also keeps session data in process memory, and the `server` profile writes session data to disk.

`URL_PREFIX` serves the app under a prefix as well as at the root:

```bash
export URL_PREFIX=digiterra
python app.py
```

The page is then at `http://127.0.0.1:5000/digiterra/` and at `http://127.0.0.1:5000/`. The Dockerfile sets `URL_PREFIX=digiterra`.

## Environment variables

The defaults below are those of `python app.py`. The desktop launcher (`desktop_app.py`) changes six defaults and selects a free port, also with `--browser` or on a Linux computer without a window library, where it opens the default browser. The tables show the desktop value where it differs. A boolean variable is on when its value is `1`, `true`, `yes`, or `on`. A limit of `0` turns that limit off. `docs/SECURITY_REVIEW.md` describes the purpose of the limits.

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
| `DIGITERRA_ALLOWED_HOSTS` | none (every host) | `127.0.0.1`, `localhost`, `::1` | Comma-separated host names the server answers to. An entry that starts with a dot matches its subdomains, and `*` turns the check off. Another `Host` header gets a 400. |
| `DIGITERRA_SESSION_KEY` | a key file in the application support directory | not used | Key that signs the session cookie and the CSRF token where an identity is required. |
| `DIGITERRA_SESSION_BACKEND` | `memory` (`disk` under `server`) | `memory` | Where session data is stored. Disk sessions are for one server process. A process keeps a session in memory after the first read and does not read a save of another process. |
| `DIGITERRA_STALE_SESSION_HOURS` | `24` | same | Age after which a session folder is removed. |
| `DIGITERRA_HELD_FILE_WAIT_SECONDS` | `5` | same | Longest wait, in seconds, for a file of the earlier run that another program has open when a finished run moves its files into the session folder. After the wait the run ends with a message that names the file. |
| `DIGITERRA_USE_JS_BUNDLE` | off | same | Serve `static/js/app.bundle.js` in place of the separate scripts. |

Upload and memory limits

| Variable | Default | Desktop | Description |
| --- | --- | --- | --- |
| `DIGITERRA_MAX_UPLOAD_MB` | `0` (uses the next row) | `1024` | Largest request body in MB. |
| `DIGITERRA_DEFAULT_MAX_UPLOAD_MB` | `32` | not used | Request body limit when `DIGITERRA_MAX_UPLOAD_MB` is `0`. |
| `DIGITERRA_ENFORCE_UPLOAD_LIMIT` | off | off | Refuse a file larger than `DIGITERRA_MAX_UPLOAD_MB` with a message, before parsing. |
| `DIGITERRA_WARN_UPLOAD_MB` | `1` | same | File size in MB above which the upload page shows a size note. |
| `DIGITERRA_MAX_CELLS` | `5000000` | `10000000` | Most cells the reader parses from one file. |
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
| `DIGITERRA_SHAP_MAX_FEATURES` | `200` | Most features, after encoding, for which the SHAP summary is computed. `0` removes the limit. |
| `DIGITERRA_SHAP_MAX_SECONDS` | `180` | Longest estimated time of the SHAP summary. The step times one row and multiplies by the row count. Above the limit a note takes the place of the plot. `0` removes the limit. |
| `DIGITERRA_JOB_CORES` | CPU cores divided by concurrent runs (1 in the built app) | CPU cores per run. |
| `DIGITERRA_ISOLATE_WORK` | off (on under `server`) | Parse uploads in a child process with memory and time limits. Training runs in the main process. |
| `DIGITERRA_WORKER_MEMORY_MB` | `4096` | Data memory of a parsing child process, in MB, used when `DIGITERRA_MAX_FRAME_MB` is `0`. Otherwise the data memory is four times `DIGITERRA_MAX_FRAME_MB`. |
| `DIGITERRA_WORKER_BASE_MB` | `768` | Memory for the interpreter and libraries in a parsing child process, in MB, added to the data limit. |
| `DIGITERRA_WORKER_TIMEOUT_SECONDS` | `1800` | Default time limit of a child process. Upload parsing uses `DIGITERRA_PARSE_TIMEOUT_SECONDS`. |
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
| `DIGITERRA_ACCESS_LOG` | on | In the server profile, write one line for each request to the `digiterra.access` logger: address, identity, method, path, status, and size. `0` turns the line off. |
| `DIGITERRA_RATE_LIMIT` | off (on under `server`) | Limit requests per client. |
| `DIGITERRA_RATE_PER_MINUTE` | `120` | Sustained request rate per client. |
| `DIGITERRA_RATE_BURST` | `40` | Requests allowed in a burst. |

Bundles

| Variable | Default | Description |
| --- | --- | --- |
| `DIGITERRA_ALLOW_BUNDLE_IMPORT` | off (on in the desktop app) | Allow `POST /import-bundle`. |
| `DIGITERRA_ALLOW_OTHER_BUNDLES` | off (on in the desktop app) | Allow `POST /import-bundle` to read a bundle that another installation signed, when the request has `accept_other=1`. Needs `DIGITERRA_ALLOW_BUNDLE_IMPORT`. |
| `DIGITERRA_TRIAL_PREDICTION` | on | Before a bundle of another installation is loaded, read the model and ask for trial predictions in a separate process. `0` turns the trial off. |
| `DIGITERRA_TRIAL_TIMEOUT_SECONDS` | `120` | Time limit of the trial process, in seconds. |
| `DIGITERRA_BUNDLE_KEY` | a key file created in the support directory | Signing key. Installations with the same key can exchange bundles. |
| `DIGITERRA_MAX_BUNDLE_MEMBER_MB` | `512` | Largest file inside an imported bundle, in MB. |
| `DIGITERRA_MAX_BUNDLE_TOTAL_MB` | `1024` | Largest unpacked bundle, in MB. |
| `DIGITERRA_ALLOW_LEGACY_PICKLE` | off | Read bundles from before the skops format. |

Testing

| Variable | Default | Description |
| --- | --- | --- |
| `DIGITERRA_CHROMIUM` | none | Path to a Chromium binary for the browser tests when Playwright's own browser is absent. |
| `DIGITERRA_REQUIRE_BROWSER` | off | Set to `1` to fail, rather than skip, the browser tests when no browser is found. |

## Regression stability across seeds

`python_scripts/preprocessing/evaluate_regression_robustness.py` repeats the train/test split and cross-validation over a set of seeds, keeps the split consistent within each seed, and writes metrics per seed for each combination of model and feature set, with aggregate statistics (median, mean, standard deviation, and 95% empirical interval). A model chosen this way still needs a test on an independent dataset before any conclusion about how the model generalizes.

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
