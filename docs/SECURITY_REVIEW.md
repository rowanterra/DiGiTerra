# Security controls

This page describes the security controls in the code and the open items. `tests/unit/test_docs.py` fails when the code reads a `DIGITERRA_*` variable that neither this page nor `docs/CONFIGURATION.md` names.

DiGiTerra runs as a single-user desktop application and as a web app under waitress, and the two need different defaults. `DIGITERRA_PROFILE` selects one set of defaults, so an operator does not have to set each control separately.

## Deployment profile

The `desktop` profile is the default and is what `desktop_app.py` runs. The desktop profile has no sign-in, CSRF token, or rate limit, because the only user is the person at the computer. With `--browser`, or on a Linux computer without a window library, `desktop_app.py` opens the default browser in place of its window. The address is `127.0.0.1` there too, and the limits are the same. The `server` profile requires all three. `DIGITERRA_REQUIRE_AUTH`, `DIGITERRA_REQUIRE_CSRF`, and `DIGITERRA_RATE_LIMIT` turn one control on or off separately, for example while a proxy is being set up.

DiGiTerra does not have its own sign-in. `core/security.py` reads the user name from the header named in `DIGITERRA_AUTH_HEADER` (default `X-Forwarded-User`), and only when the request comes from an address in `DIGITERRA_TRUSTED_PROXIES`. A single sign-on proxy, such as the one in front of EDX, sets that header. The header is ignored from any other address, because any client that reaches the port can set the header. For a deployment without a proxy, `DIGITERRA_SHARED_SECRET` sets a token that the server compares in constant time with the `X-DiGiTerra-Token` header.

Neither method provides a login page or logout. The server profile writes an access log with the identity of each request. Where an identity is required, the session cookie is the session id and an HMAC-SHA256 signature over the id and the user name. A request with another user's cookie, or with an id the server did not issue, fails the signature check and receives a new, empty session. The key is `DIGITERRA_SESSION_KEY`, or a file of 32 random bytes with owner-only permissions in the application support directory. With `DIGITERRA_SHARED_SECRET` the users have one identity, so the signature does not separate one user from another. A request that is refused with 401 sets no cookie.

CSRF protection uses a token that the server signs. The token is an HMAC-SHA256 signature over the session id under the same key. The server sets the token in the cookie `digiterra_csrf`, which page scripts can read, and the page sends the value in the `X-DiGiTerra-CSRF` header with each POST, PUT, PATCH, or DELETE request. `static/js/core.js` wraps `fetch` once, so individual calls do not need to add the header. The server compares the header with the signature for the session of the request. A form on another site can make the browser send the cookie but cannot read the cookie to set the header. A cookie and header that another party chose do not pass, and the token of one session does not pass in another session.

In both profiles, a POST, PUT, PATCH, or DELETE request whose `Origin` header names another site is refused with 403.

`DIGITERRA_ALLOWED_HOSTS` lists the host names the server answers to, and a request with another `Host` header is refused with 400 before a redirect is built. A server without the variable answers to every host name and logs a warning at start. The desktop profile answers to `127.0.0.1`, `localhost`, and `::1` unless the variable is set, which stops a DNS-rebinding page from reaching the local port. `/health` is exempt, because a container probe sends an address.

The rate limit is a token bucket per user name, or per IP address when there is no user name. When the connection comes from an address in `DIGITERRA_TRUSTED_PROXIES`, the IP address is the last entry of `X-Forwarded-For`, which that proxy wrote. From any other peer the header is ignored. The defaults are `DIGITERRA_RATE_PER_MINUTE` (120) and `DIGITERRA_RATE_BURST` (40). `/process`, `/predict`, and `/upload` cost ten tokens, and other routes cost one. The buckets are in process memory, so with more than one worker process each process allows the full rate.

## Uploads

The accepted file types are `.csv`, `.tsv`, `.txt`, `.xlsx`, `.xlsm`, and `.parquet`. `allowed_file` in `core/helpers.py` checks the extension, and `routes/upload.py` answers any other type with a 400. The file is written under `UPLOAD_DIR` with a generated name of ASCII characters (`upload_disk_name` in `core/helpers.py`). The name that the page shows comes from `clean_upload_name`, which keeps letters and digits, removes markup, quotes, and path parts, and cuts the name at 100 characters.

Three limits apply in order.

1. `MAX_CONTENT_LENGTH` in `core/flask_app.py` refuses an oversized request body before the file is read, and `core/errors.py` returns a JSON 413. The limit is `DIGITERRA_MAX_UPLOAD_MB` when that variable is positive and 32 MB otherwise.
2. `read_table_bounded` in `core/helpers.py` reads the column count from the CSV header, the first Excel row in read-only mode, or the Parquet metadata. The reader then stops after `DIGITERRA_MAX_CELLS` divided by the column count (default 5,000,000 cells), so an oversized file is refused before the whole file is in memory. A Parquet file whose metadata row count is over the limit is refused with no data read. An Excel file goes through the zip checks under Compressed inputs before openpyxl opens the file.
3. The parsed table is measured with `memory_usage(deep=True)` and refused above `DIGITERRA_MAX_FRAME_MB` (default 256). Text columns use far more bytes per cell than numeric columns, and this check catches them.

`tests/unit/test_limits.py` compares the peak memory of a refused read with a full parse of the same file.

`desktop_app.py` sets limits for one computer before the application module is imported: `DIGITERRA_MAX_UPLOAD_MB=1024`, `DIGITERRA_MAX_CELLS=10000000`, `DIGITERRA_MAX_FRAME_MB=4096`, and `DIGITERRA_MAX_TOTAL_FRAME_MB=0` (no total across sessions, because there is one session). The desktop launcher no longer disables the limits as early versions did. The launcher also turns on bundle import and the data-check override, described below.

`routes/upload.py` and `python_scripts/app_prediction.py` delete the uploaded file after reading the file, including when the read fails.

`routes/upload.py` shows a note for files larger than `FILE_SIZE_WARNING_MB` (`DIGITERRA_WARN_UPLOAD_MB`, default 1 MB) and for high cell counts. The note does not stop the upload. When `DIGITERRA_ENFORCE_UPLOAD_LIMIT` is on, a second size check against `DIGITERRA_MAX_UPLOAD_MB` runs in the application (`core/constants.py`).

The upload response returns the file name after `clean_upload_name`, so the name contains no markup. Column names are returned as data, because the page sends them back when columns are selected. `escapeHtml` in `static/js/core.js` escapes `& < > " '`, and the page passes column names and server strings through `escapeHtml` before writing them with `innerHTML`. `tests/unit/test_limits.py` checks the file name, and `tests/integration/test_browser_advanced.py` loads the page in Chromium and checks for uncaught errors.

## Downloads

`routes/assets.py` serves generated files from the session's output directory. The requested path is resolved with `Path.resolve()` and compared with the resolved base directory through `relative_to`, so a path outside the directory returns 404. Only regular files are served, and the download name passes through `secure_filename`.

## Sessions and generated files

Each browser session has a cookie named `digiterra_session` (`core/state.py`) whose value is 32 hex characters issued by the server. `core/flask_app.py` replaces a cookie value of any other form, so a crafted value cannot point to another session's storage or output directory. The cookie is `HttpOnly` and `SameSite=Lax`, and is `Secure` when the request is HTTPS or `DIGITERRA_COOKIE_SECURE` is set.

Generated files are written to a subdirectory per session. `config.set_session_scope` in `python_scripts/config.py` sets a context variable that the request and the training thread both read, so one session's `predictions.csv` does not overwrite another session's file.

The desktop profile keeps session state in process memory, and the server profile writes session state to disk (`core/session_store.py`). `core/state.py` limits the store to `DIGITERRA_MAX_SESSIONS` entries (default 32), protects the store with a lock, and keeps a byte total, described under Session memory. Rate limits and part of the run coordination are in process memory, so waitress runs as one process.

`config.sweep_stale_outputs` deletes session output directories and leftover upload files older than `DIGITERRA_STALE_SESSION_HOURS` (default 24; 0 turns the sweep off). A directory is marked as in use when a path is built from the directory, and a session with a run in progress is skipped regardless of age, so a run longer than the age limit keeps its output. The sweep runs on a timer started in `core/flask_app.py` and when a new session cookie is issued.

The sweep and memory eviction do not delete the session record that the server profile writes to disk, so a browser that returns with its cookie reads its data again. An operator deletes old records from the `sessions` folder of the application data directory.

## Progress streams

`GET /progress/<id>` in `routes/main.py` returns 404 for an id with no tracker and for an id that another browser session started, because each tracker records the session cookie that created the tracker. At most 256 trackers exist at once (`MAX_TRACKED_SESSIONS` in `python_scripts/preprocessing/progress_tracker.py`).

An open stream uses a worker thread. The Dockerfile runs waitress with one process and `--threads=8`, which keeps session state in one process and still answers other requests while a stream is open. One thread blocks other requests. `scripts/check_stream_starvation.py` measures both: in the record of 2026-12-21, an unrelated request had no answer within ten seconds with one thread and was answered in under 0.01 s with eight threads. A stream closes without an error after `DIGITERRA_PROGRESS_TIMEOUT_SECONDS` (900), and the browser's EventSource reconnects, so a longer run still returns its result.

Streams take a slot from `core/jobs.py`, one per training id and at most `DIGITERRA_MAX_CONCURRENT_STREAMS` (default 4, half the thread pool) per process. A request over either limit returns 429. The slot is released when the generator ends or the response closes, so a client that stops reading does not keep the slot. `tests/unit/test_capacity.py` opens two streams under a limit of two and checks that a third stream and a duplicate are refused, that an unrelated request is answered, and that closing a stream frees its slot.

## Training request limits

`validate_training_request` in `python_scripts/app_model_training.py` runs in the request handler before `routes/modeling.py` starts a thread, so a malformed or out-of-range request is refused after a JSON parse. The function checks the required fields, that the model is in the registry, and the ranges in `core/constants.py`:

- `testSize` from `DIGITERRA_MIN_TEST_SIZE` to `DIGITERRA_MAX_TEST_SIZE` (0.05 to 0.90)
- cross-validation folds from 2 to `DIGITERRA_MAX_CV_FOLDS` (20)
- search folds from 2 to `DIGITERRA_MAX_SEARCH_CV_FOLDS` (10)
- search iterations from 1 to `DIGITERRA_MAX_SEARCH_ITERATIONS` (100)

A value outside its range returns 400.

`core/jobs.py` allows one run per browser session and `DIGITERRA_MAX_CONCURRENT_TRAINING` (default 2) runs per process. A request over either limit returns 429 and starts no thread. Hyperparameter searches, feature-selection forests, and the finalist evaluation request `job_n_jobs()` cores, which is `DIGITERRA_JOB_CORES` when set and otherwise `cpu_count // DIGITERRA_MAX_CONCURRENT_TRAINING`, so concurrent runs together request no more cores than the host has. Estimators with an `n_jobs` field on the form use the form's value.

Data checks run before the model is fit (`python_scripts/preprocessing/guardrails.py`), and a blocking finding stops the run. The override (`allowUnsafe`) requires the server setting `DIGITERRA_ALLOW_UNSAFE_OVERRIDE`, which is off by default and on in the desktop launcher. `validate_training_request` refuses an override request when the setting is off, and when `allowUnsafeReason` is shorter than 10 characters. The override control appears on the page only when the setting is on. A run trained past a blocking finding records `status: "less valid for conclusion making"` and the reason in the result, the manifest, and the model card, and the card's title includes the same label.

## Session memory

`core/state.py` keeps at most `DIGITERRA_MAX_SESSIONS` (32) sessions. For each session the store records the `memory_usage(deep=True)` size of the table and the serialized size of the fitted objects, measured from the skops output after each run, with a counting joblib dump when skops cannot write the object. An upload is accepted only when the total across sessions stays within `DIGITERRA_MAX_TOTAL_FRAME_MB` (default 1024; 0 turns the limit off, as the desktop launcher does).

The total is checked twice. Before parsing, the check uses the decoded size from the file (`core.helpers.estimate_decoded_bytes`): the file size for CSV, the sum of the unzipped member sizes for Excel, and the sum of row-group byte sizes for Parquet. After parsing, the check uses the measured table. Idle sessions are evicted oldest first. When only sessions with runs in progress remain, the upload is refused with 429. Eviction by session count also skips sessions with a run in progress.

After a run, `admit_model` adds the measured size of the fitted objects to the size of the training table, evicts idle sessions, and raises when the pair does not fit or the size cannot be measured. The fitted objects are then discarded, and the result states that prediction is not available for that run.

This budget counts tables and fitted objects, not temporary memory used during a parse or a fit, and training runs in the web process. Two runs that use their full core allowance with large intermediate arrays can exceed the budget. The container memory limit is the outer limit until training also runs in the isolated worker (see Open items).

## Compressed inputs

An Excel or Parquet file can decompress to many times its size on disk, so a request-size limit does not bound the parsed size. Before openpyxl opens a workbook, `core/helpers.py` reads the zip directory and refuses a workbook with more than 10,000 members, a member over 1 MB with a compression ratio over 200, or a total unzipped size over eight times `DIGITERRA_MAX_FRAME_MB`. Before a Parquet file is decoded, the row-group byte sizes in the footer are summed and compared with the same limit. A Parquet file within the limit is read in batches of at most 65,536 rows up to the row limit, so a single large row group is not decoded at once.

`tests/unit/test_formats.py` builds a workbook under 1 MB on disk that contains a 40 MB comment, and a Parquet file that decodes to 9.6 MB. The test measures with tracemalloc that the workbook is refused below 8 MB of peak allocation and the Parquet file below 2 MB.

## Run queue

Without a queue, a run that arrives when all slots are full is refused with 429. With `DIGITERRA_QUEUE` on, `core/queue.py` stores the request in a SQLite database in the application support directory. SQLite claims a job in one atomic statement, and the database outlasts a restart of the process. A deployment on several machines would need a database server in place of the file.

A queued job stores the request, not the data. The table stays in the session store, where a worker in another process can read the table. When the slots are full, `POST /process` returns 202 with `status: queued` and the queue position. `GET /queue/<id>` returns the run's state and answers only the session that started the run. When a slot is free, the oldest waiting run starts. A job whose worker stopped without finishing returns to the queue after `DIGITERRA_QUEUE_STALE_SECONDS` (7200), so a restart does not lose the job. `DIGITERRA_MAX_QUEUE_DEPTH` (50) limits the number of waiting runs.

`tests/unit/test_queue.py` has eight threads claim one job and requires exactly one to succeed, stops and restarts the queue in a separate interpreter, and calls the route to check that a full slot produces a queued run.

## Session storage

`core/session_store.py` has two backends. `memory`, the desktop default, is a dictionary in the process. `disk`, the server default, writes one directory per session in the application support directory: the table as Parquet, the fitted objects in the artifact format, and other values as JSON. Each file is written to a temporary name and renamed into place, so a reader sees either the old or the new version. The request layer refuses a session id that is not 32 lowercase hex characters. The disk backend accepts hexadecimal characters, hyphens, and underscores in an id. `DIGITERRA_SESSION_BACKEND` overrides the profile's choice.

Callers use the same mapping with either backend. The mapping records changes, and `core.state.flush` writes the changes at the end of a request and at the end of a run rather than after each key, which would rewrite the Parquet file for a small change. `tests/unit/test_session_store.py` starts a second interpreter and reads a session that the first interpreter wrote.

## Isolated parsing

A memory budget checked inside one process cannot stop that process from allocating, because the memory is already in use when the measurement happens. `core/worker.py` runs a step in a child process started with the spawn method, under an `RLIMIT_AS` memory limit and a time limit. The two processes exchange data through a file, because a pipe can deadlock when the result is larger than the pipe buffer. An allocation over the limit raises `MemoryError` in the child or ends the child, and the parent returns a refusal with its own memory unchanged.

`RLIMIT_AS` counts address space, not resident memory. A Python child process uses about 512 MB of address space for the interpreter, NumPy, pandas, and scikit-learn before reading a small CSV, as measured on Linux. The parsing limit is therefore `DIGITERRA_WORKER_BASE_MB` (768) plus four times `DIGITERRA_MAX_FRAME_MB`, or plus `DIGITERRA_WORKER_MEMORY_MB` when the frame limit is 0, with a time limit of `DIGITERRA_PARSE_TIMEOUT_SECONDS`.

Upload parsing runs in the child process under the server profile, or as `DIGITERRA_ISOLATE_WORK` sets. The desktop profile parses in the main process. Training runs in the main process in both profiles.

### Platforms

Linux and the BSDs enforce `RLIMIT_AS`. macOS does not: on macOS `RLIMIT_AS` is another name for `RLIMIT_RSS`, which the Darwin kernel does not enforce. On macOS 26 (Darwin 25.6, arm64), `setrlimit` returned `EINVAL` for values below about 512 GiB, and larger values have no effect. Windows has no `resource` module.

The server profile therefore requires Linux or a BSD. On any other platform, `run_isolated` in `core/worker.py` raises `WorkerLimitUnavailable` before starting a child process, and the message names the platform and the reason. A server-profile upload on macOS returns a 500 that says the installation cannot parse uploads within a memory limit. The parent checks the platform before starting a child, and the child checks again before parsing. A step that requests a limit of zero runs without a limit.

The desktop profile does not use the child process, so the platform check does not apply to `desktop_app.py`.

`tests/unit/test_worker.py` checks the result on each platform. Where the limit is enforced, a 4 GB allocation under a 768 MB limit stops the child, the parent continues, and the next step runs. Where the limit cannot be set, the same call is refused before a child starts. One test starts a child that requests the real limit and reports whether the kernel applied the limit, so the platform list in the code is checked against the kernel. Another test simulates an unenforced limit on any platform and checks that no child is started. CI runs on `ubuntu-latest`, `macos-latest`, and `windows-latest`.

## Run records and model bundles

Each run writes `manifest.json`, `model_card.json`, and `model_card.html` into the session directory (`python_scripts/reporting/bundle.py`). The HTML card escapes all values and contains no script. `GET /export-bundle` zips these files with the fitted objects, written by skops as `model.skops`, and records the SHA-256 of `model.skops` in the manifest.

The signature can be checked only after the model file is read, so the zip is checked first. `core.helpers.preflight_zip` reads the central directory and refuses more than 32 members, any file name outside the eight that a bundle may contain, a member over `DIGITERRA_MAX_BUNDLE_MEMBER_MB` (512), a total over `DIGITERRA_MAX_BUNDLE_TOTAL_MB` (1024), or a compression ratio over 200. The central directory can be falsified, so `read_zip_member_bounded` stops reading each member at the same limit. The manifest is read the same way with a 4 MB limit. The workbook reader uses the same preflight.

`python_scripts/reporting/artifact.py` writes the fitted objects with skops, which stores objects as data with their type names and rebuilds only allowed types. The allowed types are those in the scikit-learn, NumPy, SciPy, and pandas packages, together with the eleven DiGiTerra names in `OWN_TRUSTED_TYPES`. The names are `apply_group_map`, which a fitted preprocessor references, the RadiusNeighbors fallback estimator, the polynomial regression estimator, the Birch centroid record, the log target transform, the records of the novelty score and the prediction interval, and the four models of the optional boosting add-on. A file that names any other type is refused before any object is built, and the message names the type. `NEIGHBOR_TRUSTED_TYPES` adds the ball tree and three distance types of scikit-learn. A K-Nearest or Radius Neighbors model with Algorithm `ball_tree`, the metric `manhattan` or `chebyshev`, or `p` other than 2 contains these types. Before 2026-12-24 such a model was exported as a file that each installation refused. The export now also refuses to write a file with a type outside the list. The optional network models and TabICL (`docs/NEURAL_NETWORKS.md`) add the six names in `NN_TRUSTED_TYPES`. A network is written as its settings and its weights in NumPy arrays, so the file names no PyTorch type. After the file is read, the arrays are compared with the network that the settings describe, and a file whose arrays do not match is refused. A TabICL model is written as its settings, its training rows in NumPy arrays, and the name and SHA-256 of the weights file. The pretrained weights are not in the model file. A TabICL run is the one step of DiGiTerra that downloads a file: the weights file of the task, from `huggingface.co`, at a fixed revision of the repository `jingang/TabICL`. DiGiTerra computes the SHA-256 of the weights file before each first read in a process and does not read a file with another hash. The tabicl package then reads the file with `torch.load(weights_only=True)`, which builds tensors and no other object. `DIGITERRA_TABICL_DOWNLOAD=0` stops the download, and `DIGITERRA_TABICL_WEIGHTS` names a folder with the two files.

`scripts/check_artifact_roundtrip.py` trains each registered estimator, writes and reads the fitted objects, and compares the predictions, or the labels for clustering models without `predict`. Each row of the record names the dataset and its SHA-256, the seed, the estimator class, the SHA-256 of the artifact, and the first eight predictions before and after the round trip at full precision, compared for equality. `docs/artifact_roundtrip_2026-12-23.json` records 69 of 69 estimators with equal predictions. skops cannot write a fitted `Birch` model, so a Birch run is written as `BirchCentroids` (`python_scripts/reporting/birch_centroids.py`), which contains the arrays that `Birch.predict` uses and predicts the same labels.

Older bundles contain a joblib pickle, and loading a pickle runs code from the file. These bundles are refused unless `DIGITERRA_ALLOW_LEGACY_PICKLE` is set, and the message gives the reason.

`POST /import-bundle` loads a bundle's fitted objects into the session for `/predict`. A hash in the manifest does not show who wrote the file, so each exported artifact is also signed with HMAC-SHA256 under the installation's key. The key is `DIGITERRA_BUNDLE_KEY` when set, otherwise `bundle_signing.key`, which is generated once (32 random bytes, owner-only permissions) in the application support directory. Import checks the signature before any object is built and refuses a bundle that is unsigned, altered, or signed by another installation, with both key ids in the message.

From bundle format 3 (2026-12-18), a second HMAC covers `manifest.json` in canonical form (sorted keys, without the record signature), so an edit to the seed, data hash, metrics, or versions is refused. Format 2 signed only the fitted objects, and the web import refuses format 2 bundles. The manifest has a `members` entry with the SHA-256 hash of each other file in the zip: `model.skops`, `model_card.html`, and each added file such as `visualizations.pdf`. The manifest is signed, so the signature covers these files. `model_card.json` is a copy of the manifest and is compared with the manifest. Import and `POST /inspect-bundle` refuse a zip with a file that is not in the list, a listed file that is not in the zip, or a file whose hash differs. A bundle of version 0.3.0 or earlier has no `members` entry. For such a bundle only the hash of the model is compared, and the summary states that the signature does not cover `model_card.html`. `scripts/score_bundle.py --trust-unsigned` skips the comparison together with the signature check. Installations that set the same `DIGITERRA_BUNDLE_KEY` can exchange bundles.

The import route returns 403 unless `DIGITERRA_ALLOW_BUNDLE_IMPORT` is set. The desktop launcher sets it, and the container and Helm defaults do not. `tests/unit/test_bundle.py` exports a bundle under one key and checks that import is refused under another key and with the signature removed. `scripts/score_bundle.py` checks the same signature and has `--trust-unsigned` for a file whose origin the operator has confirmed separately. `scripts/rerun_bundle.py` reads only the manifest and loads no fitted objects.

### A bundle from another installation

The key of an installation is a secret, so a second installation cannot check the signature of the first. With `DIGITERRA_ALLOW_OTHER_BUNDLES` set, `POST /import-bundle` reads a bundle of another installation when the request has `accept_other=1`. The desktop launcher sets the variable. The container and Helm defaults do not, so a server that accepts bundles keeps the rule of one shared key. The page sends `accept_other=1` after a click on Open This Model.

`POST /inspect-bundle` answers with the summary of the run record. The route checks the zip directory against the limits above and reads `manifest.json` as JSON. The route computes the SHA-256 hash of each other file and compares the hashes with the manifest. The route does not parse `model.skops`. The page writes each value of the record as text.

The summary states that this installation wrote a file only when the record names the key of this installation and the record signature verifies. A record that names the key and fails the signature is reported as changed, and the page shows no button to open the file.

#### The sender signature

A second installation cannot check a signature made with the secret key of the first. A shared file therefore also contains a sender block: an Ed25519 public key, a name, and a signature of the run record (`python_scripts/reporting/sender_identity.py`, with the `cryptography` package). The record contains the SHA-256 hash of each file in the zip, so the signature covers these files. The private key is `sender_identity.key` in the application support folder, with owner-only permissions. The sender code is 20 hexadecimal characters of the SHA-256 hash of the public key.

The check reports one of these states in the summary of a file:

- `trusted`: the signature verifies, and the key is on the trusted list of this installation (`trusted_senders.json`). The summary states the name from the list.
- `unknown`: the signature verifies, and the key is not on the list. The record and each file in the `members` list are unchanged since the file was signed. The name in the file is not checked.
- `own`: the signature verifies with the key of this installation.
- `invalid`: the file has a sender block, and the signature does not verify. `POST /import-bundle` refuses the file.
- `none`: the file has no sender block. A Model ZIP and a file of version 0.3.0 have none.
- `unavailable`: the `cryptography` package is not installed. A file is then written with no sender block.

`POST /trust-sender` adds the key of an uploaded file to the list after the signature verifies. The recipient is expected to compare the sender code with the sender by phone or in person first. The route cannot check that step.

Limits of the check:

- The signature does not make the load safer. The allowed-types list and the check of the index arrays protect the load, for each state.
- A file with the state `unknown` or `none` still opens after the person clicks Open This Model. A person who removes the sender block can change the file, and the summary then reports `none`, not `invalid`.
- The check does not show who has a key. A person who trusts a key without the comparison of the codes can trust the wrong sender.
- The private key and the trusted list belong to the installation, not to a session. On a server, each user shares the two files, and the routes for the list answer only where `DIGITERRA_ALLOW_OTHER_BUNDLES` is set.

A bundle of another installation is read under these rules:

- The format is `digiterra-bundle/3` and the model file is `model.skops`. A bundle with `model.joblib` is refused, also where `DIGITERRA_ALLOW_LEGACY_PICKLE` is set.
- The manifest states the SHA-256 of `model.skops`, and the file matches it. The hash detects a damaged file. The hash does not detect a change by a person who also changes the manifest.
- A bundle that names the key of this installation and fails its signature is refused, with or without `accept_other`.
- The type allowlist applies as for each bundle.

None of these checks identifies the writer of the file. A model with altered coefficients and matching hashes loads and predicts.

### Index arrays of a loaded model

The allowlist decides which types are built. The compiled prediction code of scikit-learn then follows index arrays inside those objects without a bounds check. A decision tree whose child index is outside its node array passed the allowlist and ended the process with SIGSEGV at prediction. `python_scripts.reporting.artifact.check_structure` runs after each load of `model.skops`, for a bundle of this installation too, and refuses:

- a decision tree with a child index at or below its parent or outside the node array, or a node with one child (single trees, forests, boosting models, and the novelty detector);
- a decision tree whose feature count differs from the feature count of its estimator, whose estimator has more features than its ensemble, or whose feature index is outside that count;
- a histogram gradient boosting tree with a child index outside its node array, a feature index outside the features of the model, or a category split outside the category table of its predictor;
- a KD tree or ball tree whose row index or node range is outside its rows, whose node that is not a leaf has no children in the node array, or whose distance weights do not have the width of its rows;
- a neighbor model whose stored rows do not have the width of its features;
- a support vector model whose vector counts, coefficient array, intercepts, vector index, probability arrays, or classes disagree, whose arrays are sparse, or whose kind (`_impl`) is not the kind of its class. A regressor and the one-class model have two vector counts, as a fit gives;
- a gradient boosting model whose table of trees has more or fewer columns than the model has outputs, or whose first estimate has another class count;
- a histogram gradient boosting tree with no node;
- a k-means model whose centers do not have the width of its features;
- a sparse matrix whose index arrays point outside the matrix.

The feature count of a tree is a value of the file. The limit for a feature index is therefore the feature count of the estimator, which scikit-learn compares with the width of the table in Python before the compiled code runs.

A second audit of 2026-12-24 built four more kinds of file that passed the check and ended the process: the gradient boosting table (a write outside its memory), the vector counts and the kind of a support vector model, an empty histogram tree, and a negative thread count of a k-means model. The check now refuses the first three. The check replaces the thread count of a k-means model with the count of this computer.

The optional network models store settings and NumPy arrays. `check_stored_state` builds the network from the settings in Python and refuses arrays whose shapes do not fit.

The check is a list of known cases and is not a proof. It does not cover a compiled structure outside this list.

### Class of the model and scores of the record

The run record states the class of the model in the file (`artifact.estimator`). `load_bundle` compares that class with the class of the model that it read and refuses a file when the two differ. A record written before 2026-12-24 has `model.estimator` alone, and the comparison is not possible for a hyperparameter search or a Birch model of such a record.

A person who edits a file of another installation can also edit the record, its hashes, and its scores. Only a verified sender signature covers the record. The summary page therefore states that the scores are the claim of the file when the sender is not verified.

### Trial prediction in a separate process

A bundle of another installation has no signature that this installation can check. Before `POST /import-bundle` loads such a bundle, `python_scripts/reporting/trial.py` starts a child process (`core/worker.py`, spawn method, time limit `DIGITERRA_TRIAL_TIMEOUT_SECONDS`, 120 seconds). The child reads the model through the allowlist, runs the index check, and calls `transform`, `predict`, `predict_proba`, `decision_function`, and `score_samples` of each fitted object on 256 test rows. A child that ends with no result, or that runs past the limit, is a refusal of the file, and the application does not load the model.

Limits of the trial:

- The trial finds a fault that its test rows reach. A fault that only other rows reach is not found, and such a file can still end the process at a later prediction.
- Later predictions run in the application process, not in a child.
- The child has no memory limit, because macOS does not apply one.
- A bundle of this installation has a verified signature and has no trial.
- `DIGITERRA_TRIAL_PREDICTION=0` turns the trial off.
- The trial ran in the built applications for Windows and macOS on 2026-12-24.
- A memory error in the trial is a refusal. A model that needs less memory than the computer has for the test rows passes this check.
- The sizes that the inner zip of `model.skops` states are summed before the arrays are read. A sum above `DIGITERRA_MAX_BUNDLE_MEMBER_MB` (512) is a refusal. DiGiTerra writes the arrays without compression. An array that the description of the objects names in several places counts once for each place, and the arrays inside a sparse matrix count at the sizes that its zip states.
- No memory limit is set on the trial process or on the application, because Windows and macOS do not apply the limit that Linux applies. A file that passes the size sum and the trial can still take memory in a way that neither check reaches.
- `record_problem` in `python_scripts/reporting/bundle.py` checks the kind of each part of the run record before the session takes the model. A refused file leaves the model and the result files of the session unchanged.
- `tests/unit/test_shared_model.py` builds malformed objects of each kind in the list.

### What a bundle states about the training data

A bundle contains the name of the training file, its row and column counts, its SHA-256, the names of the feature and target columns, the range of each number column and the values of each category column (up to 30 values), the mean and scale of each feature in the scaler, the scores, the data check messages, the request, the package versions, and the operating system. A bundle of a run with a joined file also contains the name, size, row and column counts, and SHA-256 of the second file, the names of the matching and added columns, and the row counts of the join. A bundle of a run with past-value columns contains the names of the time and site columns. The request contains the names of the columns that the split and the scores by group use. The Share This Model dialog builds its list from the run record (`bundle.share_reveals`) and adds a line for each of these items. The Model ZIP also contains the results workbook and the graphics PDF. A shared file (`GET /export-bundle?share=1`) contains neither unless `plots=1` asks for the PDF.

Some estimators keep training rows. A check of 2026-12-23 trained the registered models on the example tables and searched each fitted artifact for rows of the scaled training table. Ten models kept rows: K-Nearest and Radius Neighbors (353 of 442 rows, each training row), the K-Nearest classifier (120 of 150), SVM (31 of 442), NuSVR (208 of 442), SVC (46 of 150), NuSVC (86 of 150), DBSCAN (61 of 150), HDBSCAN (120 of 150), and Affinity Propagation (8 of 150). The count that `artifact.training_rows_held` reported was equal to the count that the search found for each of the ten. The search found no row in 57 other models. A Birch artifact kept 2 of 150 rows, as the centers of subclusters with one member, and `training_rows_held` does not report these. The check did not train Gradient Boosting regression, because the settings of `scripts/check_artifact_roundtrip.py` at release 0.3.0 were outside the allowed range for that estimator. `artifact.training_rows_held` reports the count for estimators with `_fit_X`, `support_vectors_`, `X_fit_`, `X_train_`, or `_raw_data`, and for DBSCAN and Affinity Propagation. The Share This Model dialog and the summary of the file state the count.

The signature and the type allowlist are separate checks. The signature refuses a bundle from an unknown installation, and the allowlist refuses a file, signed or not, that names a type outside the allowed list.

## Error responses

`core/errors.py` registers handlers so that `ApiError`, `RequestEntityTooLarge`, other `HTTPException` types, and unhandled exceptions return a JSON body with an `error` string. A 404 for a page request returns the HTML error page. Stack traces go to the log, not to the response.

## Desktop wrapper

`core/desktop.py` exposes `save_file` to page scripts through the pywebview `js_api`. The method resolves the requested name under the output directory and refuses a path outside that directory.

`core/one_window.py` keeps the application to one window for each user. The open copy locks a file in the application support folder and listens on a free port of 127.0.0.1. A later start sends a random token from a file that only the user can read, and the open copy then shows its window. The listener has no other function, reads at most 8 KB, and gives no answer without the token.

## Container

`deploy/docker/Dockerfile` builds from `python:3.11-slim`, creates an `app` user, and switches to that user before `CMD`. waitress listens on `0.0.0.0:5000` with one process. The image is Linux, which enforces `RLIMIT_AS`. The application refuses to run the server profile directly on a macOS host.

The image and the Helm chart set `DIGITERRA_PROFILE=server`. Before 0.1.1 neither set the profile, so a container started in the desktop profile with no sign-in, CSRF token, or rate limit. In the server profile with no identity source, all requests except `/health` and static files return 401. The Helm probes use `/health`. Secrets reach the pod from the Kubernetes Secret named in `existingSecret`.

A reverse proxy in front of the container is recommended. Under gunicorn with the threaded worker, eight connections that did not finish their headers stopped every other request, `/health` included, in the test of 2026-12-21. The web server is now waitress, which reads a request in its input loop and gives a thread only to a complete request. In the same test under waitress with the Dockerfile settings, `/health` answered in 0.002 s with 8, 50, and 150 such connections open, and a model run with its progress stream finished. A slow connection still counts toward `--connection-limit` (1000): with the waitress default of 100, `/health` had no answer once 150 slow connections were open. A proxy that reads the whole request before passing the request on, with time limits for the header and the body, removes this remaining exposure. nginx does so by default (`proxy_request_buffering on`, `client_header_timeout`, `client_body_timeout`).

## Response headers

`core/security.py` adds Content-Security-Policy, X-Content-Type-Options `nosniff`, X-Frame-Options `SAMEORIGIN`, Referrer-Policy `same-origin`, and a Permissions-Policy that turns off camera, microphone, and location. The policy allows scripts, styles, connections, and frames from the app's own origin only. `script-src` allows `'unsafe-inline'`, because `templates/index.html` has inline scripts and `onclick` attributes.

### Models of the optional boosting add-on

LightGBM and CatBoost each have a model file format and a reader for the format in compiled code. LightGBM through 4.7.0 has the advisory GHSA-fhjh-xqqj-cjf5 (CVE-2026-92786, no fixed version on 2026-12-23): a crafted text model writes outside its memory during a SHAP prediction. A model file in DiGiTerra can come from another person, so DiGiTerra does not store the model of either library.

Each fit runs in a worker process (`python_scripts/models/addon_fit_worker.py`), which reads the table of the run from a temporary folder, writes the text or JSON export of the trained model, and exits. Neither library is imported into the DiGiTerra process. On macOS, LightGBM, scikit-learn, and PyTorch each load an OpenMP library, and a LightGBM fit in a process that had trained a network ended the process. A worker that ends without a result is started once more, and a second loss is reported as an error of the run while the application continues. The worker ends and removes the temporary folder when the run is stopped or the DiGiTerra process ends. After the fit, `python_scripts/models/addon_boosting.py` copies the trees into NumPy arrays (split feature, threshold, child index, leaf value, and the rule for a blank) inside a DiGiTerra class. Predictions are computed from the arrays with NumPy. The fit compares the predictions from the arrays with the predictions of the library on the training rows and stops the run when the largest difference is above 1e-9 times (1 + the largest absolute prediction). `model.skops` names one of four DiGiTerra classes and arrays of numbers, and no type of LightGBM or CatBoost is on the list of allowed types. A model file of an add-on model opens on an installation without the add-on.

`check_structure` calls `tree_problem` of the loaded object, which refuses a missing array, an array of another length, a feature index outside the features, a child index that points backward or outside the node array, a leaf index outside the leaf values, a CatBoost tree deeper than 16 or with a leaf count other than 2 to the power of the depth, and a value that is not finite. The same check runs before each prediction. `tests/unit/test_addon_boosting.py` builds one malformed object of each kind. The training call into LightGBM and CatBoost reads only the table of the run.

## Dependency monitoring

CI runs `pip-audit -r requirements.txt` on each pull request that changes `requirements.txt`, and by hand before a release (`requirements/boost.txt` is not audited there, and the LightGBM advisory above has no fixed version), and `.github/dependabot.yml` opens weekly update pull requests for pip, npm, GitHub Actions, and the Docker base image.

## Open items

- An account system with its own sessions, so identity belongs to a person rather than a browser and does not depend on a proxy.
- Rate-limit buckets in the session store, so the limit is the same with more than one worker.
- Load tests of the worker and the run queue under the server profile: memory and time limits, and a run that waits when the slots are full.
- Training in the isolated worker, which requires moving the fitted objects between processes through the artifact format and the session store.
- A separate worker process for the queue, so a waiting run starts without waiting for a request to find the free slot.
- HTTPS and a reverse proxy for any network deployment.
- Inline scripts and `onclick` attributes moved into the JavaScript files, so the Content-Security-Policy can drop `'unsafe-inline'`.
