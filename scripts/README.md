# Scripts

Maintainer scripts that the application does not import. Each one runs from the project root, and the
usage line is in the docstring at the top of the file.

| Script | Purpose |
| --- | --- |
| `adversarial_check.py` | Replays every probe of the adversarial review of 2026-09-24 against the routes, the pipeline and the two pages, and prints one line per probe. |
| `artifact_type_census.py` | Trains every registered estimator and writes `python_scripts/reporting/artifact_allowlist.txt`, the types a bundle may build. |
| `build-js-bundle.cjs` | Concatenates the files under `static/js/` into `static/js/app.bundle.js` (`npm --prefix scripts/frontend run build`). |
| `check_artifact_roundtrip.py` | Writes and reads every estimator through the bundle format and compares predictions before and after. |
| `check_language.py` | Checks the repository text against the two writing standards that CI enforces. |
| `check_requirements.py` | Imports each package in `requirements.txt` and reports the ones that fail. |
| `check_stream_starvation.py` | Measures whether an open progress stream blocks other requests under waitress. |
| `compare_roundtrip_records.py` | Compares two round-trip records, for example from Linux and from macOS, and marks tree models that differ by processor type. |
| `compare_trainer_defaults.py` | Compares the estimator each trainer builds from an empty form with the scikit-learn defaults. |
| `make_app_icon.py` | Draws the application icon from the axe logo and the contour map of the banner, for every system. |
| `make_doc_banner.py` | Draws the contour banner of the Documentation view. |
| `make_doc_diagram.py` | Writes the run-flow diagram of the Documentation view as an inline SVG. |
| `rerun_bundle.py` | Checks a data file's hash against a bundle, replays the recorded request, and compares the metrics. |
| `score_bundle.py` | Scores new rows with a bundle without the web app. |
| `train_every_model.py` | Trains every registered estimator through the function the `/process` route calls. `--workers` sets the number of parallel processes; each process holds a full copy of the scientific stack, so a value of 1 or 2 is recommended on a laptop. |
