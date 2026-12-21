# Verification and run records

## Verification

| Check | Command | Record | Result |
| --- | --- | --- | --- |
| All registered estimators train from an empty hyperparameter form, through the function that the `/process` route calls | `python scripts/train_every_model.py --workers 2` | `docs/every_model_sweep_2026-09-25c.json` | 69 of 69 trained (Linux, scikit-learn 1.9.0) |
| Bundle round trip: predictions for the first eight rows before and after writing and reading the bundle | `python scripts/check_artifact_roundtrip.py` | `docs/artifact_roundtrip_2026-09-25c.json` | 69 of 69 equal, Birch through its centroid artifact |
| Black-box comparison of DiGiTerra, Orange, RapidMiner AI Studio, and R on fixed splits, with a scikit-learn script as the arbiter | `docs/differential_test_E1/README.md` | `docs/differential_test_E1/RESULT_2026-09-25.txt` | Results for ordinary least squares, k-nearest neighbors, and logistic regression are in the paper |
| Probes for crafted artifacts, path traversal, foreign sessions, formula cells, markup in CSV headers, cleared fields, a model-change race, tooltip keyboard handling, and figures in a 720 px window | `python scripts/adversarial_check.py` | `docs/adversarial_check_2026-09-25b.json` (commit b0589ff) | 10 of 10 passed |
| Values typed into Advanced-mode controls are sent in the training request | `pytest tests/integration/test_browser_advanced.py` | test output | Skips when Playwright or Chromium is absent |

The sweep and round-trip records with earlier dates are kept for comparison. `scripts/compare_roundtrip_records.py` compares a new round-trip record with a stored one. The differential test covers three estimators on two datasets. `CHANGELOG.md` lists the defects that these checks found and the fixes.

## Run records and bundles

Every training run writes `manifest.json` and `model_card.html` into the session's output
directory: the SHA-256 of the uploaded file, the request, seed, estimator and parameters,
preprocessing and split, metrics, the baseline comparison, data-check findings, and package
versions. The result page links the model card and `GET /export-bundle`, a zip of the record
with the fitted objects. `scripts/score_bundle.py BUNDLE.zip NEW_ROWS.csv` scores a file from
a bundle without the web app and writes the same columns as the web app, novelty and range included; `scripts/rerun_bundle.py BUNDLE.zip DATA.csv` checks the data
hash, replays the recorded request, and reports whether the metrics reproduce at the precision the run recorded them (the decimal setting, 3 decimal places by default). Loading a
bundle builds fitted objects from a file, so the artifact is written in a format that
stores them as data with their types named and refuses to build a type outside the scikit-learn, NumPy and SciPy types that skops trusts by default and an
exact allowlist of further types (`python_scripts/reporting/artifact_allowlist.txt`, written by
`scripts/artifact_type_census.py` from every registered estimator), and every bundle is signed under the installation's key as well: import refuses
one that is unsigned, altered (the fitted objects or the run record in `manifest.json`), or signed elsewhere, and installations that share
`DIGITERRA_BUNDLE_KEY` can exchange bundles. `scripts/check_artifact_roundtrip.py` trains
every registered estimator and compares its predictions before and after the round trip;
`docs/artifact_roundtrip_2026-09-25c.json` is the record. The in-app
import (`POST /import-bundle`) is on in the desktop build and off in the container unless
`DIGITERRA_ALLOW_BUNDLE_IMPORT` is set.

Loading a bundle does not refit the model. Agreement of predictions before and after the round trip
was checked in the environments that the round-trip records name. The recorded reruns that agreed used matching data, package versions, seeds, and processor types. Tree models grown to full depth (random
forest, extra trees, bagging) can resolve exact ties between splits differently on
x86_64 and arm64, because the Apple silicon build of scikit-learn fuses multiplies and
adds, so a retrained RF, ExtraTrees or Bagging model can differ between an Intel machine
and an Apple silicon Mac with the same data, seed and package versions
(`docs/tree_platform_difference_2026-09-25`). The manifest records the operating system
and processor type, `scripts/rerun_bundle.py` prints a note when either differs, and
`scripts/compare_roundtrip_records.py` compares two round-trip records and marks tree
models that differ between processor types. The reproducibility standard is conformance
to the official scikit-learn on the machine that runs DiGiTerra. A run is expected to match
scikit-learn called directly on that machine with the same versions,
data, and seed. `tests/unit/test_sklearn_conformance.py` checks this for the tree models.
DiGiTerra installs the unmodified scikit-learn release and does not rebuild it to make
two processor types agree.
