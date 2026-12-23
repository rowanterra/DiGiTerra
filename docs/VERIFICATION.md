# Verification and run records

## Verification

| Check | Command | Record | Result |
| --- | --- | --- | --- |
| Each registered estimator trains from an empty hyperparameter form through the function that the `/process` route calls | `python scripts/train_every_model.py --workers 2` | `docs/every_model_sweep_2026-12-23.json` | 69 of 69 trained (Linux, scikit-learn 1.9.0, files of version 0.3.0) |
| Bundle round trip: predictions for the first eight rows before and after writing and reading the bundle, or the fitted labels for the five clustering models with no prediction method | `python scripts/check_artifact_roundtrip.py` | `docs/artifact_roundtrip_2026-12-23.json` | 69 of 69 equal, Birch through its centroid artifact (Linux, scikit-learn 1.9.0, with the script as corrected on 2026-12-23) |
| Black-box comparison of DiGiTerra, Orange, RapidMiner AI Studio, and R on fixed splits, with a scikit-learn script as the reference | `docs/differential_test_E1/README.md` | `docs/differential_test_E1/RESULT_2026-09-25.txt` | Results for ordinary least squares, k-nearest neighbors, and logistic regression are in the paper |
| Probes for crafted artifacts, path traversal, foreign sessions, formula cells, markup in CSV headers, cleared fields, a model-change race, tooltip keyboard handling, and figures in a 720 px window | `python scripts/adversarial_check.py` | `docs/adversarial_check_2026-09-25b.json` (commit b0589ff) | 10 of 10 passed |
| Values typed into Advanced-mode controls are sent in the training request | `pytest tests/integration/test_browser_advanced.py` | test output | Skips when Playwright or Chromium is absent |

The round-trip script of version 0.3.0 trained 62 of the 69 estimators, and the 62 gave equal predictions. The script sent one set of values to every model, and seven models refused a value of another model: Ridge, Quantile, MLP, MLP_classifier, SGD, Logistic_classifier, and gradient_boosting. The application trains the seven models, and the sweep record shows 69 of 69. Since 2026-12-23 the round-trip script uses the settings of the sweep script and exits with code 1 when a model does not train. The sweep and round-trip records with earlier dates are kept for comparison, and `scripts/compare_roundtrip_records.py` compares a new round-trip record with a stored one. The differential test covers three estimators on two datasets. `CHANGELOG.md` lists the defects that these checks found and the fixes.

## Run records and bundles

Each training run writes `manifest.json` and `model_card.html` into the session's output directory. The record contains the SHA-256 of the uploaded file, the request, seed, estimator and parameters, preprocessing and split, metrics, baseline comparison, data-check findings, and package versions. The result page links to the model card and to `GET /export-bundle`, which returns a zip of the record and the fitted objects.

Two scripts use a bundle without the web app. `scripts/score_bundle.py BUNDLE.zip NEW_ROWS.csv` scores new rows and writes the same columns as the web app, including novelty and range. `scripts/rerun_bundle.py BUNDLE.zip DATA.csv` checks the data hash, replays the recorded request, and reports whether the metrics agree at the recorded precision (the decimal setting, 3 decimal places by default).

The fitted objects are written with skops, which stores objects as data with their type names. Loading refuses any type outside the scikit-learn, NumPy, and SciPy types that skops trusts by default and the types in `python_scripts/reporting/artifact_allowlist.txt`, which `scripts/artifact_type_census.py` writes from the registered estimators. Bundles are also signed with the installation's key. Import refuses a bundle that is unsigned, signed elsewhere, or altered in the fitted objects or in `manifest.json`. Installations that share `DIGITERRA_BUNDLE_KEY` can exchange bundles. The in-app import (`POST /import-bundle`) is on in the desktop build and off in the container unless `DIGITERRA_ALLOW_BUNDLE_IMPORT` is set. `docs/SECURITY_REVIEW.md` describes these checks.

A model file opens in a second installation with Open a Shared Model. `scripts/oat/oat_e7_shared_model.py` trains in one installation, opens the file in a second installation with another signing key and no training data, and compares each cell of the two prediction files. The plan is `scripts/oat/E7_PLAN.txt`.

## Reproducibility across machines

Loading a bundle does not refit the model. Predictions before and after the round trip agreed in the environments that the round-trip records name, and the recorded reruns that agreed used matching data, package versions, seeds, and processor types.

Tree models grown to full depth (random forest, extra trees, and bagging) can break exact ties between splits differently on x86_64 and arm64, because the Apple silicon build of scikit-learn uses fused multiply-add instructions. A retrained random forest, extra trees, or bagging model can therefore differ between an Intel computer and an Apple silicon Mac with the same data, seed, and package versions (`docs/tree_platform_difference_2026-09-25`). The manifest records the operating system and processor type, `scripts/rerun_bundle.py` prints a note when either differs, and `scripts/compare_roundtrip_records.py` marks tree models whose predictions differ between processor types.

A DiGiTerra run is expected to match scikit-learn called directly on the same computer with the same versions, data, and seed. `tests/unit/test_sklearn_conformance.py` checks this for the tree models. DiGiTerra installs the released scikit-learn without changes and does not rebuild scikit-learn to make two processor types agree.
