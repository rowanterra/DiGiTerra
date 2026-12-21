# Verification and run records

## Verification

`scripts/train_every_model.py` trains every registered estimator on the matching example
dataset through the same function the `/process` route calls, with the defaults an empty
hyperparameter form sends. `docs/every_model_sweep_2026-09-25c.json` is the record of the
run on 2026-09-25 in a Linux container with scikit-learn 1.9.0: 69 of 69 registry entries
trained, Polynomial and Perceptron included (the earlier records of 2026-09-25, 2026-09-24 and
2026-09-03, with 67 of 69, are kept beside it). `docs/artifact_roundtrip_2026-09-25c.json`
is the matching bundle round-trip record: for 69 of 69 estimators the predictions for the
first eight rows were equal before and after the round trip, Birch included.
`docs/differential_test_E1/` is a black-box comparison of the same rows, settings and
splits against Orange, RapidMiner AI Studio and R with plain scikit-learn as the arbiter;
its `RESULT_2026-09-24_partial.txt` names the three defects it found and their fixes.
`scripts/adversarial_check.py` replays every probe of the adversarial review of 2026-09-24
(a crafted artifact, path traversal, a foreign session, formula cells, a CSV with markup in its
headers through both pages, cleared fields, a model-change race, Escape on a focused
tooltip, figures in a 720 px window, and the review's pipeline tests) and prints one line
per probe; `docs/adversarial_check_2026-09-25b.json` is its record at commit b0589ff, 10 of 10. Run it before
a release and after any change to the routes, the pipeline or the two pages.
`tests/integration/test_browser_advanced.py` runs the page in Chromium through Playwright
and checks that values typed into Advanced-mode controls reach the training request; the
test skips itself when Playwright or the browser is absent.

## Run records and bundles

Every training run writes `manifest.json` and `model_card.html` into the session's output
directory: the SHA-256 of the uploaded file, the request, seed, estimator and parameters,
preprocessing and split, metrics, the baseline comparison, data-check findings, and package
versions. The result page links the model card and `GET /export-bundle`, a zip of the record
with the fitted objects. `scripts/score_bundle.py BUNDLE.zip NEW_ROWS.csv` scores a file from
a bundle without the web app and writes the same columns as the web app, novelty and range included; `scripts/rerun_bundle.py BUNDLE.zip DATA.csv` checks the data
hash, replays the recorded request, and reports whether the metrics reproduce at the precision the run recorded them (the decimal setting, 3 significant figures by default). Loading a
bundle builds fitted objects from a file, so the artifact is written in a format that
stores them as data with their types named and refuses to build a type outside an
exact allowlist (`python_scripts/reporting/artifact_allowlist.txt`, written by
`scripts/artifact_type_census.py` from every registered estimator), and every bundle is signed under the installation's key as well: import refuses
one that is unsigned, altered (the fitted objects or the run record in `manifest.json`), or signed elsewhere, and installations that share
`DIGITERRA_BUNDLE_KEY` can exchange bundles. `scripts/check_artifact_roundtrip.py` trains
every registered estimator and compares its predictions before and after the round trip;
`docs/artifact_roundtrip_2026-09-24.json` is the record, with the numbers in it. The in-app
import (`POST /import-bundle`) is on in the desktop build and off in the container unless
`DIGITERRA_ALLOW_BUNDLE_IMPORT` is set.

A fitted model read from a bundle predicts the same values on any machine. Retraining
reproduces a run on the same type of processor. Tree models grown to full depth (random
forest, extra trees, bagging) can resolve exact ties between splits differently on
x86_64 and arm64, because the Apple silicon build of scikit-learn fuses multiplies and
adds, so a retrained RF, ExtraTrees or Bagging model can differ between an Intel machine
and an Apple silicon Mac with the same data, seed and package versions
(`docs/tree_platform_difference_2026-09-25`). The manifest records the operating system
and processor type, `scripts/rerun_bundle.py` prints a note when either differs, and
`scripts/compare_roundtrip_records.py` compares two round-trip records and marks tree
models that differ between processor types. The reproducibility standard is conformance
to the official scikit-learn on the machine that runs DiGiTerra. A run gives exactly
what scikit-learn gives when called directly on that machine with the same versions,
data and seed. `tests/unit/test_sklearn_conformance.py` checks this for the tree models.
DiGiTerra installs the unmodified scikit-learn release and does not rebuild it to make
two processor types agree.
