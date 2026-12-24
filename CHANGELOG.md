# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- NumPy is pinned at 2.4.6 in place of 1.26.4, and Python 3.13 is supported together with 3.11 and 3.12. An existing environment needs `pip install -r requirements.txt` again after this change. With NumPy 2.4.6 on Python 3.11 and 3.13 under Linux, 69 of 69 models trained and reloaded, and the first eight predictions of each model agreed with the NumPy 1.26.4 values within a relative difference of 1.4e-13. A model file saved by version 0.3.0 loads. scikit-learn stays at 1.9.0, because scikit-learn 1.10.0 removed the two Passive Aggressive estimators.

### Added

- Join a Second File on Data Exploration. The card reads a second file and adds its columns to the rows of the uploaded table that have the same value in a matching column, such as a sample ID. Up to 5 pairs of matching columns are accepted. Before the join, the page states the rows of each file with a match and with no match, the rows with a blank in a matching column, and the matching values that are in more than one row of the second file. A join with such repeated values waits for a rule (the first row of each value, or every match). A number is compared as a number, text is compared without outer spaces, and a blank matches no row. Rows to Keep selects all rows of the first file or the matching rows only. A column of the second file with a name of the first file is added with the ending ` (file 2)`. The joined table then goes through Data Exploration, Model Preprocessing, and Modeling as an uploaded file does. The run record lists each join under `data.joins` with the name and SHA-256 of the second file, matching columns, rules, and counts. The model card and the run notes state the join, and the left rail names the second file. After a join, Joined Table CSV saves the joined table (`joined_table.csv`). The routes are `POST /join/check` and `POST /join/apply`. The region "Code for this run" shows no code for a joined table. A join removes past-value columns and states the removal, because past values are computed from the rows before a join.
- `scripts/oat/oat_e14_join.py` (plan `E14_PLAN.txt`) changes one setting of a join at a time and compares each joined table with a pandas merge.
- Open a Shared Model. The welcome screen has a third button, which opens the Inference page with no data uploaded. The page reads the run record of a model file and shows what the model predicts, the units, each column that a prediction file needs with its kind and its range in the model development file, the scores, the baseline, and the data check messages. Open This Model then loads the model, and the page offers a blank template with the column names. The loader was a form at the bottom of the Inference page, and the page was not reachable before a table was uploaded. The left rail names the model in use, and Inference on New Data stays open when the session has no table.
- Share This Model on the results page. The dialog lists what the file states about the model development data, takes a note for the person who receives the file, and writes a file without the results workbook and the graphics PDF. A box adds the PDF. For a model that keeps training rows (K-Nearest, Radius Neighbors, SVM, NuSVR, SVC, NuSVC, DBSCAN, HDBSCAN, Affinity Propagation), the dialog states the count of rows inside the file.
- A model file that another copy of DiGiTerra wrote opens in the desktop app after the person clicks Open This Model. Version 0.3.0 refused such a file. The signature of the file cannot be checked on another computer, so the file is read in the current format only, through the list of allowed types, with the hash of the model file checked. `DIGITERRA_ALLOW_OTHER_BUNDLES` turns this on. The desktop launcher sets the variable, and the server images do not.
- A shared model file is signed with a sender key (Ed25519, `cryptography` 51.0.1, a new dependency). The Share This Model dialog shows the sender code of the copy and takes a sender name. The summary of a file shows the sender code and states that the file is unchanged since the holder of the code wrote the file. Trust This Sender adds a sender to the trusted list of the copy, and the summary of a later file from that sender states the name from the list. A file with a sender signature that does not verify is not opened. A file with no signature, or from a sender that is not on the list, opens as before.
- The run record lists each feature column with its kind and its range or categories (`inputs`), and each target with its range or classes (`outputs`).
- `scripts/oat/oat_e7_shared_model.py` (plan `E7_PLAN.txt`) tests a shared model in a second installation, one item at a time.
- A range for each test score of a regression or classification run. The test rows are resampled 2,000 times with replacement, and the range contains 95 percent of the resampled scores (R², RMSE, and MAE, or accuracy and F1). The model is not fitted again. With a Group Column, whole groups are resampled. No range is stated for fewer than 10 test rows or fewer than 5 groups. The range is on the results page, the guided page, the Score Ranges sheet of the workbook, the model card, and the run record (`score_ranges`).
- A table of the test rows with the largest errors, or with a wrong class, by file row. The workbook has the table on the Largest Errors or Wrong Rows sheet.
- Scores by Group Column on Model Preprocessing. With a column letter in the field, the result states the test scores of each value of that column, such as each site. A value with fewer than 3 test rows is counted and not scored. A classification run states the accuracy of each value and no F1 score. With a Group Column and an empty field, the scores are stated for the groups. The request field is `scoreByColumn`, and the workbook has the table on the Scores by Group sheet.
- A table of the finished runs of the session on the results page, with the model, the scores, the range of the first score, the seed, and the main settings. `run_history.csv` has one line for each run with every setting. `GET /run-history` returns the list, and `POST /run-history/clear` empties the list.
- `test_row_predictions.csv`, a file with the measured value, the prediction, and the error of every test row. The results page and the guided page link the file.
- Learning Curve on Model Preprocessing draws the cross-validated score against the number of training rows, from the training rows of the run alone. The result states the values of the last sizes and the number of folds in which the score rose. The values are on the Learning Curve sheet of the workbook.
- Sample Map on Data Exploration. The rows of the file are drawn as points in two dimensions from the standardized numeric columns in Columns to explore, as a PCA map or a t-SNE map, with a color for the values of one column. The color column is left out of the map columns. One sentence is under the figure, and the region More about this map contains the other sentences. The PCA map states the share of variance of each axis and the weight of each column on each axis. The t-SNE map states that the distance between groups and the size of a group have no meaning, and that the map changes with the perplexity and with a seed. With an empty Seed field t-SNE starts from the PCA coordinates, so the same data draws the same map, and a seed starts t-SNE from random positions. t-SNE uses at most 5,000 rows. The figure, the coordinates by file row, and the PCA weights are downloads. The route is `POST /sample-map`, and `scripts/oat/oat_e15_sample_map.py` (plan `E15_PLAN.txt`) tests the map one item at a time.
- Optional neural network models. `pip install -r requirements-nn.txt` installs PyTorch, and Advanced mode then lists a dense network and a residual network for regression and for classification. A run of a network has the data checks, split, records, and baseline comparison of a run of another model. A run with fewer than 1,000 training rows shows a warning that tree models usually score as well or better at that size. Without the install, DiGiTerra has the same 69 models as before and does not import PyTorch. `docs/NEURAL_NETWORKS.md` has the install commands, the settings, and a comparison with the other models.
- Forecast from past values, on Data Exploration. For a table of repeated readings, DiGiTerra adds columns with the value of a selected column a number of time steps before each row, and with the mean of earlier readings. A model with these columns as features predicts as far ahead as the smallest number of steps. The lookup is by time and within one site, so a gap in the record gives a blank and no reading of the same time, of a later time or of another site enters a new column. Rows with a blank in a past-value feature are removed before the run. Simple and AutoML runs of such a table test on the latest rows in time.
- With past-value columns, the results state the error of repeating the last value next to the error of the model, on the same test rows. Two warnings name a split that is not ordered by time and feature columns with values of the same time as the target.
- Prediction with a past-value model makes the columns from the rows of the prediction file. When every feature is a past-value column, the site column or the time column, the file gets one more row for each site at the next time, which is the forecast.
- The one-at-a-time test of these settings is `scripts/oat/oat_e9_past_values.py` (18 checks, 2026-12-23).
- What If: Predict One Row on the Inference page. Each feature column of the model has a slider and a number field, or a list for a category column. DiGiTerra predicts the row after each change and shows the prediction, the 90 percent interval or the class probabilities, and the difference from the start row. A value outside the range of the column in the model development file is marked, and the page states when the novelty detector marks the row or outlier capping limits a value. A curve shows the prediction across the range of one column with the other columns at the values of the row. The start values are the medians of the columns, or the values of a file row of the table, with the measured target of that row. A model from a file starts at the middle of each range. The row goes through the steps of a prediction file, and a test compares the two predictions (`tests/unit/test_what_if.py`, and `scripts/oat/oat_e12_what_if.py` for one item at a time). Routes `GET /what-if` and `POST /what-if`; no file is written.
- What If reads the medians, the file rows and the measured values only from the table of the run. After a new upload, a joined file, or a removed column, the table of the session is not the model development file. The page then starts at the middle of each range and states that the table has changed. Before, the page showed the values of the new table as values of the model development file.
- A column that the run encoded as categories is a list of the categories of the training rows in What If, also when the categories are number codes. A category that the training rows do not have gets a message in What If, and a note and the column `unseen_category_columns` in a file prediction. The encoder writes 0 for each category of such a value, and before, the prediction had no warning.
- Optional boosting add-on. `pip install -r requirements-boost.txt` adds LightGBM 4.7.0 and CatBoost 1.2.10, and the model lists of Advanced mode then have a group "Boosting Add-on" with LightGBM and CatBoost for regression and for classification, with Advanced fields and with grids for the three searches. The base install is unchanged and has 69 models. LightGBM and CatBoost fit the model, DiGiTerra copies the fitted trees into number arrays and computes predictions with NumPy, and a run stops if the predictions from the arrays differ from the predictions of the library on the training rows. A model file of an add-on model names a DiGiTerra class and opens on a copy without the add-on. LightGBM 4.7.0 has the open advisory GHSA-fhjh-xqqj-cjf5 on its model file reader, which DiGiTerra does not call. The add-on models take one target, and the Simple page, the guided page, the AutoML comparison, and the "Code for this run" region do not have them. `GET /addon-models` lists the four models with the installed versions.
- `scripts/compare_boosting_models.py` compares LightGBM and CatBoost with Gradient Boosting, Histogram Gradient Boosting, AdaBoost, and Random Forest on public tables and on the AMD rare earth element tables (acid drainage of coal sites, not in the repository), with random folds and with folds by site and by study. `docs/boosting_addon_comparison_2026-12-24/` has the record for 14 tables. Compared with the best base model on each table, CatBoost scored higher on 4 tables by 0.005 to 0.018, lower on 1, and within the spread of the folds on 9, and LightGBM scored higher on 1 table by 0.001 and within the spread of the folds on 13.
- `scripts/oat/oat_e13_boosting_addon.py` (plan `E13_PLAN.txt`) changes the settings of the add-on models one at a time and opens the model files in a process where LightGBM and CatBoost cannot be imported.

### Fixed

- The desktop build files exclude PyTorch, LightGBM, and CatBoost. A Windows build from an environment with both optional installs contained PyTorch (1,168 MB) and CatBoost and listed their models, and LightGBM was absent. The documents state that a desktop application has the 69 base models.
- "Code for this run" gives a reason and no code when the table or the model of the session is not the table or the model of the run: past-value columns in the table, a new file or a join after the run, and a model opened from a file. A run keeps a hash of its table for this check. Before the change the code read a past-value column that the file does not have, or named the file of a later upload.
- File rows after a join and for a text file with blank lines. The file row in the largest errors, test_row_predictions.csv, the coordinates of the sample map, and Start From This Row of What If is now the row of the uploaded file. Before, a join that removed or copied rows, and each blank line of a CSV file, shifted the numbers to other rows.
- Join a Second File: a number typed as text, such as "2.0", now equals the number 2, and a date cell equals a date typed as 2024-01-31. Text with zeros in front, such as "007", stays text. The sentences of the check now agree with a count of 1.
- A prediction with a past-value model applies the zero setting of the run to the past-value columns that DiGiTerra makes from the file. Before, a run with zeros replaced in the feature columns gave other predictions for a file than for the test rows.
- Past-value columns are made again when the rule for values below a detection limit changes. Before, the columns kept the values of the earlier rule.
- A shared model with past-value features lists the columns that a prediction file needs (the time column, the site column and the source columns), and the blank template has these columns.
- A time-ordered split of a forecast of more than one time step leaves out the training rows inside the forecast distance before the first test row. The split note gives the count.
- The check of the index arrays of a loaded model compares the feature indexes of a tree with the feature count of its estimator. The earlier check used the feature count inside the tree, which the file sets. Five malformed model files passed that check and ended the server at the first prediction: three trees with a false feature count, a histogram gradient boosting tree with a category split, and a KD tree with no leaf. The check now also covers the category table of a histogram tree, the leaves and distance weights of a neighbor tree, the stored rows of a neighbor model, each array size of a support vector model, and sparse matrices. The check is a list of known cases and is not a proof.
- The summary of a model file states that this copy wrote the file only when the record signature verifies. A file with the key id of this copy and a changed run record was described as unchanged. The summary now reports the change, and the page shows no button to open the file.
- The signed run record lists the SHA-256 hash of each file in the zip (`members`). A replaced `model_card.html` or an added `visualizations.pdf` left both signatures valid. A zip with an added, removed, or replaced file is now refused by `POST /inspect-bundle`, `POST /import-bundle`, and `POST /trust-sender`. For a file written before this change, the summary states that the signature covers the model and the run record alone.
- The Share This Model dialog builds its list from the run record. The list names the second file of a join with its hash and matching columns, the time and site columns of past values, the columns that the split and the scores use, detection limits, and fill values.
- The Documentation tab no longer states that the model development data is not in a shared file. Some model types keep rows of the training data inside the model.
- The action for blanks on Data Exploration (fill with the column mean, the column median, 0, or 0.01) reaches the descriptive statistics, the correlation matrices, and the pairplot. Each fill setting left the blanks in place, so the statistics and correlations were those of the file without a fill. Versions 0.2.0 to 0.3.0 have the same defect. The removal of rows with a blank and the actions for zeros were applied.
- The Model ZIP contains the results workbook `model_performance.xlsx`. The export asked for a file named `model_results.xlsx`, which no run writes, so the Model ZIP had no workbook. Version 0.3.0 has the same defect. A shared model file still has no workbook.
- Categorical Naive Bayes with scaling set to None finishes when a test row has a larger value than each training row. The run failed with "index 1680 is out of bounds for axis 1 with size 1548" on `wine.csv`. The number of categories is set from the largest value of the file. A value below 0, or a value of 100,000 or more, gives a message that names the column and the two settings to change. A prediction row with a code above the training file gets a message with status 400. The table of defaults shows no number for `min_categories`, because the number comes from the file of a run. The results page and the code of the run show the number of the fitted model. The largest value is read from the training and test rows together and sets the size of the table of counts. The counts come from the training rows.
- A loaded model is checked before a prediction for an index that points outside its array. A decision tree with a child index outside its node array passed the list of allowed types and ended the process at prediction. The check covers decision trees, histogram gradient boosting trees, KD trees, support vector models, and the centers of the k-means models, for each bundle, also one of the same installation.
- Text in a number column of a prediction file gives a message that names the column and the row when the model came from a file. The response was HTTP 500 with the text "could not convert string to float".
- `scripts/check_artifact_roundtrip.py` trains each model with the settings that `scripts/train_every_model.py` uses, and the exit code is 1 when a model does not train. At version 0.3.0 the script sent one set of values to every model, seven models refused a value of another model, and the script counted 62 of 69 with exit code 0. The application trained and reloaded the seven models. The record of 2026-12-23 has 69 of 69 with equal predictions (`docs/artifact_roundtrip_2026-12-23.json`).
- A region "Code for this run" at the end of the results of the Simple, Advanced and AutoML pages. The region is closed until the user opens it. The region shows Python code for the steps of the run with the settings of the run (read the file, remove rows with a blank, split, encode, scale, fit, score), a button that copies the code, a download of the code as `run_code.py`, and a link to the source of the pipeline on GitHub. The code uses pandas and scikit-learn only. A test runs the code of 55 regression and classification models on the example files and compares the test scores with the scores of DiGiTerra to 8 decimals (`tests/unit/test_run_code.py`, and `scripts/oat/oat_e11_run_code.py` for one setting at a time). A run gets code only when each of its settings is in that test. For any other run the region lists the settings that have no code: hyperparameter search, feature selection, outlier handling, a grouped or time-ordered test set, a stratified regression run, filled blanks, zero handling, a log target, missing-value codes, values below a detection limit, a file that is not a .csv file, more than one target, clustering, the model comparison of AutoML, and the Polynomial and Radius Neighbors regression models. The route `/run-code` returns the code or the list.
- Elastic Net has its Alpha and l1 Ratio fields in Advanced mode. Advanced mode showed no field for this model, and a run used the values of the Simple form.

## [0.3.0] - 2026-12-23

### Changed

- The default for rows with a blank covers the selected feature and target columns. The default covered all columns of the file, so a blank in a column that the model does not use removed the row. A file with partly empty columns outside the selection can give other row counts and other scores than version 0.2.2. The box for all columns is labeled "All columns of the file".

### Added

- A warning when the test R² is 0.95 or more, or the test accuracy is 0.99 or more. The warning lists the features and the split as items to check, and the run finishes. In the test of 2026-12-22 (`scripts/oat/oat_e6_score_warnings.py`) the warning appeared in 12 of 75 runs on five example files, where no leak is known. The 12 runs are classification runs on the iris, penguins, and wine files.
- A warning that names the Group Column when a text or whole-number column has values that repeat in small sets of rows, with a random split. For a numeric target, the rows of one value also have to be alike in the target.
- Advanced mode shows the two settings of the Linear model, the intercept and non-negative coefficients.
- Advanced mode shows the scikit-learn parameters of ten models that had no settings on the main page: ARD Regression, Bayesian Ridge, Extra Trees for regression and classification, LassoLars, Gaussian Naive Bayes, the SGD classifier, DBSCAN, BIRCH, and Spectral Clustering. A changed value is sent under its scikit-learn name.

### Security

- The container runs waitress in place of gunicorn. waitress gives a thread only to a complete request, so connections that send their request slowly no longer stop the server. In the test of 2026-12-21, `/health` answered with 150 such connections open, where gunicorn with eight threads gave no answer with 8.
- In the server profile the application writes one access line for each request, with the identity, to the `digiterra.access` logger. `DIGITERRA_ACCESS_LOG=0` turns the line off.
- Where an identity is required, the session cookie has a signature over the session id and the user name. Another user's cookie, or an id the server did not issue, gets a new session. A request refused with 401 sets no cookie.
- The CSRF token is a signature over the session id. A cookie and header that another party chose do not pass.
- `DIGITERRA_ALLOWED_HOSTS` lists the host names the server answers to. The desktop profile answers only to a loopback host name.
- A write whose `Origin` header names another site is refused.
- Behind a listed proxy, the rate limit counts the client address that the proxy wrote in `X-Forwarded-For`.
- The deployment notes recommend a reverse proxy with request buffering in front of the server.

### Fixed

- The results list a data check with the number of rows that the cleaning settings removed and the number of rows that the run used.
- Model Preprocessing keeps the settings of the last visit. Each visit set the defaults for blanks, stratification, and text columns again, so a second run with no change dropped the rows with a blank and did not stratify. The defaults are set when the file, the columns, or the task change. Version 0.2.2 has the same defect for blanks.
- The sentence on rows with a blank states the selected setting. With a median fill selected, the sentence stated that the rows are removed.
- In Advanced mode, a value typed for a model reaches the estimator with the More options switch off. Twelve regression models trained with the scikit-learn defaults in that case: AdaBoost, Bagging, ElasticNetCV, HistGradientBoosting, Huber, LinearSVR, NuSVR, PassiveAggressive, Quantile, RadiusNeighbors, RANSAC, and SGD. A quantile of 0.75 gave a model with a quantile of 0.5. The run record listed the values of the fitted model under `model.params`. Versions up to 0.2.2 have the same defect. One test sends each form value alone for each model.
- In Advanced mode, the Lasso alpha field of the Advanced page is the alpha of the fitted model. The page read the Simple field in both modes, so a run with alpha 2 typed in Advanced mode fitted alpha 1. Versions up to 0.2.2 have the same defect. A browser test types the value and reads the fitted model's alpha.
- The Number of Alphas value for LassoCV and ElasticNetCV reaches the estimator as `alphas`.
- Seven settings that the scikit-learn 1.9 estimators do not have are removed from the page: Ridge Normalize, logistic regression Multi Class, the PassiveAggressive regression N Jobs field, and the SVM regression Probability, Break Ties, Class Weight, and Decision Function Shape fields.
- The hyperparameter table of the results lists the parameters of the fitted model. The table also listed values that the page sent and the model did not take.
- A new result replaces the results of every mode on the page, and loading a saved model clears them. Results of an earlier run in another mode stayed on the page, and their pictures and file buttons read the files of the newest run. The result panels of two modes also had the same element ids. The results of the earlier run stay on the page while a run is in progress and after a run that is stopped or fails.
- One prediction of a session runs at a time, and the download link of a response names a file of that response (`predictions_<id>.csv`, the newest five are kept). Two predictions of one session at the same time, such as from two browser tabs, could both answer with the rows of the request that wrote `predictions.csv` last. Versions up to 0.2.2 have the same defect.
- Radius Neighbors regression fills blanks with the chosen fill, as the other models do. The trainer removed the rows with a blank before the fill, so a run used fewer rows than its record stated. Versions up to 0.2.2 have the same defect.
- A run of Multinomial, Complement, or Categorical Naive Bayes with the standard or robust scaler uses the MinMax scaler, and the workbook states MinMax. The run record keeps the request as sent and states the scaler of the run under `preprocessing.feature_scaler`. The records stated only the requested scaler, and a run with cross-validation failed. The run reports the warning `scaler_changed`.
- Categorical Naive Bayes no longer fails with "index out of bounds" for a test row or a new row above the training range. The scaler limits such a value to the training range, and the model counts two categories for a scaled column. The warning for feature columns with decimals is reported. The check compared the model name with a name that the run does not use.
- The None option of the penalty setting of the logistic classifier and of Perceptron fits a model with no penalty. The run failed, because the page sent the text "None".
- A text column of whole-number codes with one suffix, such as `100 A` to `159 A`, keeps its labels and gets the warning `digits_with_text`. The run was stopped with advice to remove the suffix. A number with a known unit, a unit with a slash or percent sign, or decimals still stops the run.
- No sheet of a run's workbooks has a formula cell from a column name, class name, or unit. A target named `=1+1` was written to the Train Results and Test Results sheets as a formula. The cross-validation workbook, the AutoML comparison file, and the file of `scripts/score_bundle.py` have the same guard.
- Guided clustering can use the column that the page proposed as the target. The column stayed disabled, so a file of four feature columns was clustered on three.
- The Helm chart passes `DIGITERRA_ALLOWED_HOSTS` to the container. The value was in `values.yaml` and not in the template, so the host name check was off.
- The question on a click of the logo states that the data and the model are kept and that Restart clears them. The earlier text said that the session is reset.
- The regression baseline comparison states that the model scores higher than the baseline only when R² is above the baseline and above 0 and a one-sided correlation test of the predictions and the measured values on the test rows gives p below 0.05. With fewer than 10 test rows and a p of 0.05 or more, the result states that the test set is too small to tell. R² above 0 alone gave the statement for 185 of 1,800 fits on random targets, and the test gives it for 65, which is 3.6 percent. On the measured target of the diabetes example the statement appears in 300 of 300 fits with 89 test rows and in 210 of 300 fits with 12 test rows. A paired t test of the squared errors was tried first and called 54 percent of models with a strong relation chance on 8 test rows. A model with a higher score that fails the test gets the sentence that the difference could be chance. The texts of the page, guided page, and model card say "scores higher than the baseline".
- A run with more target columns than the model takes is refused with a message. Twelve regression models and the classification models take one target column, and such a run failed inside scikit-learn with a message about array shapes. The Documentation tab states the count, and the menu group of the Naive Bayes classifiers is named Naive Bayes Models. The group was named as models for multiple targets.
- `scripts/score_bundle.py` reads a missing-value code such as `--` in a column of numbers as a blank, as the app does. The script raised an error for a row that the app predicted.
- A move of the staged files of a run that fails partway puts the earlier files back. The folder had new and earlier files together after such a failure.
- `docs/CONFIGURATION.md` states that disk sessions are for one server process.
- Help texts and documents corrected where a statement was false: target field, clustering group count, nearest neighbors, out-of-bag score, gamma, epsilon, warm start, damping, the Guided default model, the grouped and time-ordered split notes, Bayesian search dependency, SHAP in Simple runs, the access log, the session id check, the artifact size measure, the development packages, and the round-trip row of `docs/VERIFICATION.md`.
- The number of alphas typed for ElasticNetCV and LassoCV reaches the estimator.
- A finished run removes each file that the earlier run wrote and the new run did not write. The Graphics PDF button and the exported ZIP gave the PDF of an earlier model, and the cluster pages showed pictures of an earlier cluster model. One test trains each classifier and each cluster model in one session and checks the files after each run. Version 0.2.2 has the same defect.
- The Graphics PDF button is hidden after a run that wrote no PDF.
- The calibration curve is drawn when the classes are text. The plot compared class names with class numbers and drew no picture.
- The security review states the current handling of upload file names, the web server, and the seven DiGiTerra types that a model file may name.
- The overfitting warning, the near-perfect score warning, and the log-target warning read the scores before rounding. With 0 decimal places, Ridge on the diabetes example warned that the training R² is 1.000 and the test R² is 0.000, where the values are 0.53 and 0.45.
- A Parquet file with repeated row labels is read with one label per row. The split selects rows by label, so copies of a row were in the training rows and in the test rows, and the scores were too high. Shuffled species in the Penguins example scored 0.85 with a random forest and score under 0.6 now. Version 0.2.2 has the same defect for classification.
- The run record states the file that the model was trained on when another file is uploaded during the run.
- `GET /download/predictions.xlsx?file=<results_file>` serves the workbook of one prediction response. Without `file` the workbook has the newest prediction of the session, as before. The workbook is built in memory, so two requests of one session do not write one file.
- `scripts/score_bundle.py` refuses a cluster model without a prediction step with a message, and the message names the model. The script ended with a traceback for Agglomerative, DBSCAN, HDBSCAN, OPTICS, and Spectral models. The message in the application named Spectral, DBSCAN, or OPTICS for each of them. The script names the column of a Birch model `Predicted_Cluster`, as the application does.
- The README states the `python3.12-venv` package that Ubuntu 24.04 needs for the `venv` command. The Documentation tab lists the regression scores that the page shows (R², RMSE, MAE). The Tutorial states the Penguins baseline as 0.43. The Seed help states that a blank field draws a random seed. The Data Checks help names the check for numbers stored as text and the checks after training.
- Model Preprocessing sets its defaults again for each upload. A corrected file with the same column names kept the settings of the earlier file, so the sentences of the page and the run disagreed.
- A run that fails while its files move puts back the name of the earlier run, so the earlier model can be exported. A file of the earlier run that cannot be deleted, such as a picture that is open in another program on Windows, no longer reports the finished run as failed. The file is not served or put in a bundle, and the next run deletes the file.
- The guided page links the predictions file of its own response. The page read the file name from the wrong place of the response and linked `predictions.csv`, which a later prediction of the session replaces.
- A column of sample codes such as "100 A" gets the warning for digits with text when codes repeat, as the codes of replicate samples do. Repeated codes stopped the run. A number with a known unit or with a decimal part stops the run as before.
- Flow, volume, time, and rotation units such as cfs, gpm, mgd, gal, days, and rpm are known units. A column such as "120 cfs" stops the run with the message for numbers stored as text. The column was used as text with a warning.
- The alpha fields of Ridge, Lasso, and ElasticNet and the eta0 field accept decimal values. The fields had no step, so the browser refused a value such as 0.5 and the form was not sent. The guided page accepts a test fraction from 0.05 to 0.90 in steps of 0.01 and a seed up to 4294967295, the same limits as the server.
- A file of the earlier run that is open in another program, such as the workbook in a spreadsheet program on Windows, ends the next run before the fit with a message that names the file. The move of the finished files waits up to 5 seconds for a file that another program has open for a moment. A prediction succeeds when predictions.csv is open elsewhere, and the routes then do not serve the older predictions.csv. The result offers no graphics PDF when the PDF on disk is from an earlier run.
- A run names itself in the session folder, in the session, and in the run record (`run_id`). The bundle export refuses a session where the three names differ. The names differ when the server stops while a run writes its results, and when the run record could not be written. The export then zipped the model of one run with the workbook, plots, or record of another run.
- Seventeen tests compare scores, cross-validation folds, fill values, the interquartile limit, feature selection, and the fill values of a reloaded bundle with the same calculation in scikit-learn.
- In the server profile, a session save that stops before its end leaves the earlier save in place. The table and the fitted objects are written first under new names, and the record is written last. The code for this order was in the memory store, which did not call the code, since 2026-12-21.
- A bundle loaded after another run replaces the record, plots, and workbook of that run. The Inference page showed the earlier run's plots beside the loaded model's predictions, and an export wrote the loaded model inside the earlier run's record with a valid signature. Versions 0.2.0 to 0.2.2 have the same defect.
- A run that writes no feature map removes the feature map of the earlier run. The Inference page showed the earlier model's map after a second run on one numeric feature. The same rule covers each file that a run writes only for some data.
- On a server with the run queue, Stop cancels the waiting run of the session. The waiting run started later and replaced the model.
- The container command starts waitress with `--no-clear-untrusted-proxy-headers`. waitress removed `X-Forwarded-For` and `X-Forwarded-Host`, so behind a proxy that replaces `Host`, each write got a 403 answer and the rate limit counted the proxy as one client. The application reads both headers only from an address in `DIGITERRA_TRUSTED_PROXIES`.
- The build scripts use the Python of the project environment (`.venv`) or `DIGITERRA_PYTHON`, and stop when that Python is not version 3.11 or 3.12 or lacks the DiGiTerra packages. The Windows script called a bare `python`, `pip`, and `pyinstaller`, which on a computer with a newer default Python would build without the packages.
- The randomized and Bayesian searches of the logistic classifier finish. The search grid paired the l1 penalty with the lbfgs solver, which the estimator refuses, and the grid now has the liblinear and saga solvers.
- The Bayesian search of both multilayer perceptrons finishes. The Bayesian search does not take the hidden layer sizes, so a randomized search with the same number of candidates runs, and the split note states this.
- One test runs each search type for each regression and classification model through the routes (`tests/unit/test_every_search_route.py`).
- A finished run is saved where Windows refuses a rename inside the data folder with WinError 17. One helper (`core/files.py`) moves each file of a run and each session file. The helper renames, then copies beside the target and renames, then copies over the target.
- The SHAP summary is limited by its estimated time (`DIGITERRA_SHAP_MAX_SECONDS`, 180 seconds). The step times one row. A file of 600 rows with a text column of 100 values spent about 25 minutes in this step, below the feature limit. Above the limit a note takes the place of the plot. The values of a computed plot are unchanged.
- The README states the macOS port conflict with AirPlay Receiver and the `DIGITERRA_PORT` setting.
- A run that ends with an error reports the error to the page when the console cannot write the message. In the built Windows application, a message with a character outside Windows-1252, such as the minus sign U+2212 in a column name, raised an error inside the log call, and the page waited at 33% with no end. The console streams now write such a character as an escape sequence, and the run sets its result before the log line.
- A number with a unit and no space, such as 12.5mg/L, and an accounting negative such as (12.5) stop the run as numbers read as text.
- The check for numbers written with other characters no longer stops a run for a text column of dates, sample codes, labels, plot names, version numbers, or identifiers. A unit counts when one unit is on at least 80% of the cells with text after the number. A column of digits with other text gets the warning `digits_with_text`.
- The model card of a regression run states that the novelty score cannot verify the assumption of the prediction interval, as the Documentation tab does. The card stated the opposite.
- A table parse that reaches the memory limit of the worker process is reported as the memory limit. On Linux the parser of pandas reported the failed allocation as a parser error, and the upload answered with a message about the file.
- The README states the supported Python versions and the install steps for Ubuntu 26.04, which includes Python 3.14 and no pip.
- The check for known vulnerabilities in the pinned packages is a separate CI job, so the tests run when an advisory has no fixed release.
- Gradient boosting regression trains. Since 2026-12-21 the run stopped after the fit with a NumPy truth-value error, in versions 0.2.0 to 0.2.2.
- A bundle of an Advanced run with a hyperparameter search loads. The bundle now contains the fitted best estimator in place of the search object. The loader's list of allowed types is unchanged. The export of a Bayesian search no longer fails.
- The classification baseline comparison reports that the model scores higher than the baseline only when the accuracy is above the baseline, above one divided by the class count, and above the largest class share of the test rows, and an exact binomial test on the test rows gives p below 0.05. On 300 runs of a random forest on the iris features with shuffled labels, the claim appeared in 4 runs. A regression model with an R² at or below 0 is not reported as scoring higher than the baseline.
- The data check for a small test set states the row count that the split uses. For 36 rows and a test size of 0.20, the check stated 7 rows and the split used 8.
- The message to select a detection-limit rule stays beside the rule when the page redraws the Model Preprocessing findings.
- A help tip that would cross the right or lower edge of the window opens inside the window.
- The guided help for the detection-limit rule describes the Do not replace option.
- The sentence for one text column on Model Preprocessing says "the column".
- CONTRIBUTING gives the path of the code of conduct and the registry value `"cluster"`. CONFIGURATION states where each profile stores session data.
- Stop ends the run on the server. A stopped run writes nothing into the session, so predictions use the model of the last finished run. A run that fails leaves that model in place as well.
- A new run can start at once after Stop. A stopped run that is inside a long fit ends when that fit returns.
- Restart stops a run in progress and starts a session with no data and no model. A session folder on disk is kept.
- A reload of the page, Back, or a new address ends the page's run. A run that the page does not show no longer blocks the next run.
- The mode cannot change while a run is in progress.
- A file whose name has only non-Latin letters, such as `日本.csv`, is read. The name is shown with its own letters.
- A file name of 300 characters is read. The copy on disk has a generated name.
- In the desktop profile the cookie names end with the port, so two copies of the app on one computer have separate sessions and output folders.
- A bundle refused in the desktop app is described without an environment variable or a command-line option.
- The page asks whether a bundle can be loaded with a GET request, so the console shows no 400 response at start.
- A cell such as `#DIV/0!`, `--` or `?` in a column of numbers is read as a blank, at upload and at prediction, and a note states the column and the count. The column stays numeric. Before, one such cell made the column text, and each number became a category.
- A text feature that is mostly numbers, with cells such as `12 mg/L` or `<-1`, stops the run at the data checks with the cells named.
- The SHAP summary is computed for at most 200 features after encoding (`DIGITERRA_SHAP_MAX_FEATURES`). Above the limit the plot states the limit and the run goes on. Before, a table of 3,000 columns kept the run in this step for 22 minutes.
- When the cleaning leaves no rows, the message names the columns that are blank. A workbook gets a sentence on formula cells with no saved result. Prediction on such a file answers 400 with a sentence, where it answered 500.
- A text feature with a value longer than 200 characters stops the run at the data checks. A column name longer than 500 characters is refused at upload.
- A Parquet file with list or record columns is refused at upload with the column names.
- The desktop limit for one file is 10 million cells, where it was 200 million.
- Refusals of a file state the line or the cause in the app's words, at upload and at prediction, without the text of the parsing library.
- A file larger than the whole memory budget of the server is refused with its size, without "Try again shortly".
- A text file that is not UTF-8 gets a note that it was read as Windows-1252.
- A workbook whose first sheet is empty gets a message that only the first sheet is read.
- A bundle whose model was changed under this installation's key is described as changed after export.
- A metric with no value is written in the performance workbook as "not available", where the cell had an Excel error.
- `CITATION.cff` lists the three affiliations of Rowan R. Terra that the paper and the Zenodo record list.
- The desktop Save dialog keeps the file extension. A name that the dialog cut, or a name typed without the extension, is saved with the extension of the file, and a message on the page gives the saved name.
- A cancelled Save dialog writes no error into the log.
- A save that fails shows a message on the page with the reason.
- A run that is stopped or that fails leaves the plots and files of the earlier run in place. A run writes its files into a staging folder inside the session folder, and the files move into the session folder when the run finishes.
- A classification run reports its training and plot stages. The Model Training stage stayed at 0% until the run ended.
- A step that has run for 10 seconds or more shows its running time under the stage, so one long fit does not look stopped.
- The desktop window asks for confirmation when the window is closed while a model run is in progress.
- A column in which each cell is a number written with other characters stops the run at the data checks. Examples are `1,234.5`, `12,5`, `12.5 mg/L`, a number with a non-breaking space, and a number with a Unicode minus sign. Such a column was one-hot encoded, and the run finished with warnings alone.
- The data check for numbers read as text names the cells that no rule reads, such as `<-1`. The advice to select a detection-limit rule appears only when the rule can replace each such cell.
- The files of a finished run move into the session folder where the staging folder and the session folder are on different disk volumes.
- A staging folder that a closed copy of the application left is removed when the application starts and when a run starts. The staging folder of a run in a second open copy stays.
- Each stopped run counts toward the limit of two runs until its current step ends, in the desktop profile as in the server profile. Stop and Run again works once. A further run waits with the message "A stopped run is still finishing its current step."
- On macOS, the Return key selects Cancel in the question that the window asks when it is closed during a run.

## [0.2.2] - 2026-12-21

### Changed

- The README states the audience, a first run, and where to ask for help and how to cite. The desktop section describes the build scripts.
- The README badges for the DOI and the Python versions use one style.
- The Documentation tab animation of the Penguins example shows the 0.2.1 interface. `scripts/record_penguins_gif.py` records it.
- The Documentation tab states the model counts once, and Advanced Options lists its features as left-aligned text.

### Fixed

- A Contents link on the Documentation tab scrolls the section to below the fixed header.
- The subtitle of the Documentation tab is centered under the title.

## [0.2.1] - 2026-12-21

### Fixed

- A run trained past a blocking data check is labeled "less valid for conclusion making" on the results page, in the report, and in the run record (`data_checks.status`).
- The in-app Documentation tab names the `Predicted_` and `probability_` columns of the prediction file.
- `docs/documentation.md` is removed. The Documentation tab in the application now covers detection limits, the log target, the group column, the seed, and every prediction-file column. Server settings and command-line scripts are in `docs/CONFIGURATION.md`, and the code map is in `.github/CONTRIBUTING.md`.
- Superseded dated records and internal notes are removed from `docs/`. Local home paths are removed from the two test records that stay.
- An Excel or Parquet file whose column headers are numbers, such as years, failed at upload. Headers are now read as text.
- The session record on disk keeps the row labels of the data frame, as the record in memory does.
- The session record on disk writes a log line for a value that it does not keep.
- The message that asks for a detection-limit rule is shown beside the rule on Model Preprocessing. It was in the split panel, which can be collapsed.
- The exploration workbook writes a column name that starts with `=`, `+`, `-` or `@` as text.
- An Excel column with an empty header cell counts toward the cell limit, and the parsed table is counted again.
- A text file with a NUL byte after the first 64 KiB is refused. The parser cut the cell at that byte.
- A reader of a disk session during a save gets the earlier save or the new save, with the record, the data and the fitted objects from one save.
- Help text: the regression model entry is attached to its control, the file entry lists TSV and TXT, and the entries for `nu`, `alpha`, `learning_rate`, `init` and the seed state what the code does.
- `docs/SECURITY_REVIEW.md` states the disk session record, the run queue and the worker of the server profile.

- Desktop Save reads a file from the folder of the session of the window, and from no other session.
- A file of new rows on the Inference page is checked against the total memory limit of the server before the parse.
- The performance workbook and the additional-information workbook write text that starts a formula, also after a tab, as text.
- The detection-limit rule stays selected when another setting on Model Preprocessing changes. The upload summary states the count of values below a limit. The guided page presets no rule.
- The model card states that the training ranges are on the scale the model reads.
- Help text for the scaler, blank cells, `eps`, AutoML intensity, units, the clustering model and the prediction file.

### Changed

- Supported Python versions are 3.11 and 3.12. Support for Python 3.13 is planned and waits for a newer NumPy pin.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` and `SECURITY.md` are in `.github/`. `NOTEBOOK.md`, `RERUN_LOG.md` and `THIRD_PARTY_NOTICES.md` are in `docs/`.
- The session record of the server profile stays on disk after its session leaves memory, and `docs/SECURITY_REVIEW.md` says so.
- Lint tool dependencies in `package-lock.json` are updated within their major versions for five advisories. The application does not load these packages.

## [0.2.0] - 2026-12-21

The audit of 2026-12-19 identified the changes below. Regression tests are in `tests/unit/test_fixes_2026_12_19.py`.

### Added

- The rule for values below a detection limit is selected on Model Preprocessing. The upload counts the values and replaces none. No rule is preset, and a file with such values does not continue without a rule. The one-at-a-time test is `scripts/oat/oat_e5_limit_rule_place.py` with the plan `scripts/oat/E5_PLAN.txt`.
- `predictions.csv` of a run with outlier capping has the column `capped_columns`, which names the feature columns that the capping limited in each row.
- `/system-check` returns the DiGiTerra version.
- The file tile of the side rail shows the type of the uploaded file.
- Tab-separated (`.tsv`) and delimited text (`.txt`) upload for training files and new-rows files. A `.tsv` file is read with tabs. The separator of a `.txt` file is detected as a comma, tab, semicolon, or vertical bar. The one-at-a-time test is `scripts/oat/oat_e3_text_formats.py` with the plan `scripts/oat/E3_PLAN.txt`.
- `CODE_OF_CONDUCT.md`, the Contributor Covenant, version 2.1.
- Continuous integration runs on Windows in addition to Linux and macOS.

### Fixed

Found by a second audit of the pipeline on 2026-12-21. Regression tests are in `tests/unit/test_audit_fixes_2026_12_21_b.py`, and the one-at-a-time test is `scripts/oat/oat_e4_second_audit.py` with the plan `scripts/oat/E4_PLAN.txt`.

- A session stored on disk keeps the prediction interval record and the novelty record, so a reloaded session predicts with both.
- Time-ordered cross-validation orders the rows with the keys of the holdout. Number text and date text are ordered as numbers and dates.
- LassoCV, RidgeCV, ElasticNetCV, LarsCV, and LassoLarsCV choose the penalty on grouped or time-ordered folds in a grouped or time-ordered run. The split note states the folds.
- A clustering run follows a grouped or time-ordered split.
- The AutoML comparison fits each candidate with the target scaling of the run. With several targets the note states that the first target was scored.
- A detection limit written as `<5.` is read. A value above an upper limit, such as `>100`, becomes the limit, and the note states the count.
- A selected feature column that contains text is named in a data check, because the model does not read the column.
- A measured value that is not a number, such as `<0.5`, is left out of the check against measured values and counted.
- Predicted class labels that are numbers are summarized as counts per class.
- The Inference page states the count of predictions that the log conversion limited, the count of radius-neighbor rows predicted from the nearest training row, and the units of the interval. A radius-neighbor run reports the count for the test rows as a data check.
- CategoricalNB with feature columns that contain decimals reports a data check.
- The cross-validation data check names replacement of zeros among the steps that the folds do not repeat.
- The SHAP axis states the scale of the model output. A partial dependence figure of a log model states that the curve is the geometric mean of the predictions.
- Units are escaped before the results tables are built.
- `DIGITERRA_PROFILE` with a value other than `desktop` or `server` stops the start with an error.

Found by an audit of the pipeline on 2026-12-21. Regression tests are in `tests/unit/test_audit_fixes_2026_12_21.py`, and the one-at-a-time test is `scripts/oat/oat_e2_audit_fixes.py` with the plan `scripts/oat/E2_PLAN.txt`.

- AutoML compares the candidate models on the training rows of the run. The comparison used every row, so the test rows had a part in the choice of the model. The comparison record states the row counts.
- The AutoML comparison encodes the category columns that the run encodes, and a time-ordered run compares on time-ordered folds.
- Outlier capping is stored with the model, and Inference and `scripts/score_bundle.py` limit the feature values of new rows to the same bounds. The response states the count of limited values. The novelty score and the out-of-range columns describe the values as uploaded.
- A time-ordered run tunes hyperparameters on time-ordered folds. The group labels of a grouped run follow outlier removal, so the search keeps grouped folds.
- A grouped split selects the draw whose share of test rows is nearest the requested test size. With groups of unequal size the share of rows was far from the request.
- The zero rule "All columns" with row removal removes a row that has a 0 in a numeric column. The rule kept every row that had one nonzero cell.
- A log transform stops when the zero rule would replace target values of 0. A run without the log transform reports the count of replaced target values as a warning.
- New rows follow the detection-limit rule of the training file in every feature column. The rule is in the bundle, so an imported bundle and `scripts/score_bundle.py` apply the rule. The guided page has the rule selector.
- A test set with fewer than 9 rows gives no prediction interval, and a warning states the reason. The interval was the largest residual and was labeled 90%.
- Cross-validation applies the target transform to a run with several targets. A warning states when the folds leave out feature selection or outlier handling, and the workbook states that the folds use every row.
- `predictions.csv` and `predictions.xlsx` write a text cell that starts with `=`, `+`, `-`, or `@` with a leading apostrophe, so a spreadsheet program does not read the cell as a formula. A signed number is unchanged.
- A warning reports a predicted value that the conversion from the logarithm limited to 1e300 or 1e-300.
- The progress line of cross-validation names grouped or time-ordered folds when the run used them.
- `README.md` and `docs/BUILD_INSTRUCTIONS.md` state the system requirements of the desktop window (WebView2 on Windows, GTK 3 and WebKit2GTK on Linux). `docs/SECURITY_REVIEW.md` and the Werkzeug version in the paper match the code.

### Changed

- The prediction column of a run with one target has the name of the target, `Predicted_<target>`, in `predictions.csv` and in the `/predict` response. The name was `Predicted_Target`. A cluster model writes `Predicted_Cluster`. A script that reads `Predicted_Target` needs the new name.
- `README.md` is shorter. The verification and run-record sections are in `docs/VERIFICATION.md`, the repository layout and the seed-stability command are in `docs/documentation.md`, and the acknowledgements with references are in `docs/ACKNOWLEDGEMENTS.md`. The build steps were already in `docs/BUILD_INSTRUCTIONS.md`.
- A regression run whose target has a missing or non-finite value after preprocessing and scaling now stops with a message. Such a value was replaced with 0.0 before, and the log file alone recorded the change.
- Each value the regression pipeline fills or removes without a request (a missing feature value filled with the column mean, a column removed) is now listed with the result under "Values changed by DiGiTerra", in `manifest.json` (`data_checks.repairs`) and in the model card.
- The heuristic that exchanged the feature scaler and the target scaler after training is removed. The scalers are stored as the pipeline fitted them.

### Added

- The 90 percent prediction interval of a model fitted to the logarithm of the target is measured on the logarithm. The interval of a new row is the prediction divided and multiplied by one factor, so the lower bound stays above 0. `manifest.json` records `uncertainty.scale`.
- Text longer than 60 characters wraps inside its cell in the performance workbook, and the labels of the workbook have no colon at the end.
- A data check for a model fitted to the logarithm of the target. An R² below 0 in the units of the data gives the warning `log_back_transform`, which states that some converted predictions are far from the measured values.
- The AutoML settings panel states grouped folds when a group column is set, and the cross-validation sheet of the workbook has 6 decimal places.
- Target transform for regression. Target Transform under Scaling has the options None and Log (base 10). With Log, the model fits the logarithm of the target, and the metrics, figures and predictions stay in the units of the data. A target at or below 0 stops the run with a message. The request field is `targetTransform`, and `manifest.json` records the value under `preprocessing.target_transform`.
- Values below a detection limit. A cell such as `<0.5` in an otherwise numeric column is replaced on upload with half the limit, the limit or 0, or is left as text. A cell such as `ND` becomes a blank. The upload summary, the run notes and `manifest.json` state the rule and the counts, and a file of new rows gets the rule of the training file.
- Group Column under Train/Test Split for the Simple and AutoML modes. All rows of one site or sample go to the same side of the split, and the AutoML model comparison and the hyperparameter search use grouped folds. The split note states which folds the search used.
- The performance workbook has the full feature names, the class names on the confusion matrix, and column widths that fit the cell text.
- `scripts/oat/oat_e1_features.py` is a one-at-a-time test of the settings added on 2026-12-19. The script changes one setting from a base case, saves every output of each case, and checks base-run controls, a negative control and the expected response of each setting. The plan is `scripts/oat/E1_PLAN.txt`.
- The Preprocessing sheet of the performance workbook states the split of every run. A random split reads "Random split."
- Each test run has its own temporary app folder.
- Tests for these additions are in `tests/unit/test_features_2026_12_19.py` and `tests/unit/test_excel_labels.py`.
- Data checks for six cases that trained with no finding. A feature that is a monotonic copy of the target (rank correlation of 0.999 or more) blocks the run, and 0.95 or more gives a warning. Values that are infinite or larger than 1e100 block the run, and the message names each column. Warnings report rows that are almost equal to another row, more features than training rows, a strongly right-skewed positive target, and a training R² more than 0.3 above the test R².

### Fixed

- In the built desktop app, a hyperparameter search or a cross-validation started worker processes, and each worker opened another DiGiTerra window. The built app now runs these steps in one process unless `DIGITERRA_JOB_CORES` sets a number, and the entry point calls `multiprocessing.freeze_support()`.
- The Inference page states the values below a detection limit that were replaced in the new rows, and Model Preprocessing repeats the note of the upload.
- The Preprocessing sheet of the performance workbook had two labels with no value. The stratify row reads "None" and the `train_groups` row is removed.
- A run that failed during training left the progress indicator on the page, because the script that hides the indicator stopped with a reference error. The indicator is now hidden and the message is shown.
- `regression_partial_dependence.png` was a copy of the feature importance figure. The file is no longer written; `partial_dependence.png` is the partial dependence figure.
- The partial dependence figure named the features of the bottom row only, and the x axes were in scaled units. Every panel now has the feature name, and the axis shows the units of the data. The y axis of a regression with a scaled target was also in scaled units and now shows target units.
- The predicted-against-measured density figure drew almost no cells for a small test set (3 cells for 89 rows). The bin count now follows the row count.
- `ruff check`, `ruff format --check` and `scripts/check_language.py` pass again, so the CI workflow can pass on this branch.

## [0.1.1] - not released; included in 0.2.0

Found by a test of 2026-12-18 that installed the repository in a new environment, reran the verification scripts, and sent about 100 malformed or unusual inputs to the routes. Regression tests are in `tests/unit/test_fixes_2026_12_18.py`.

### Security

- The bundle signature covered `model.skops` only, so a bundle whose `manifest.json` was edited (seed, data hash, metrics or versions) still imported. Bundle format 3 also signs the run record: a second HMAC-SHA256 over the manifest in canonical JSON. Import refuses a record that does not verify, a record without the signature, and a format 2 bundle. A format 2 bundle can still be scored with `scripts/score_bundle.py --trust-unsigned`.
- The Dockerfile and Helm chart did not set `DIGITERRA_PROFILE`, so a container started in the desktop profile with no identity check, CSRF token, or rate limit. Both now set `server`. The Helm chart adds `DIGITERRA_TRUSTED_PROXIES`, `DIGITERRA_AUTH_HEADER`, and `existingSecret` for secrets, and the probes use a new `/health` route that needs no identity.
- Every response now has Content-Security-Policy, X-Content-Type-Options, X-Frame-Options, Referrer-Policy, and Permissions-Policy headers.
- A request under `URL_PREFIX` paid the rate-limit cost of a page view for `/process`, `/predict`, and `/upload`. The prefix is now removed before the cost is set.
- CI runs `pip-audit` on the pinned requirements, and Dependabot opens weekly update pull requests.
- The Helm chart sets CPU and memory requests and limits, and `values.yaml` says why `replicaCount` stays at 1.
- Werkzeug 3.1.8 is raised to 3.1.9 for advisory PYSEC-2026-4312 (`safe_join` and Windows device names), which applies to `send_from_directory` in the Windows build.

### Fixed

- `/predict` answered 500 with the estimator's message when a feature column of the new file contained text or a blank. The route now answers 400 and names the column and the file rows.
- `/preprocess` answered 500 for a column selection sent as text. A selection that is text, a fraction, a bool, negative or outside the file is now refused with 400. A negative index was accepted before and counted from the last column.
- `/process` passed a seed of "x", -1 or 2^40 to the run, which stopped with a Python or scikit-learn message. The seed is now checked before the run starts (a whole number from 0 to 2^32 - 1, or blank).
- An unknown `crossValidationType` ran K-fold cross-validation without a message. The value is now checked against the types the two pages offer. A blank value means no cross-validation, as the classic page intends.
- A regression target with one value trained and reported R² of 1.000 on the training and test rows. A constant target is now a blocking data check, as is a classification target with one class.
- A numeric target with more than 20 distinct values on more than a fifth of the rows, run as classification, fitted and then stopped in the plotting step with an index error. The data checks now stop the run first and name Regression or binning as the choices.
- On a file of 5 rows, the one-to-one leakage check blocked the run, because every column with distinct values maps one to one onto any target. The check now needs each value of the column to occur twice on average.
- A CSV saved by Excel in Windows-1252 was refused with a decode error, and a semicolon-separated CSV was read as one column. The reader now falls back from UTF-8 to Windows-1252, and detects a semicolon, tab or bar separator and a decimal comma.
- `scripts/rerun_bundle.py` compares the metrics at the precision the run recorded them, and now states that precision in the result line.

### Changed

- CI installs a Chromium with Playwright and runs the browser and axe-core accessibility tests with `DIGITERRA_REQUIRE_BROWSER=1`, so a skipped browser test fails the job. Before this change both browser test files skipped in every CI run. Playwright is in `requirements-dev.txt` and axe-core in `package.json`. `tests/integration/test_browser_advanced.py` reads `DIGITERRA_CHROMIUM`.
- `requires-python` is `>=3.11,<3.13`, the versions CI tests.
- `CONTRIBUTING.md` states where to report a problem and ask a question, and the repository has issue forms for both. `scripts/README.md` lists all 15 scripts.

## [0.1.0] - 2026-09-27

### Fixed

Found while writing the guide of 2026-09-25 (`docs/digiterra_guide_2026-09-25.html`); regression tests in `tests/unit/test_fixes_2026_09_25.py` and `tests/integration/test_browser_guided.py`.

- The guided page sent `useTransformer` "No", so the pipelines kept numeric predictors only and dropped text predictors without a message. On `penguins.csv` the model read four columns while the data-check line reported six predictors. The page now sends the text predictors to the transformer, which one-hot encodes them, and `model.features` in the manifest names all six.
- `scripts/score_bundle.py` pointed the application support directory at a temporary one, so the installation's key file was not found and every bundle was refused unless `DIGITERRA_BUNDLE_KEY` was set. Only the output directory is temporary now. The test suite did not see the fault because `tests/conftest.py` sets `DIGITERRA_APP_SUPPORT_DIR` for every subprocess; the new test clears the variables and places the key where a user's installation keeps it.
- `scripts/score_bundle.py` wrote the prediction and probability columns only. The script now passes the recorded novelty detector, conformal interval and model type to the same prediction function as the web app, and writes `novelty_score`, `novel_row`, `out_of_range_columns` and, for regression, `lower_90` and `upper_90`. Its output for `examples/penguins_new.csv` matched the web app's `predictions.csv` in every column.
- The guided hyperparameter table was editable for 20 of 67 models, and for `Linear` the typed values did not reach the estimator. The page now sends the values by their scikit-learn names as `estimatorParams`, and the regression, classification and clustering pipelines set them on the estimator the trainer built (`python_scripts/estimator_params.py`, wrappers such as `MultiOutputRegressor` take them on the inner estimator). `/models` marks all 67 models editable and `/model-defaults/<name>` reads every model's parameters from its scikit-learn class. A name the estimator does not have stops the run with a message that names it.
- The Default column of the guided hyperparameter table showed scikit-learn's defaults, while a blank field leaves the value the trainer sets, and 42 of 67 trainers set at least one value other than scikit-learn's (`docs/trainer_defaults_2026-09-25.json`, written by `scripts/compare_trainer_defaults.py`). For 21 of the 67 the difference goes beyond the run seed as `random_state`; some differ only in form (1 for 1.0), and others change the model, such as `loss` absolute_error for the gradient boosting regressor, `max_features` "sqrt" for the random forest regressor, and `max_iter` 10000 for both MLPs. `/model-defaults/<name>` now reads the defaults from the estimator the trainer builds from an empty form (`built_estimator` in `python_scripts/estimator_params.py`, which stops each pipeline at its first line, before any fit) and shows "run seed" for a `random_state` taken from the run.
- Every trainer now falls back to scikit-learn's own default for a parameter the form leaves blank (`python_scripts/models/defaults.py`, `sk_default`), so an empty form fits the estimator scikit-learn would build. The one exception is `random_state`, which takes the run seed so that a run reproduces. `docs/trainer_defaults_2026-09-25b.json` records 0 of 67 trainers with a value other than scikit-learn's beyond `random_state`, against 21 of 67 before. Results change for the models whose defaults changed: the gradient boosting regressor (loss squared_error, was absolute_error), random forest and extra trees regressors (max_features 1.0, was sqrt), both MLPs (max_iter 200, was 10000), spectral clustering (n_clusters 8, was 3), bisecting k-means (init random, was k-means++), MiniBatch k-means (n_init auto, was 3), LinearSVR and LinearSVC (dual auto, was True), and RANSAC, Bagging, HistGradientBoosting, RidgeCV, TheilSen, logistic regression, SVC, NuSVC and gradient boosting classification, whose previous values matched scikit-learn's behavior in a different form. The previous values stay available: typed in the guided table, or on the classic page's Advanced form, whose gradient boosting loss list now starts at squared_error, whose LinearSVR and LinearSVC dual lists offer auto, and whose MiniBatch k-means n_init field accepts auto.
- The classic page's Advanced form values whose names are the estimator's own parameters now reach the estimator when the non-required options are switched on, also for trainers that do not read them (LinearSVR `dual`, MiniBatch k-means `n_init`). An Advanced submission with the non-required options off sends `nonreq` false and is unchanged.
- The guided page takes the look of the classic page: the green header with the logo, white panels on the off-white page, green primary buttons, and Arial type. The selected mode and step use the deep green so that white text keeps its contrast; axe-core reports no serious violation. The help buttons are gone: the words of each label take a dotted underline and open the explanation on hover, keyboard focus of the control opens the same explanation, and Escape closes it.
- Polynomial and Perceptron train. Both were registered without a trainer and skipped by every sweep. Polynomial regression is `PolynomialRegression` (`python_scripts/models/regression_models/train_polynomial.py`), PolynomialFeatures followed by LinearRegression with flat parameters (degree 2 by default, the PolynomialFeatures default). Perceptron is a classifier; the old `train_perceptron` had the regression signature and failed on every numeric target, and the new one (`python_scripts/models/classify_models/train_perceptron.py`) goes through the classification pipeline with scikit-learn's defaults. Both are offered on the classic page's Simple and Advanced lists and in the guided page's model list.
- A Birch model is now written to a bundle. skops refuses the Birch type, whose fitted tree links nodes in both directions, so the artifact contains `BirchCentroids` (`python_scripts/reporting/birch_centroids.py`): the subcluster centers, their squared norms, the subcluster labels, the fitted labels and the Birch parameters. `BirchCentroids.predict` makes the same call as `Birch.predict` and returned the same labels in the round trip. A loaded Birch model cannot be refitted incrementally with partial_fit, because the tree is not kept.
- `docs/documentation.md` names `DIGITERRA_CHROMIUM`, which the browser tests read, so `tests/unit/test_docs.py` passes.
- RF, ExtraTrees and Bagging retrained on an Apple silicon Mac and on x86_64 Linux gave different trees from bitwise-identical data, seeds and package versions (first-eight predictions in the round-trip records differ by up to 3.6 percent). The cause is fused multiply-add in the arm64 build of scikit-learn: a build with `-ffp-contract=off` on the Mac matches Linux in all 15 model and depth settings tested, and a control build with the default compiler options matches the Mac wheel. Each platform repeats its own result, and a model read from a bundle predicts the same values on both. Depth limits reduce the differences and do not remove them, so the scikit-learn defaults stay (`docs/tree_platform_difference_2026-09-25`). `scripts/rerun_bundle.py` named package drift but not a platform change, so such a rerun reported changed metrics with no reason given. The manifest now records `system` and `machine`, `scripts/rerun_bundle.py` prints a note when either differs from the recorded run (reading older bundles from the platform string) and adds `platform_change` to its JSON, the model card states what retraining reproduces, `scripts/check_artifact_roundtrip.py` records the processor type, and `scripts/compare_roundtrip_records.py` classes the differences between two round-trip records. Tests in `tests/unit/test_platform_2026_09_25.py`. The reproducibility standard is conformance to the official scikit-learn on the machine that runs DiGiTerra, so the app keeps the unmodified scikit-learn release rather than a build that makes the Mac agree with Linux; `tests/unit/test_sklearn_conformance.py` requires the RF, ExtraTrees, Bagging and DecisionTree fits of a DiGiTerra run to equal plain scikit-learn fits on the same matrix, node for node.
- Choosing the same column for the pairplot's X and Y failed with "Pairplot update failed: The server could not complete that request", because the plotted frame had a duplicated column name. The same column now draws its histogram. Pairplot and exploration messages went to `#errorDiv`, which is in the Modeling form, so the message appeared on the Modeling page after the user had left Data Exploration; they now appear in the pairplot panel and above the exploration results. A change of X or Y made while a pairplot was being drawn was dropped, which left the image out of step with the selects; the plot is now redrawn for the latest pair. Tests in `tests/unit/test_fixes_2026_09_25b.py` and `tests/integration/test_browser_advanced.py`.
- The MLP classifier on `penguins.csv` reported "Result not available after training completed". The progress reached 100 before the run wrote its record (manifest, model card, the memory check, the session file), and the progress stream waited about 2 seconds for the result; that step took 1.35 seconds for the MLP in the container (not measured on the Mac where the error appeared). The progress now reaches 100 after that step, and the stream waits up to `DIGITERRA_RESULT_WAIT_SECONDS` (120 by default) for the result.

Adversarial review of 2026-09-24 (three reviewers, one each on the routes, the pipeline and the browser side; every item below was reproduced before it was fixed, and each has a regression test in `tests/unit/test_review_2026_09_24.py`, `tests/unit/test_bundle.py` or the browser suites)

- Artifact loading: the type allowlist was a prefix test that admitted `builtins.eval`, and the loader handed skops the file's own type list as trusted, so a crafted `model.skops` ran code on load (behind the bundle signature on import, and with no signature at all in the disk session store). The allowlist is now the exact set of type names from a census of every registered estimator (`python_scripts/reporting/artifact_allowlist.txt`, written by `scripts/artifact_type_census.py`), skops is given that list and never the file's, and the disk session store signs its objects file at save and verifies it at load with the installation key.
- The guided page's default run failed for 14 of its models: a model with no editable table sent no hyperparameters and `get_model_kwargs` passed `n_estimators=None` and the like to the trainer. None keys are now dropped in both modes; the sweep script reads the private form that keeps them.
- Mean, median and mode fills included the target column, so a made-up target was trained on and scored as truth. The target is never filled; rows with a blank target are dropped.
- Binary ROC AUC scored the string labels against the second probability column, which inverted the AUC whenever the string order differed from the class order, and average precision failed on string labels and was silently omitted. Both score the estimator's positive class; the precision-recall plot gets the same positive class.
- IQR and z-score outlier removal read the one-hot columns and deleted every training row of a category under 25 percent. Binary columns are skipped by those rules.
- With feature selection on, the novelty score was never written at prediction time (shape mismatch caught and logged). Novelty is scored on the pre-selection frame by column name.
- Cross-validation ran on a different frame than the model: a deferred mean or median fill was not applied (an estimator that refuses NaN failed after the model trained), only the first of several targets was scored, and a grouped or time-ordered split plan was ignored in favour of shuffled folds (a grouped holdout of R2 -2.2 came with a CV of 0.95). CV now imputes inside each fold, scores every target, and uses GroupKFold or TimeSeriesSplit on the plan's column.
- Seed 0 was replaced by a random seed; a cleared seed, decimal-places or folds field on the guided page was sent as 0 (seed 0, no decimals, a blocked run). Seed 0 is a seed; a cleared field is sent as null and takes the default; folds are checked only when cross-validation is on.
- GaussianMixture never received the seed. GradientBoosting `warm_start` was inverted.
- "Fill with the mode" did nothing and the rows were dropped. Mode is now a deferred fill fitted on the training rows. "Remove rows with zeros" removed only rows that were zero in every scoped column; it removes a row with a zero in any of them.
- A numeric column chosen for one-hot encoding was listed twice and raised a duplicate-column error.
- Guided page: hyperparameters whose scikit-learn default is None were sent as strings (`max_depth: "3"`); integer fields truncated 2.5 to 2 and 0.5 to 0; stratifying by the target was silently dropped; two quick model changes could leave the hyperparameter table of the first model under the second; Escape did not close a tooltip opened by keyboard focus; a failed model list or a dead progress stream left the page without a message; a failed column read after a good upload was reported as an upload failure.
- The AutoML page said a blank model would be chosen by AutoML and the page sent a random forest. A blank model now compares the candidate set by cross-validation over several seeds and trains the one that scores best; the fold scores are drawn as one box per candidate (`model_comparison.png`), and the result says whether the winner is separable from the runner-up.
- Two workbook routes returned raw exception text; a spreadsheet cell starting with `= + - @` is written as text.

### Added

- Inference page: a predictor-spread figure, one box per predictor for the training rows (filled) and the rows being predicted (hatched), with rows the novelty detector marked drawn as points. The training spread is recorded by every pipeline (`training_predictor_spread.json`).
- AutoML: candidate model comparison (`python_scripts/preprocessing/model_comparison.py`).
- `scripts/adversarial_check.py`: every probe of the review as a script, with `docs/adversarial_check_2026-09-24.json` as its record; `scripts/artifact_type_census.py` writes the artifact allowlist.

Model training and inference

- Cross-validation reported RMSE and MAE with a negative sign. The summary now receives the scoring map and undoes the `neg_` prefix.
- Inference with feature selection on failed because the frame was subset before the scaler ran. Scaling now runs first, against `X_scaler.feature_names_in_`.
- Feature importance charts labeled the pre-selection column list. The artifact now records the columns the model was fit on.
- A regression run's `y_scaler` stayed in session storage and inverse-transformed the cluster labels of the next run. Non-regression runs clear the scaler, and inference checks the recorded `_digiterra_problem_type`.
- Classification with a numeric target failed because the ordinal vocabulary used `str(v)` while `y_test` kept the numeric dtype. Both sides are strings now.
- `y` was not realigned after `dropna`, so a residual NaN produced an inconsistent sample count. Both supervised pipelines realign.
- Stratify-by-bins raised `KeyError` on a hardcoded column name. The pipeline records the column the split used.
- Clustering reported a `best_k` from a silhouette sweep that the fitted model did not use, and computed agglomerative centroids at that k. `best_k` is the cluster count of the fit, and centroids come from the labels.
- Precision and recall were swapped in the fallback precision-recall curve.
- Permutation importance scored unscaled targets against a model that predicts in scaled space.
- Hyperparameter search ran twice because the fitted search object was refit.
- The run seed now reaches the random forest classifier, ElasticNet, IsolationForest, feature-selection estimators, silhouette sweep, search `random_state`, and SHAP sampling. Search CV folds are shuffled.
- Mean and median imputation, and mean or median replacement of zeros, were computed over the whole file before the train/test split, so test rows informed training values. `preprocess_data` now records those columns in a `FillPlan` (`python_scripts/preprocessing/split_fill.py`); each pipeline fits the plan on its training rows after the split, applies the same values to the test rows, and the fitted values are stored and reused at inference. Constant fills and row drops still happen before the split. The `fillna(inplace=True)` chained assignment, a silent no-op under copy-on-write, is gone.
- The regression pipeline computed the per-bin evaluation table and then returned an empty string in its place, so the "quantile Bin Results" sheet was never written. The bin labels a user types were parsed and discarded; they now name the rows of that table.
- RadiusNeighborsRegressor returned NaN for a row with no training row inside the radius. Such a row now takes the value of its nearest training row, and the model records how many rows that was.
- 67 of 67 offered estimators train from an empty hyperparameter form (`scripts/train_every_model.py`): `gamma=None` in the four SVM trainers, an empty MLP `hidden_layer_sizes`, the `n_alphas` argument removed in scikit-learn 1.9, `n_jobs` on PassiveAggressiveRegressor, and `eta0=0` on SGDClassifier. Perceptron, a classifier registered as a regressor, is a rejected entry like Polynomial.
- `prediction()` in `python_scripts/helpers.py` used the scaler's `feature_names_in_` array in a boolean `or`, which raises for more than one column, so `/predict` returned 500 for every scaled regression model. `tests/unit/test_inference.py` runs `/predict` after a regression run with and without a scaler, a random forest, a classifier, and k-means.
- The fitted preprocessor's group-map step was a closure and could not be pickled. `apply_group_map` in `python_scripts/preprocessing/utilities.py` is a module-level function with the maps passed as `kw_args`.

Web layer

- The CSV reader takes the column count from the header and caps the rows it parses at the cell budget, so a file over the limit is refused without being parsed into memory first, and the parsed frame is refused above `DIGITERRA_MAX_FRAME_MB`. The served body limit is 32 MB and the cell budget 5,000,000.
- The training request is validated in the request handler, before a thread exists, and `core/jobs.py` allows one run per session and `DIGITERRA_MAX_CONCURRENT_TRAINING` across the process. A request past either returns 429.
- The container runs gunicorn with one worker process and eight threads. An open progress stream no longer blocks other requests; `scripts/check_stream_starvation.py` measures both worker classes. A stream ends after 15 minutes without an error payload so the browser reconnects.
- The output sweep skips a session with a run in flight, refreshes a directory's age as it is used, and runs on a timer rather than only when a new session cookie is issued.
- Uploaded CSVs are removed from disk once parsed, in both the upload and prediction routes, and session output directories older than `DIGITERRA_STALE_SESSION_HOURS` (default 24) are swept when a new session is issued.
- A frame above `DIGITERRA_MAX_CELLS` cells (default 25,000,000) is rejected before it is stored; the default request-body limit is 64 MB for a served deployment, and `desktop_app.py` raises both for local use.
- `testSize`, cross-validation folds, search folds, and search iterations are bounded server-side (`core/constants.py`), and the UI inputs state the same ranges. An out-of-range value ends the run with an error instead of scheduling unbounded work.
- A progress stream answers only the browser session that started the run.
- `reset_session_scope` tolerated a token reused by the second teardown of a streamed response; it now clears the scope instead of raising.
- `GET /progress/<id>` created a tracker for any id and kept an SSE stream open for an hour. An unknown id now returns 404, and trackers are capped at 256.
- A failed training deleted the stored error with the tracker, so the client waited at a spinner until the timeout. `ProgressTracker.fail()` moves progress to the terminal value and keeps the result.
- Generated files had fixed names in one shared directory. Each session now writes to a subdirectory selected through `config.set_session_scope`, which the request and the training thread both set.
- Session cookies the server did not issue are replaced.
- The session store is bounded (32 sessions by default) and lock-guarded.
- `MAX_CONTENT_LENGTH` is set, so an oversized body is rejected before the save.
- Error handlers return JSON, so a 500 is not an HTML page the client cannot parse.
- The stratify-by-target guard accepted `[2]` and any `outputType` value.
- Desktop `save_file` accepted an absolute path from page JavaScript.
- `DIGITERRA_DEBUG=1` did nothing because `basicConfig` ran without `force=True` after the Flask app had configured logging.

Frontend

- 178 Advanced-mode controls did not respond because `templates/index.html` had 259 duplicate ids and `getElementById` returned the hidden Simple-mode twin. The Advanced copies use the `advanced*` naming and `getModeScopedElement()` resolves by mode.
- 41 hyperparameter field groups were inside a panel every code path hides. They are in the Advanced section and the unused panel is removed.
- 12 Perceptron reads used `document.getElementById('')`, and one SGD branch read an undeclared `nJobs`.
- ESLint did not extend `eslint:recommended`, so `no-undef` was off. `npm run lint` builds the bundle and lints the split files and the bundle. `npm run check-bundle` fails when the committed bundle has drifted.

### Added

- Data checks before training (`python_scripts/preprocessing/guardrails.py`): a feature identical or near-identical to the target, the target listed as a feature, a categorical column that maps one-to-one onto the class, constant and identifier columns, heavy missingness, duplicate rows, class imbalance, and too few rows for the requested split or folds. Blocking findings stop the run with the reasons unless the request sets `allowUnsafe` (Advanced, Data Checks); every finding is returned as `data_checks` and shown above the result.
- A baseline scored on the same validation rows (`python_scripts/preprocessing/baseline.py`): the training mean for regression, the most common class for classification. The result says whether the model beats it.
- Time-ordered and grouped holdouts (`python_scripts/preprocessing/splitting.py`; Advanced, Train/Test Split). Excel (`.xlsx`, `.xlsm`) and Parquet input; `GET /download/predictions.xlsx`.
- A run record per training run: `manifest.json` and `model_card.html` in the session directory, with the SHA-256 of the uploaded bytes, the request, seed, estimator and parameters, preprocessing and split, metrics, baseline, data checks, and package versions (`python_scripts/reporting/bundle.py`). `GET /export-bundle` zips the record with the fitted objects and the artifact hash. `POST /import-bundle` loads a bundle for `/predict` and is off unless `DIGITERRA_ALLOW_BUNDLE_IMPORT` is set; the desktop launcher sets it.
- `scripts/score_bundle.py` scores a new file from a bundle without the web app. `scripts/rerun_bundle.py` checks the data hash, replays the recorded request, and compares the metrics.
- Progress-stream slots: one stream per run and `DIGITERRA_MAX_CONCURRENT_STREAMS` (4) across the process, 429 past either. A process-wide budget for uploaded data, `DIGITERRA_MAX_TOTAL_FRAME_MB` (1024), evicting idle sessions first and refusing with 429 when only sessions with running jobs remain. Searches and feature-selection forests use `cpu_count // DIGITERRA_MAX_CONCURRENT_TRAINING` cores, or `DIGITERRA_JOB_CORES`.
- Bundles are signed with HMAC-SHA256 under the installation's key (`DIGITERRA_BUNDLE_KEY`, or `bundle_signing.key` generated in the app support directory); import verifies the signature before unpickling and refuses unsigned, altered, or foreign bundles. `scripts/score_bundle.py --trust-unsigned` is the command-line escape.
- Excel and Parquet files are measured before they are opened: zip member count, inflation ratio, and total inflated size for workbooks; row-group byte sizes from the footer for Parquet, which is then read in batches up to the row cap. `core.helpers.estimate_decoded_bytes` feeds the same numbers to the session budget before the parse, and fitted objects count toward the budget after each run. The desktop launcher sets limits at the scale of one machine instead of disabling them.
- The data-check override is a server-side switch (`DIGITERRA_ALLOW_UNSAFE_OVERRIDE`, on in the desktop launcher), requires `allowUnsafeReason`, and labels a forced run in the result, manifest, and model card.
- A column selection that is not of the form `A-D` or `A-D,F,H` is refused in the browser with the offending value named; the server's fallback message states the file's column range in letters.
- One bounded zip preflight (`core.helpers.preflight_zip`) serves both the workbook reader and the bundle loader: allowed member names, member count, per-member and total decoded caps, inflation ratio, all from the central directory. `read_zip_member_bounded` streams each member and enforces the cap again, since a directory can lie. A bundle is bounded before its signature can be checked, because the signature is over bytes that must first be read.
- A fitted model is charged against the memory budget with `admit_model` after the fit; when it does not fit, the objects are dropped and the result says inference is unavailable rather than the run being discarded. The counting sink that measures the model lacked `tell`, so the previous release measured nothing.
- The Documentation view is styled after the corrplotpy comparison page: an evergreen masthead over a contour map drawn from a fixed seed by `scripts/make_doc_banner.py`, warm off-white paper, a contents box, forest-green headings, plum links, Helvetica for text and Consolas for code, and journal-style tables. Every rule is scoped to the view, so the rest of the application is unchanged.
- The Modeling page is arranged as a narrative, in the manner of KBase: a Data panel and a searchable model catalog in a left rail, and the run drawn as five numbered steps (Data, Preprocessing, Model setup, Run, Results) that advance as it proceeds. Choosing a model in the catalog sets the mode's model select. `static/js/narrative.js` builds the layout by moving the existing mode sections into a grid, so every control keeps its element id and its listeners, and reads the catalog from the model `<select>` elements so it cannot drift from the registry.
- The Data panel names the shape the server measured (rows by columns), and the run strip shows the stages the server reports as they run, so the page states what a run is doing rather than only that it is running.
- A deployment profile (`DIGITERRA_PROFILE`): `desktop`, the default, asks for no identity, no CSRF token, and no rate limit; `server` requires all three, and each still answers to its own variable. Identity is delegated to a reverse proxy through `DIGITERRA_AUTH_HEADER`, read only from an address in `DIGITERRA_TRUSTED_PROXIES`, with `DIGITERRA_SHARED_SECRET` for a deployment that has no such proxy. CSRF is a double-submit token that `static/js/core.js` echoes from every request. The rate limit is a token bucket per identity or address, where a run costs ten times a page view.
- Model artifacts are written with `skops` instead of joblib: the objects are stored as data with their types named, and loading builds only the types on an allowlist, so a bundle no longer executes what its file says. Bundle format is `digiterra-bundle/2` with `model.skops`; an older bundle's pickle is read only when `DIGITERRA_ALLOW_LEGACY_PICKLE` is set. `scripts/check_artifact_roundtrip.py` checks every registered estimator writes, reads, and predicts the same.
- `core/worker.py` runs a step in a child process under `RLIMIT_AS` and a wall clock, which is the control a budget measured inside the allocating process cannot be. Parsing goes through it under the server profile.
- A failed Excel export lost a completed classification run, because that call was the only one of the three not wrapped. It is wrapped now, as the regression and clustering exports already were.
- Session contents live behind a backend: in memory as before, or one directory per session on disk, written atomically, which lets more than one worker serve a deployment and lets a session outlive a restart. The mapping records that it has changed and is written at the end of a request and at the end of a run.
- A training queue in SQLite (`core/queue.py`): where runs wait for each other, a full slot answers 202 with a position instead of 429, `GET /queue/<id>` says where a run stands, a freed slot starts the oldest waiting run, and a job whose worker stopped returns to the queue rather than sitting as running.
- MIT license.
- This changelog.
- Makefile with `install`, `dev`, `lint`, `test`, `check`, and `build-bundle` targets.
- ruff configuration in `pyproject.toml` and a CI matrix over Python 3.11 and 3.12.

### Changed

- `requirements.txt` pins every package to the version recorded by `pip freeze`. `requests` is removed because nothing imports it.
- `docs/SECURITY_REVIEW.md` describes the current upload, download, and session handling.
- `docs/HANDOFF.md`, `docs/SOFTWARE_ALIGNMENT.md`, `docs/ARCHITECTURE_RECOMMENDATIONS.md`, and `docs/CLEANUP_CHECKLIST.md` are removed. The still-true content is in `docs/documentation.md` and `CONTRIBUTING.md`.
- Helm chart `appVersion` is 0.1.0, and `image.repository` has no default.
