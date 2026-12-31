# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.2] - 2026-12-31

### Added

- A data warning names each class of the target that has training rows and no test rows, because the scores do not show how well the model predicts such a class. Before, a file with 2 rows of one class and 198 of the other could show an accuracy and a macro F1 of 1.000 from a test set without the small class. The run record has these classes in `baseline.classes_not_in_test`.

### Changed

- The text of the application, its messages, the README, and the documentation has plainer sentences, and each list has a comma before its last item. No setting, calculation, or file format changed.
- `README.md` has a download link for each system near the top. The names of the four installer files have no version, so that each link opens the file of the newest release.
- The main page of the repository has fewer files. The optional packages are in `requirements/` (`pip install -r requirements/boost.txt`, `requirements/nn.txt`, `requirements/dev.txt`), the npm files in `scripts/frontend/`, this changelog in `docs/`, and the Docker ignore list beside the Dockerfile. The Makefile is gone, and `.github/CONTRIBUTING.md` lists the commands.
- The first page has a disclaimer of the authors above the one of the Department of Energy, and the Documentation page has the same text: results can have errors, errors can be reported on GitHub, decisions should be verified with a collaborator, and the authors are not liable.
- The report, the model card, the workbooks, and the Graphics PDF use the names of the pages for models, settings, scores, and plots, and the decimal places of the run. A negative number in the report, the model card, and the result pages has a minus sign, a small number has a power of ten, and a score of the test rows says "test" in place of "validation". The scores, the column names, and `manifest.json` are the same as before.
- The report and the model card end with the citation and the disclaimer of the authors, and the workbooks and the Graphics PDF name the version of DiGiTerra.
- scikit-learn is raised from 1.9.0 to 1.9.1 and XlsxWriter from 3.2.9 to 3.3.7. scikit-learn 1.9.1 changed the covariance of Linear and Quadratic Discriminant Analysis, so a new run of these two models can give class probabilities that differ from 0.4.1 by up to about 0.01. In the comparison, 66 other models gave the same predictions. A model file of version 0.4.1 keeps its predictions.
- The application gives the same behavior on pandas 2.3.3 and pandas 3.1.2: IDs with a zero in front stay text, a joined column of numbers is read as numbers, and a zero in a column of whole numbers can be replaced with a value that has a fraction.
- pandas is raised from 2.3.3 to 3.1.2. pandas 3 reads the decimals of a CSV file exactly, where pandas 2.3.3 was often off in the last digit, so predictions differed from 0.4.1 by less than 1e-10 in the comparison of the models. A model file of version 0.4.1 opens and gives the same predictions.
- `run_history.csv` starts with a byte order mark, so that Excel on Windows can read "R²" in its header.
- In the dark theme, the logos of the first page have no white panel behind them, and the lettering of the ORISE and NETL logos is light.

### Removed

- Records and notes that nothing in the repository uses: the sweep records of 2026-09-25, the round-trip record of 2026-09-04, the comparison outputs from before the fixes of 2026-09-24, `docs/NOTEBOOK.md`, `docs/RERUN_LOG.md`, the plans in `scripts/oat`, and an unused logo. Tag v0.4.1 has the files.

## [0.4.1] - 2026-12-31

### Added

- Upload and View File, the new name of the Upload page, shows the uploaded table as a sheet under the upload area, with the letter, the name and the type of each column. The page stays open after an upload, and a later click on the page shows the sheet again. Before, the application opened Data Exploration, and a click on Upload offered only a restart.
- The sheet marks the columns and cells that a person can check, such as whole numbers that may be codes, values below a detection limit, -999, dates, mixed text, and blanks. The line under the sheet has the reason.
- A menu in the header of a column changes its type to Number, Category, or Text, and Undo takes the change back. Number and Category are the category setting of Model Preprocessing, so each page shows a change that was made on the other one. A text column with the type Number keeps the numbers, also with a unit such as "501 gpm", and the page states how many other cells become blank before the table changes. A prediction file and `scripts/score_bundle.py` read the column in the same way.
- `python desktop_app.py` opens the default browser on a Linux computer that has no window library, such as Red Hat Enterprise Linux. Shared models and the file limits are those of the desktop window. `python desktop_app.py --browser` does so on every system. The README has the install steps for Red Hat Enterprise Linux.
- `python desktop_app.py --add-to-menu` puts DiGiTerra in the application menu of a Linux desktop.
- `build/build_redhat.sh` makes an application for Red Hat Enterprise Linux 9 and 10, AlmaLinux, and Rocky Linux that has its own window library. It starts with a double-click, needs no Python and no install, and puts itself in the application menu.
- On Linux the window has the DiGiTerra icon, and the browser tab of both pages has it on every system.
- A setup file for Windows, a disk image for macOS, and packages for Red Hat Enterprise Linux and Ubuntu install DiGiTerra without Python. The Windows setup needs no administrator. `docs/BUILD_INSTRUCTIONS.md` has the build scripts, and the workflow Installers builds and checks the files.
- The application has a square icon on every system: the axe logo in white on the green contour map of the banner. Before, the macOS application had the icon of the build tool.
- The applications for Windows and macOS contain the licenses of their packages.
- Inference on New Data shows graphics for a model opened from a model file: the new rows on the training range of each feature, the predictions, and predicted against measured values when the new file has measured values. The model file still has no training rows.

### Changed

These defaults changed, so a run with the settings of the start page can give another result than in 0.4.0. A model file or a run record of an earlier version keeps its own settings.

- The default Alpha of Lasso, Elastic Net, LassoLars and Quantile Regressor is 0.01. The earlier default, 1, set every coefficient to 0 on scaled data, so the model predicted one value for every row. A data warning names this case when a run has it.
- The guided page has a setting for scaling below the model. It starts with the standard scaler for models that compare or penalize features by size, such as SVM, k-nearest neighbors, Lasso and k-means, and without a scaler for the others. Before, the simple mode of that page never scaled.
- AutoML keeps all training rows. Outlier removal is a setting beside the intensity and starts at None. Before, Medium and Long removed about 10 percent of the training rows with Isolation Forest, which in a record of river flow were mostly the floods.
- A feature column with dates, or with text that differs in almost every row, such as a sample name, stays out of the model until its type is changed. Model Preprocessing names the columns that the models skip. Before, each different value became a column of its own. The guided page leaves such columns out of its proposed features.
- Guided classification keeps about the same proportion of each class in the training and test rows, as the main page does. Before, the split ignored the classes, so the scores of the same settings can differ. Full has the target as the default of Stratify by.
- The guided page has the header and the sidebar of the main page. The sidebar has the steps, the button that continues, the file, and the choices of the run with an edit link for those on the page. Before, the steps were buttons in a plain header.
- The Tutorial has a new recording of the Penguins example, with the current pages.
- The zip button in the sidebar is called Download Latest Results (.zip) and is closer to the button that continues.
- Blanks and zeros on Data Exploration asks for the action first and then for the columns, and the labels and choices are short enough to fit their boxes.
- Columns to explore on Data Exploration can be picked from a list, like the columns of Model Preprocessing.
- The header Δ (Training − Test) of the Performance table stays on one line.
- The downloads under Performance are on one line, and Share This Model is at the end of the heading.
- The file of Share This Model says how to open it. The model card in the file starts with the version of DiGiTerra, the steps, the sender code, and the columns that new rows need.
- The summary in Open a Shared Model shows the note, the target, and the sender. The scores, the columns, and the trusted list open on a click.
- A line over the downloads of a run says that Download Latest Results (.zip) has all of them except Model ZIP.
- Model Preprocessing asks for the action for blanks and zeros first and then for the columns, like Data Exploration. The starting settings are the same.
- Runs of this session has one line for each run, with its settings in the last column. The table scrolls sideways inside the results panel, and the model stays in view.
- The description of each model in Advanced is one short line, and the explanations of the settings on both pages have plainer wording. C has its meaning in its label, such as C (Error Penalty), and the hidden layers of a neural network are named Layer 1, Layer 2 and Layer 3.
- A setting is on the page only when it applies. Advanced and the guided page show the number of features, the split column, the number of iterations and the number of folds for the choices that use them. Feature selection, hyperparameter search and cross-validation are not shown for clustering, which does not use them, and a line at the bottom of the card states the reason.
- Model Preprocessing and Advanced have shorter labels, one label column and one line for each setting, and Target Transform is shown for regression only.
- Scores by Group is the new name of Scores by Group Column, and the boxes of the split settings start at the same edge as the boxes above them.
- Units and decimal places in Advanced are always on the page, as in Simple, and the switch above them is gone.
- Task on the guided page is a list, like Model below it, and the hyperparameters have no frame of their own and a short note under the table.
- The guided page asks about values below a detection limit only when the uploaded file has some.
- Runs of this session and the guided page use the model names of the model list, and a list of clustering runs has no empty columns.
- The data warning about removed rows states the reason, such as a blank in a feature or target column.
- The choice of the curve in What If is above the chart.
- Replace, beside the file name, asks about replacing the file and not about a restart.
- Few removed or duplicate rows are a note in the results, and no longer a data warning. The warning stays when the cleaning removes more than 5 percent of the rows or more than half of one class, and when duplicates could be more than 5 percent of the test rows. The report, the model card and the run record state the counts in both cases.
- The data warnings of a run are a table on both pages, with the name of each warning in a yellow first column. The table opens from a line with the number of warnings, such as Data warnings (2).
- The flow chart on the Documentation page has the page names, steps and colors of version 0.4.1.

### Fixed

- The classic page is easier to use with a keyboard and a screen reader. The restart window takes the focus and closes with Escape, Tab stays inside the share window and the enlarged graphic, and a download is one Tab stop. The start, the stages and the end of a run are announced once, and each graphic has a description with the plot, the model and the target. `docs/ACCESSIBILITY.md` lists the gaps that remain.
- Text and the edges of fields have more contrast on both pages. The headings of Advanced Options were black on dark gray in the dark theme.
- Data Exploration names the columns that it leaves out because of values below a detection limit, such as <0.01, until a rule on Model Preprocessing replaces the values. Before, the columns were missing with no message on that page.
- The hint for the example file on Inference on New Data starts below the Upload button, not at the edge of its box.
- Download Latest Results (.zip) in the sidebar has the font of the button that continues, and the plain buttons of the guided page, such as Back and Predict, are as bold as its other buttons.
- Share This Model, Open a Shared Model and their part of the Documentation have shorter, plainer wording, with the same content and warnings.
- The progress of a run in Advanced and AutoML is below the Run button, and the page scrolls until the progress is in view. Before, it was below the whole form, where it was often off the screen.
- Opening AutoML leaves the cross-validation settings of Advanced as they were. Before, it turned on K-Fold with 5 folds there.
- The zip button in the sidebar no longer covers Inference on New Data on a page without a button that continues.
- Bold words in the definitions of Core Concepts stay in their sentence. Before, each one was on a line of its own, like a heading.
- A long column name in What If: Predict One Row breaks after an underscore. Before, it broke inside a word.
- The switch for units in Advanced mode keeps its width when it is on, and the unit field is below it.
- A row of units under the header, such as mg/L, stops a run with a message that names the row. Before, a blank target cell in that row hid the problem, and every measurement was read as a category.
- Numbers such as -999 that repeat far from the other values are named after an upload, on Model Preprocessing and in the data warnings. A new setting, Codes for missing values, reads them as blanks in the run and in a prediction file. They stay numbers unless this is selected. When the run leaves out rows with a blank in any column, the codes of columns that the model does not read count too. A code in the column that splits, stratifies or groups the rows also counts as a blank.
- A data warning states that rows with dates were split at random, and names the time-ordered split.
- The warning on repeated samples also covers whole-number names with uneven counts, such as families of 1 to 10 animals.
- The page names the sheet that was read when a workbook has more than one sheet.
- A feature column of whole numbers is a number by default on Model Preprocessing, also when it has 50 or fewer different values. Before, the page read such a column as categories, which lowered the scores of a measurement such as sulfate in a small table, and a change of the features set that choice again. A choice of categories for codes, such as the number of a site, now stays, and the sentence on the page states the choice.
- Selecting Yes for text columns on Model Preprocessing, after No and a change of the feature columns, fills the field with the text columns. Before, the field stayed empty.
- A join that leaves out the row of the last value below a detection limit, such as <30, or of the last cell with other text, reads the column as numbers. Before, the column stayed text, and a run left it out or read each number as a category.
- The column for a stratified split follows a new classification target. Before, the split kept the column of the earlier target.
- On Windows, DiGiTerra ends when its window is closed in the first moments of a start. Before, it could stay open without a window.
- The cross-validation table on the results page shows a score of 0. Before, the cell was empty. The scores have the names of the workbook, such as "Precision (weighted)", and the number of decimal places of the run, also in the report.
- The report shows a cross-validation score without a limit as inf or -inf. Before, the cell was empty.
- A prediction states how many rows of the file have no prediction, because the training run leaves out rows with a blank or a zero. The predictions file then starts with the column `file_row`, the row in the uploaded file. Before, the rows were missing with no word.
- The guided page shows the notes of a prediction, such as values outside the training range, and a True/False column goes into the model there. Before, the page left both out.
- A data warning states that a model stopped at its iteration limit before it converged, and names the limit. Before, only the log had this.
- The three buttons on the welcome page have one size and one border.
- A 1 in max_features or max_samples means all features or all rows where the default is 1.0, and the page shows that default as 1.0, also in the Hyperparameters table of the results. Before, the page showed 1, and a typed 1 trained with one feature or one row.
- The hyperparameter table on the results page names the model inside a run with several targets, such as SVR. Before, that cell was empty.
- A model that stops because few training rows are left gets a message that states the number of rows. Before, the message had only the words of the library.
- The cross-validation summary counts a fold with one test row as a fold without R², and not as a fold without a fit.
- Stop ends the worker processes of a hyperparameter search at once. Before, they went on with every fit that was left, and the next search waited behind them, for an SVM without a scaler up to hours. Two searches at the same time no longer wait for each other, and closing DiGiTerra ends a search too.
- With past-value columns, a time-ordered split, and a forecast of one step, a training row at the time of the first test row is left out, as with several steps. Before, it stayed in the training rows, although its target was not measured when the first test forecast was made. This concerns files with two or more sites.
- After Restart in one tab, a graphic or a download that is selected in another tab gives a sentence with the reason. Before, the picture was broken.
- RANSAC with as many features as training rows states the reason and three remedies. Before, the page showed the text of scikit-learn about `min_samples`.
- On Linux, the memory of DiGiTerra stays low after many runs. Before, it rose to about 1.8 GB after 30 runs on a small table.
- A stratified split with fewer test or training rows than groups is made without the column, with a data warning that says so. Before, the run stopped with a message of scikit-learn.
- When a support vector machine finds no boundary, the message names Nu for NuSVC, and the scaler or C for the other models. Before, it named large values also for a file with scaled columns.
- In Advanced, the Run button works again only when the run ends. Before, it worked after one second, and a second click removed the progress and the result of the run that was going on.
- After a new file, a join, or a change of the past-value columns, Data Exploration is empty until Evaluate is selected. Before, it still showed the graphics, tables and downloads of the earlier file.
- A hyperparameter search of an SVM sets a limit of 10,000,000 iterations for each fit, and a data warning names the remedy when the selected model stopped there. Before, a search without a scaler, also one that AutoML started, could go on for hours with no hint. A fit that converges below the limit is unchanged.
- A test set of one row gives N/A as the test R², with a data warning that states the reason. Before, the score was "nan". The warning about a small test set counts the rows after the cleaning and the split.
- A file can be uploaded, joined or used for a prediction after another program removed the folder for uploads. Before, this failed until the next start.
- Code for This Run removes the same rows as the run when a selected text column that is not encoded has blanks. Before, the code kept these rows and gave other scores.
- The report leaves out the spread of RMSE and MAE over several targets when one of the scores has no limit. Before, it showed nan.
- Test Scores by Group shows a score without a limit as inf or -inf. Before, the page said that all measured values of the group are equal.
- A cluster run with few training rows no longer stops while it calculates the suggested number of clusters.
- A run with fewer training rows than clusters, or with one class left in training, gets a message that states the reason and what to change.
- The overfitting warning needs a training R² above 0. A model that follows neither the training rows nor the test rows no longer gets it.
- The report of Download Results So Far (ZIP) has the uploaded file and its exploration also when the session has an opened shared model. Before, both sections said "Not applicable".
- The zip of a page that shows a run has that run and the file it read, also when another tab has opened a new file since. Before, the zip was about the new file and had no result of the run.
- Before a new file or an example replaces a table that has changed types, selected columns, graphics, or model results, a question names them. The table can stay, and the results can be saved first. A first upload, or a table without such work, gets no question.
- A file that is dropped beside the file field has no effect. Before, a browser could open it in place of the page.
- The welcome screen, opened with the logo, keeps the table on the page, as its question says. Before, the pages said that no data was loaded.
- An upload clears the results of the earlier file from the page. Before, the scores and plots of the earlier file stood beside the name of the new one.
- Run starts when a hidden field of another model has a refused value. Before, the button did nothing and no message showed. A refused value in a closed region opens that region.
- Messages about Decimal places, the seed, the folds, Test Size and a split without a column use the names on the page.
- A clustering run leaves out feature selection, hyperparameter search and cross-validation that were selected before for another kind of model. Before, the results named these settings although the page did not show them.
- The results of Select From Model state no requested number of features, because that method does not use one.
- A Split Column letter that the file does not have gets a message that names the column. Before, the message was in the words of the library.
- A Huber or Quantile Regressor model that finds no result, Multinomial or Complement Naive Bayes with negative feature values, Quadratic Discriminant Analysis with a copied feature, and a tree model with a value above about 3.4e38 stop with a message that states the reason and what to change. Before, the page showed the text of scikit-learn.
- With Matching rows only, the details of the match in Join a second file say that the joined table leaves out the rows with no match, and count the rows of that choice. Before, they said that the added columns are blank in these rows.

## [0.4.0] - 2026-12-28

### Changed

- The box Data checks is now Data warning, or Data warnings with more than one, on the results page, the guided page, the model card, the workbook and the documentation. The messages in the box and the notes on the pages are joined into longer sentences.
- "Join a second file" and "Forecast from past values" are last on Data Exploration, under the closed line "For advanced users". The line is open when one of the two is in use.
- The learning curve names its axis "Number of training rows" and its lines "Training rows" and "Validation rows". The checkbox is "Plot the curve".
- A label or a table heading breaks before a short parenthesis and not inside it. The labels of the split settings stay on one line.
- Every Excel file has one look: Arial 10, bold header cells on light gray, a frozen header row or label column, and columns as wide as their longest cell. Numbers keep their full value. Before, the results workbook, the exploration statistics, the cross-validation workbook and the predictions had different fonts and headers, and two of them had narrow columns.
- The labels of the workbooks name scores in words, such as "Precision (macro)" for `precision_macro`. The scores of the test rows are labeled Test in place of Validation, and Training R² and Test R² replace Training Score and Validation Score. The sheet "quantile Bin Results" is now "Quantile Bin Results". Cell positions are unchanged.
- Every Excel file opens on the sheet About This File. Its first cell says "Includes the most recent settings and results, not everything explored.", and the lines below name the data file, the model and the time in UTC. An upload of such a file reads the sheet after it. A script that reads the first sheet of a downloaded workbook needs the name of the sheet, such as "Predictions".
- The title of a graphic from Simple mode ends in "(DiGiTerra)". Before, it ended in "(DiGiTerra Simple Modeling)", which was cut off in lists and small pictures.
- The Visualization stage of a run shows a percentage for each finished figure, and for each row of the SHAP summary. Before, the stage stayed at 10 percent until every figure was finished.
- Text in the desktop application can be selected and copied with Ctrl+C or Cmd+C. Code for this run has the button Copy All Code on its title line.
- Inference shows Open a Shared Model only when no model was trained in the session. The button on the welcome screen opens a model file at any time.
- A message that names a column shows the name as code, as in "The column `sex` is in text format". A column of few different whole numbers, such as codes 1 and 2, gets a sentence of its own and is no longer called text.
- The color column of the Sample Map moves no point. Before, a numeric color column was left out of the map columns, so the PCA or t-SNE map changed with the color. Columns to explore sets the map columns.
- A column of a CSV, TSV or Excel file stays text when a cell is a whole number with a zero in front, such as the site ID 007. Before, the reader made the number 7 of that cell, so 007 and 7 were one ID. The upload names such columns in a note on Data Exploration. Numbers such as 0, 0.5 and 0.05 stay numbers. A model reads such a column as categories and not as numbers. In a prediction file, 007 is the number 7 for a model that has numbers in the column, also for a model file of an earlier version. A model with such IDs as categories predicts after the model file is opened again, and the record of the file names the column a category.
- Data Exploration shows the notes of an upload. Before, the page wrote the notes into a card that is not drawn. The rule for repeated values of Join a Second File is on the page only when a value repeats. The Baseline line of a run and the score table round the same number. The arrow of Predict another file no longer overlaps the label.
- NumPy is pinned at 2.4.6 in place of 1.26.4, and Python 3.13 is supported together with 3.11 and 3.12. An existing environment needs `pip install -r requirements.txt` again. All 69 models trained and reloaded with NumPy 2.4.6 on Linux, and the first eight predictions of each model agreed with the NumPy 1.26.4 values within a relative difference of 1.4e-13. A model file saved by version 0.3.0 loads.
- `cryptography` 51.0.1 is a new dependency, for the signature of shared model files.

### Added

All pages

- Download Results So Far (ZIP) in the left sidebar saves the workbooks, tables, plots and code of the most recent settings and results, with a report in one PDF. The report has one section for each page of the app, in plain tables and plots, and a page that was not used says "Not applicable for this evaluation in DiGiTerra" with the UTC time. The zip has the LaTeX source of the report too. The uploaded file is not in the zip, and the predictions file has the rows of the file that was predicted. The guided page has the same link. Route: `GET /download/results.zip`.
- Cite, next to Documentation and on the guided page, shows how to cite DiGiTerra with the version in use and the Zenodo DOI for all versions, and has a button that copies the citation. The welcome screen shows the citation above the disclaimer.

Data Exploration

- Join a Second File adds the columns of a second file to the uploaded table on 1 to 5 pairs of matching columns. The page counts the rows with a match before the join and asks for a rule when a matching value is in more than one row of the second file. Joined Table CSV saves the result, and the run record lists the two files and the settings of the join. Routes: `POST /join/check` and `POST /join/apply`.
- Forecast from past values adds the earlier readings of a column, and means of earlier readings, as new feature columns for a table of repeated readings. The lookup is by time and within one site, so a gap in the record gives a blank. Simple and AutoML runs of such a table test on the latest rows, and the results compare the model with repeating the last value. A prediction file gets one more row for each site at the next time when every feature is a past-value, site, or time column.
- Sample Map draws the rows of the file in two dimensions, as a PCA or a t-SNE map of the standardized numeric columns, colored by one column. The figure, the coordinates, and the PCA weights are downloads. Route: `POST /sample-map`.

Results

- A 95 percent range for each test score, from 2,000 resamples of the test rows, or of whole groups with a Group Column. A test set of fewer than 10 rows or 5 groups has no range.
- A table of the test rows with the largest errors or a wrong class, and `test_row_predictions.csv` with all test rows.
- Scores by Group Column on Model Preprocessing, for the test scores of each value of one column, such as each site.
- Learning Curve on Model Preprocessing, which plots the cross-validated score for 5 sizes of the training set.
- Every setting has a hover explanation. About 60 settings had none, such as Shrinking, Dual, Covariance Type and Connectivity.
- A table of the finished runs of the session, and `run_history.csv` with the settings of each run.
- Code for this run, a closed region at the end of the results with Python code for the run (pandas and scikit-learn), to copy or download. A test compares the scores of the code with the scores of DiGiTerra to 8 decimals for 55 regression and classification models. For a run with a setting that the code does not cover, such as hyperparameter search, feature selection, or a joined table, the region lists the setting. Route: `GET /run-code`.

Models

- Optional LightGBM and CatBoost models in Advanced mode, with `pip install -r requirements-boost.txt`. DiGiTerra computes predictions from a copy of the fitted trees, so a model file opens without the add-on. `docs/boosting_addon_comparison_2026-12-24/` compares the add-on models with the base models on 14 tables.
- Optional neural network models in Advanced mode, a dense network and a residual network, with `pip install -r requirements-nn.txt` (PyTorch). `docs/NEURAL_NETWORKS.md` has the settings and a comparison with the other models.
- TabICL 2 in Advanced mode, a pretrained model for tables, for regression and for classification (`tabicl` 2.2.1 in `requirements-nn.txt`). DiGiTerra does not train weights for TabICL. A prediction reads the training rows of the run, so the model file contains the training rows and no weights, and the run states this. The first run downloads the weights file of its task (about 110 MB, BSD 3-Clause) from huggingface.co at a fixed revision, and a weights file with another SHA-256 is not read. `DIGITERRA_TABICL_WEIGHTS` names a folder with the weights files for a computer with no connection. A TabICL run takes at most 5,000 training rows and 100,000 training cells. In the comparison of `docs/NEURAL_NETWORKS.md`, TabICL 2 scored above the best tree model in 37 of 58 runs with default settings. `scripts/oat/oat_e16_tabicl.py` (plan `E16_PLAN.txt`) tests the model one item at a time.
- Desktop applications have the 69 base models. The build files exclude PyTorch, LightGBM, and CatBoost.

Inference and model files

- Share This Model on the results page saves a model file for another person. The dialog lists the contents of the file and states the count of training rows inside the model for the models that contain such rows.
- Open a Shared Model on the welcome screen opens a model file with no data uploaded. A summary shows the target, scores, baseline, data check messages, and columns that a prediction file needs, before the model is opened. Inference has a blank template for the prediction file.
- The desktop application opens a model file from another copy of DiGiTerra, which version 0.3.0 refused. `DIGITERRA_ALLOW_OTHER_BUNDLES` allows this on a server.
- A shared model file has the signature of the sender (Ed25519). The recipient can compare the sender code by phone or in person and add the sender to a trusted list. A file that was changed after the signature is refused.
- What If: Predict One Row on the Inference page predicts one row from sliders and number fields, with the 90 percent interval or class probabilities, and draws the prediction across the range of one column. Routes: `GET /what-if` and `POST /what-if`. A slider at the smallest or the largest value of its column is inside the range, and a page that shows the columns of an earlier model reads the columns again.
- A regression prediction outside the measured range of the target in the model development file gets a one-sentence warning, for a prediction file and in What If.
- The run record lists each feature column with its range or categories (`inputs`), each target (`outputs`), and the SHA-256 hash of each file in the zip (`members`).
- A prediction file has the column `unseen_category_columns` when a row has a category that the training rows do not have. The encoder reads such a value as none of its categories, and version 0.3.0 had no warning.

Tests

- One-at-a-time sensitivity tests of the new features (`scripts/oat/`, experiments E7 to E16).

### Fixed

- A run of RANSAC or OPTICS shows its results on the page. Before, also in version 0.3.0, the run ended and the page kept waiting, because an infinite setting is not valid JSON. The settings table and the saved record show the setting as `inf`, and the model keeps the number.
- Categorical Naive Bayes with the Quantile scaler uses that scaler. In versions 0.2.2 and 0.3.0 the run used MinMax and the records stated Quantile, so the predictions can change.
- The settings lists offer only choices that a run can fit. Removed are `callable` of K-Nearest, `auto` and `full` of KMeans, `friedman_mse` of the Decision Tree Regressor, `quantile` of the Histogram Gradient Boosting Regressor and `interior-point` of the Quantile Regressor. Connectivity of Agglomerative, Compute Labels of MiniBatch KMeans and Loss Function of the Histogram Gradient Boosting Classifier are gone too. HDBSCAN offers the algorithms of scikit-learn 1.9.
- Max Features of the Gradient Boosting Regressor takes a number. Before, the run refused each number.
- A choice that needs another setting too, such as the penalty `l1` with the solver `lbfgs`, gets a message that names that setting. So does a class of one row in Quadratic Discriminant Analysis. A blank hidden layer before a filled one stops the run with a message, where the later size had become the earlier layer.
- Code for this run reads the file by its own name, as in "site data (final).csv". Before, the code had the name of the records, "site_data_final.csv". The code of Categorical Naive Bayes keeps new values in the training range, as the run does.
- The hover texts say what each setting does, and no longer only its default. The figure and the text of the Documentation tab agree with the application.
- A category column that is not a selected feature stays out of the model, and a note names it. In versions 0.2.2 and 0.3.0 the model read such a column with no note, so the scores of a run with such a column change. The category columns of an earlier file or of earlier features no longer stay in the field.
- The results offer only the graphics that the run has. Before, a clustering run always offered four, and a graphic that did not exist, such as PCA (Test) of DBSCAN, was a broken picture.
- A column that is typed twice counts once. Before, the run stopped with "Expected unique column names".
- A model with an encoded feature of True, False and blanks predicts a file after it is opened from its model file. A prediction file can have True and False or 1 and 0 in the column.
- "Remove rows with zeros" keeps the rows in which an encoded feature is False or has the category 0. In versions 0.2.2 and 0.3.0 these rows were removed for each choice of columns, so a run of 100 rows could train on 50 and miss a category. Only zeros of columns with measured numbers count now.
- The results of a run stand in the panel of the mode and the target type of that run. Before, the page read both from its controls when the run ended, so a regression result could stand in the clustering panel. The mode is locked from the start of a run, and Code for this run is also shown when another tab was open as the run ended.
- Advanced mode shows the settings of every model. Before, 16 of the 24 classifiers had a settings panel that stayed hidden, so a run used the starting values, and the Perceptron classifier had no fields in any mode.
- In Advanced mode, the main settings of Polynomial, both MLP models, SVC, K-Means, Agglomerative, and Gaussian Mixture are on the Advanced form. Before, a run took them from the Simple form, which Advanced mode does not show. A run with a changed value on that form has other scores now.
- "More options" of both MLP models starts with the values of scikit-learn: Beta 1 0.9, Momentum 0.9, Power T 0.5, Validation Fraction 0.1, and Batch Size `auto`. Four of them were a tenth of these values. An MLP run with "More options" open has other scores now.
- AutoML sends only the settings that its page shows. Before, a value typed on the hidden Advanced form went into an AutoML run. The page also stated a separate cross-validation that did not run. It states now that the 5 folds are inside the search, and that a clustering run uses no feature selection, search, or cross-validation.
- The gamma value reaches SVM and SVC models with the sigmoid kernel. The class weights of a classifier can be typed as a dictionary, such as `{0: 1, 1: 5}`. The minimum number of categories of Categorical Naive Bayes reaches the model. The "C" field of Nu-SVC is gone, because that model has no such setting. The choice "precomputed" is gone from the kernel of SVM and SVC and the affinity of Affinity Propagation, because it needs a table of similarities and stopped each run.
- A hyperparameter search tries only as many neighbors as the smallest fold has rows. Before, a K-Nearest search on few rows stopped with "Expected n_neighbors <= n_samples_fit". A search with more folds than a class has rows stops with a sentence that states both numbers.
- The fold scores of RMSE and MAE are positive in the cross-validation workbook, as in its summary. They had the minus sign that scikit-learn uses inside a search.
- A new file with other column names clears the fields with column letters. Before, a category column of the earlier file could go into the model with no message, or the run stopped with "index 11 is out of bounds". Letters of category and stratify columns that the file does not have are refused with a sentence.
- After a change of the target type or the model in Advanced mode, the page shows only the settings of the current model.
- A Birch model with a category column predicts after it is opened from its model file. The answer was HTTP 500, also in version 0.3.0.
- The welcome screen shows the whole disclaimer. Before, the last lines were outside a window of 1366 x 768. The logos stand directly under the buttons, and a line above the citation asks for one.
- The per-class sheets of the results workbook show each class name as written in the file. Before, the class `wet-2a` was "Wet-2A" on one sheet and "WET-2A" on another, and an underscore became a space.
- What If predicts a row of a model with an encoded True/False feature. Before, it refused each row with "The row has text where the model expects numbers". The prediction of a file was not affected.
- A selected True/False feature that is not encoded gets the note of the text columns, which the model does not read. In versions 0.2.2 and 0.3.0 the model left the feature out and no note stated it.
- A graphic that cannot be drawn no longer ends the run, for example a histogram of a model that did not converge. The run keeps the model, the scores and the other graphics, a note names the graphic, and a picture in its place states that it was not drawn. Before, such a run was lost.
- A prediction file with measured classes is scored on the class names of the model. Classes such as 001 and 010 keep their zeros. Before, they were read as numbers, and a blank cell in the class column of one of the two files made class 1 differ from class 1.0, so the accuracy of the file read 0. The predictions do not change.
- A run keeps its trained model and its test scores when cross-validation fails in every fold. The results state that cross-validation gave no scores, and why. In versions 0.2.2 and 0.3.0 the whole run ended with an error.
- An Excel column of True, False and blank cells is read as True and False, as in a CSV file. Before, it became 1.0 and 0.0.
- A regression run with a stratified type of cross-validation states plain K-Fold, the type that it uses. The scores do not change.
- The help of cross-validation on the guided page states that each fold repeats the replacement of zeros. A fit without a limit, a value of Nu that is too large and a score that is not defined have a plain message.
- Cross-validation and the learning curve use the rows of the run. In versions 0.2.2 and 0.3.0 a blank in a selected text column that the run does not encode, and so does not use, removed the row from both, and no text said so. The cross-validation scores and the curve of such a run change. The model, the test scores and the predictions stay the same.
- The zero setting leaves the target column of a classification run as it is, because a class number such as 0 is a name. In versions 0.2.2 and 0.3.0, Replace zeros with 0.01 gave class 0 the name 0.01, and Remove rows with zeros removed every row of class 0 when the setting covered the target. The scores of such a run can change.
- The zero setting leaves a feature that the run encodes as categories as it is. In versions 0.2.2 and 0.3.0, Replace zeros with the column mean or median turned category 0 of a column of 0 and 1 into category 1, so the feature was lost. The scores of such a run can change.
- Feature selection with an empty Number of Features (K) keeps 10 features, the number that the empty field shows. In versions 0.2.2 and 0.3.0 such a run used every feature, and no text said so. The scores of such a run can change. A number below 1 is refused with a message.
- The documentation states that Select From Model does not use Number of Features (K).
- Feature selection of a regression run with several targets reads all targets, and each target counts equally. In versions 0.2.2 and 0.3.0 it read the first target only, and no text said so. A feature that only a later target follows could be left out. The selected features, scores and predictions of such a run can change. Targets for Feature Selection, in Advanced and AutoML, has the option First target only, which selects as before. The results, the workbook, the model card, the run list and Code for this run state the choice. A run with one target is the same as before.
- Outlier handling with IQR or Z-Score leaves the encoded categories alone with each scaler. The rule that skips columns of 0 and 1 read the columns after scaling. In versions 0.2.2 and 0.3.0, with the Standard scaler, which is the preset, a category with less than 25 percent of the rows (IQR) or less than 10 percent (Z-Score) was read as an outlier. Cap erased such a category, and Remove removed its rows or stopped the run. The scores and predictions of a run with encoded categories and IQR or Z-Score can change. In one test table, the test R² with Cap was -0.22 and is now 1.00.
- Fill with 0 and Fill with 0.01 fill the blanks in training. In versions 0.2.2 and 0.3.0 the run removed these rows, and a prediction file was filled. The row counts, scores and predictions of a run with one of these two settings and a blank in a feature change.
- A prediction handles zeros and blanks in the order of the training run. Zeros are replaced or removed first, and blanks get the mean, median or mode after that. In versions 0.2.2 and 0.3.0 a prediction filled the blanks first. A blank filled with a median of 0 was then replaced as if it were a zero of the file. The predictions change for a column whose mean, median or mode is 0, in a run with both settings. The scores of the run are the same. The statistics of Data Exploration use the same order.
- A setting for zeros or blanks in the target columns only no longer changes the feature columns of a prediction file. In versions 0.2.2 and 0.3.0 the setting was applied to the features of new rows, although training had not changed them. The predictions of rows with a zero or a blank in a feature change.
- The measured target in a prediction file stays as it is in the file. In versions 0.2.2 and 0.3.0, with the setting for all columns, a blank measurement was filled and then scored as a measurement, and a row with a blank target could be left without a prediction. Each row now gets a prediction. The score uses the rows with a measured value, and the page states their number and the number of rows left out.
- Cross-validation, the learning curve and the AutoML comparison of models replace zeros with the mean or median in each fold, as the run does. In versions 0.2.2 and 0.3.0 the folds had the zeros of the file. The cross-validation table of a run with this setting changes, and AutoML can choose another model. The other scores of a run with a chosen model are the same.
- A blank in a feature that the fill setting does not cover, such as an encoded category, removes the row from cross-validation and the learning curve, as it does from the run. Before, the folds kept the row.
- The cross-validation scores of a classification run are on the results page, in the model card and in the workbook, and the workbook lists the selected features. Before, only the downloaded cross-validation file had the scores.
- A row with a blank target is no longer counted as a class named "nan" in the warnings about small classes.
- A classification target of True and False with a blank cell, or with fractions such as 0.5 and 1.5 as classes, can be cross-validated. Before, the run stopped with "Unknown label type".
- An ID such as 007 that is text in an Excel file keeps its zeros, as in a CSV file. Before, the reader made the number 7 of it. A number that Excel only shows as 007 is still the number 7.
- A Bayesian search reports the settings of the chosen model. In versions 0.2.2 and 0.3.0 the page, the model card and the workbook showed the settings of the search instead.
- The combined graphic of the second and each later target is on the results page. In versions 0.2.2 and 0.3.0 its place was empty.
- A category that gives the name of another column, such as the category A of `site` beside a column `site_A`, no longer stops the run. The encoded column gets the name `site_A (category)`.
- The Model Card opens inside the window of the desktop application, with a Save button. Before, the default browser opened and showed "404 Not Found". The link on the guided page opens a tab of its own in a browser, so the results stay on the page.
- Closing the application on Windows during a LightGBM or CatBoost fit leaves no temporary folder. A folder with a file that is still open is removed at the next start. Before, such a folder stayed for a week.
- The names of saved Data Exploration files no longer repeat a word. An example is `dataexploration_graphics_…`.
- The legend of the ROC and precision-recall graphics states that a class is not in the test rows. Before, the legend showed "AUC=nan".
- The scores of a clustering run with one cluster, or with one row in each cluster, read "not defined (one cluster, or one row in each cluster)". Before, they read "nan", and a group split with few test rows could stop the run.
- Orthogonal Matching Pursuit with one feature and several targets is refused with the reason. Before, the run stopped with a message about the shapes of arrays.
- The desktop application has one window. Starting DiGiTerra while it is open brings the open window to the front, also when the window is minimized, and starts no second window or server. Before, each start opened another window, and two quick clicks during a slow start opened two. A crash leaves nothing that stops the next start. The browser version still opens in several tabs.
- A page shows only its own model. All tabs of a browser share one session with one model. After another tab trained or opened a model, Predict, the result files, the model file and a newly selected graphic of the first tab came from the new model, with no message. DiGiTerra now refuses these requests and states that the model of the session has changed. The guided page and the Save window of the desktop application have the same check.
- A file of Data Exploration, the joined table, and the graphics of a prediction are refused when a later request, as in another tab, wrote the file again. Before, the first tab got the file of the later request.
- Model Card, Model ZIP, Share This Model and the downloads of Data Exploration open when DiGiTerra runs under an address prefix (`URL_PREFIX`). Before, these links left out the prefix. The request that ends a run when the page closes left it out, too.
- Continue to Modeling shows under the button why the step is refused, as with no target column. Before, the message was in a closed panel, and the button appeared to do nothing. A message about a field in a closed panel opens the panel.
- Model Preprocessing shows why the check for blanks, zeros and text is refused. Before, the page stated that the selected columns have no blanks or zeros. The messages about a column that the file does not have name the column by its letter.
- What If, Predict and the model files wait for a run that has written its model and not yet its run record. Before, What If in another tab could read the new model in that moment, and showed its columns without ranges and a note that the table has changed.
- A new table clears the column selections of the session. Before, a script that sent `/upload` or `/past-values` and then `/process` without `/preprocess` trained the new table on the columns at the earlier positions.
- The results page of an Advanced or AutoML regression run with feature selection or outlier handling shows the graphics of the reported model. Such a run also fits a comparison model without those settings. In versions 0.2.0 to 0.3.0 the page showed the Predicted vs Actual, Test Residuals and SHAP Summary graphics of the comparison model beside the scores of the reported model. AutoML Medium, the preset setting, and AutoML Long have both settings. After such an AutoML run, the training graphic on Inference was also of the comparison model. The scores, the workbook, the Graphics PDF, the other graphics on the page and the predictions were of the reported model.
- A run is refused when the file of the session was changed in another tab after the page read its file. Before, the run trained the new file on the columns at the same positions, and the page showed the scores under the name of the earlier file. The requests of Data Exploration and Model Preprocessing have the same check.
- A date such as 03/05/2024 between 4 and 6 March, in a column with the day first, gets a note when the rows are otherwise in order of time. Before, the time-ordered split and the past values used 3 May with no note. The message about rows that share a time also names this cause.
- The hyperparameter search fits the feature scaler and the target scaler inside each of its folds, on the training rows of the fold. In versions 0.2.0 to 0.3.0 the scalers were fitted once on all training rows, so the rows that a fold scored had also set the scale. The fold scores of the search change, and a run can select other settings than before. The test rows were never part of the scaling. A run without a hyperparameter search or without a scaler is not affected. Feature selection and outlier handling still run once before the search, on all training rows.
- The hyperparameter search of Logistic Regression with three or more classes no longer tries the solver liblinear, which fits two classes only. In versions 0.2.2 and 0.3.0 the Bayesian search of such a run stopped with an error, and grid search and randomized search lost at least half of the settings. A grid search, and a randomized search with 16 or more iterations, choose the same setting as before. A randomized search with fewer iterations draws other settings, so its chosen setting can differ from version 0.3.0.
- The results and the run record state how many settings a hyperparameter search left out because a fit failed. Before, only the log had the count.
- An upload that stalls no longer keeps the session from training a model or opening another file.
- The desktop application saves the file as it was when the Save window opened, also when a second DiGiTerra window starts while the Save window is open. Before, the second window removed the copy after one minute, and the content of a newer run could be saved.
- Cross-validation and the learning curve of a run with a Group Column keep each group on one side of the folds that choose the settings, too. Before, the hyperparameter search inside each cross-validation fold, and the penalty search of Lasso CV, Ridge CV, Elastic Net CV, Lars CV and Lasso Lars CV inside each fold of both, had rows of one group on both sides. In a time-ordered run, the penalty search of these five models inside each cross-validation fold uses time-ordered folds. In such runs, the scores of the cross-validation table can differ from version 0.3.0. The model, its test scores and its predictions are the same.
- Requests that change the table of one session at the same moment, such as Forecast from past values in two tabs, run one after the other. Before, Remove could leave added columns in the table.
- The Save dialog of the desktop application saves the file as it was when the dialog opened. Before, a run that finished while the dialog was open replaced the content of the saved file.
- Two pair plots whose column names differ only in characters that a file name cannot have are two files. Before, the second graphic replaced the first.
- The ROC graphic of a classification with two classes has its curve. In versions 0.2.2 and 0.3.0 the graphic had only the line of chance when the classes were not 0 and 1, because the model is fitted on class numbers and the graphic compared them with the class names. The AUC in the results was right. The calibration curve and the permutation importance of such a run could have the same fault. The precision-recall graphic of three or more classes now has one curve for each class.
- Partial dependence of three or more classes has a line for each class. Before, the graphic had only the first class. A feature or a target that was scaled has ticks at round numbers of the data.
- The cluster size graphic has whole numbers on both axes. A legend shows a name that starts with an underscore. The correlation matrix of the PDF has no numbers in its cells above 30 columns.
- A page whose connection to the server ends during a long run connects again and shows the result. Before, a run of more than one hour could end with a message about the connection and no result.
- The message about a stopped run changes when that run has ended. A new run or a new file that is sent as soon as a result is on the page is no longer refused because the ended run is still closing. Route: `GET /run-slot`.
- The Save dialog of the desktop application starts in the Downloads folder that the system states, also when the folder was moved. A file name that is too long gets a sentence. Files of a save that did not finish, and folders of an add-on fit that Windows kept, are removed at the next start. The question of the close dialog on macOS has the button Close.
- Bin thresholds take decimals, such as 0,0.5,10,inf. Before, a decimal ended the run with an error. A split that could not keep the mix of the column that Stratify names says so in the data checks. Before, the rows were split without the column and no message.
- Files in UTF-16, such as the Unicode Text of Excel, are read. A file in an unknown encoding, a binary file, and a file whose header has another separator than its rows are refused with a sentence that names the cause.
- A column whose values are all smaller than 1e-38 gets a data check, because tree models read such values as 0.
- The minimum samples fields of the tree models take a share of the rows, such as 0.1, on every form.
- The column number in a message of Forecast from past values counts from 1. With several targets, the sentence that compares the model with the baseline accounts for the number of targets, so a model of noise is called better less often. A long file name takes three lines at most in Selections, and a model of an earlier run is listed under the data file.
- `build_windows.bat` replaces the application of an earlier build.
- Share This Model in the desktop application saves with the same Save dialog as the other files, states that the file was saved, and closes. Before, the dialog stayed open with no message, and Windows opened a download panel in the window.
- The welcome screen of a server that opens no model files has no Open a Shared Model button. Before, the button was there and did nothing.
- The Graphics PDF has the graphics of the trained model. The first page names the data file, the joined files and the target, and the learning curve and the graphics of the model comparison are in the PDF too. Before, the PDF of a regression run had only the plots of the target and the SHAP summary, a classification run had one page, and a clustering run had no PDF.
- Graphics that are drawn at the same time no longer mix. Before, Evaluate or a map during a run, or two runs of different sessions, could draw into the figure of the other one. A picture or a PDF page then had the data of the other session, or was blank. Each figure is now drawn, saved, and closed before the next one starts. The slow computations, such as the SHAP values, run at the same time as before.
- The SHAP values of a run no longer depend on another run at the same time.
- A save in the desktop application that fails, such as on a full disk, leaves the earlier file of that name as it was.
- A message with a folder that does not allow writing no longer shows the full path of the folder on the server.
- A direction character in a column name no longer reverses the rest of a message. A cell value in a message that equals a column name is no longer shown as a column.
- `POST /sample-map`, `POST /correlationMatrices`, and `POST /join/apply` answer an unusual list of columns with a message in place of a server error.
- Figures show column names and class names as they are written. Before, the text between two dollar signs was read as math, so a name such as `$\undefined$` ended the figure or the run with an error. A name such as `$K_d$`, which was drawn as math, now shows its dollar signs.
- A column name with a control character no longer ends Evaluate with a server error. The Excel files show a mark in place of the character. A pair plot of a column with a name of several hundred characters is saved under a shorter file name.
- The Performance XLSX and `run_history.csv` name the files that were joined to the table. Before, the two files named only the first file.
- Model ZIP and the blank template of a model file use the Save dialog of the desktop application, as the other downloads do. On Windows, the two links opened a download panel in the window.
- A save in the desktop application refuses a file that is set to read-only. On Windows, it also refuses a name that Windows reserves for a device, such as CON or AUX, and a name with a colon.
- An open hover explanation that lies over a button or a field no longer takes the click. The click closes the explanation and reaches the control under it.
- A time-ordered split says again how dates such as 03/04/2024 were read when no cell settles the order of day and month. Numbers such as 202401311400 get a note, and a prediction file without earlier readings is told to check the form of the dates.
- Join a Second File: joins sent at the same time in one session run one after the other, so the table has the columns of each join that the record lists. A long column name no longer widens the card past a narrow window.
- The order of day and month of a time column stays with the model, also in a shared model file. A prediction file with dates such as 03/02/2025 is read in the order of the training table, and a file in the other order stops with a message. The time-ordered split reads the order from every row of the table.
- A date is read in a stated set of forms (2024-01-31, 31/01/2024, 31.01.2024, 31 Jan 2024, with a time or a weekday). A cell of another form stops with a message and is not guessed. Dates such as 24/01/31 stop when the year position cannot be told, and numbers such as 31012024 stop.
- Forecast from past values stops when no row has an earlier reading for every new column, and for a time zone written as letters such as EST. An offset written +0530 or +05:30 counts as one offset, and the note on several offsets allows for a daylight-saving change. A time between readings that is too large gets its own message.
- Dates with the day first, such as 31/01/2024, 31.01.2024 and 31/01/24, are read in one order of day and month for the whole column, in Forecast from past values and in the time-ordered split. Before, each cell was read alone, so a past value could come from another day and the split could stop. A column with both orders stops with a message. When no date settles the order, the note of the page and of the split states the order that was used. The time-ordered split of version 0.3.0 and earlier read a column such as 03/04/2024 with the month first and gave no note.
- A time column of dates written as one number, such as 20240131, is read as dates in Forecast from past values.
- A prediction with a model whose record has unreadable past-value settings gives a message.
- The warning for repeated samples of one site also reads a column with more than 20 rows for one value, when the target is a measured number. A table of 12 sites with 40 rows for each site scored R² 0.87 with a random split and -0.46 with a split by site, and the run had no warning. A whole-number column that the target follows, such as an age, a month, a depth, or a year, no longer gets the warning.
- An upload, a join, or a request for past-value columns during a run is refused with a sentence and status 409. A second upload during a run put the feature ranges of the second file in the run record of the first file. A run sent while such a request is still reading its file is refused in the same way, so the check has no window in either order.
- Model Preprocessing and Open a Shared Model follow the same rule. Another rule for detection limits sent during a run put that rule in the result note and the run record, while the model file kept the rule of the run.
- With the run queue on (`DIGITERRA_QUEUE=1`), a session with a waiting run refuses these requests until the run ends or Stop is pressed, so the waiting run trains on the table that the request for the run named. A waiting run of one session no longer keeps the waiting runs of other sessions from starting.
- A JSON request body that is a list, text, a number, `true`, `NaN`, or nested too deeply gets status 400 and a sentence. Such a body answered 500 on `/what-if`, `/past-values`, `/sample-map`, and `/forget-sender`.
- `/download/` answers 404 for a name with a null byte and for a name longer than the file system takes. Both answered 500.
- A run whose name file `.last_run_id` is open in another program on Windows ends with the sentence for an open file, and the earlier results stay. The run ended with "[Errno 13] Permission denied".
- A regression run whose test set is one row is stopped by a data check. A table of three rows finished with a test R² of "nan".
- The results page states when the run record was not written, for example with `manifest.json` open in another program on Windows. The run reported no problem, and only the log had the line.
- Data Exploration states which file is open in another program when the Sample Map, the Evaluate button, or the pairplot cannot replace a file of an earlier result. On Windows the response was HTTP 500 with "[Errno 13] Permission denied" in the log while a spreadsheet program had `sample_map_pca_weights.csv` open.
- The Sample Map leaves out a column without a number and names the column. One such column gave the message "The map needs 2 or more numeric columns" for a file with three numeric columns. The message for too few map columns names the columns with one value.
- Join a Second File: a whole number of any size has one comparison rule, so 1000000000000000 equals 1000000000000000.0. The check states when a matching column has text with zeros in front, such as 007, which does not equal the number 7. Joined Table CSV writes a matching column of whole numbers without a decimal point. When another program has joined_table.csv open, the table goes to the next file name, or the page gives the reason for no file. The prediction message for a missing feature column names the join that added the column.
- Forecast from past values stops for a time column that has times with a time zone and times with no time zone, and names the zones. For times in several zones, the note names the zones. Before, such a column gave a wrong time between readings with no message.
- The time between readings of the `/past-values` request can have a unit, such as `15 min` or `1 d`. Other text gives a message that names the accepted forms.
- LightGBM and CatBoost fit in a worker process and are not loaded into the DiGiTerra process. On macOS with both optional installs, a LightGBM run after a network run ended the server with no message, and a network run after a LightGBM run did not return (three OpenMP libraries in one process: Homebrew for LightGBM, scikit-learn, PyTorch). The change was written on Linux and was not yet run on macOS at the time of this entry.
- On Windows, a LightGBM or CatBoost fit did not start and the run did not return (three Windows jobs of the test workflow ran to the 6 hour limit, and one Windows computer showed the same). The worker waited on its standard input to learn of the end of DiGiTerra, and that wait blocked the loading of NumPy in the worker. The worker now watches the id of the DiGiTerra process and reads no pipe. A worker that does not load its library within 300 seconds is ended with a message (DIGITERRA_ADDON_START_SECONDS sets another limit). The worker opens no console window.
- Stop and Restart end a LightGBM or CatBoost fit at once and free the training slot. The worker process also ends and removes its temporary folder, which contains the table of the run, when DiGiTerra is closed or ended. On Windows, a stopped CatBoost fit had used a core for 5 min 42 s and two runs after it were refused, and the folder stayed after the server ended. A fit inside a search with more than one process ends as the fit of any other model does.
- A worker that ends without a result is started once more. In cross-validation, a fold without a fit is counted in a row of the summary, and Mean and Std are of the folds that fit. The summary had NaN for every score, which the page could not read. A search states the number of candidates without a score in its progress line.
- A stopped run that has not ended after 5 minutes gets a message that states the time and the remedy (close and start DiGiTerra again). The message was "A stopped run is still finishing its current step" with no end. The limit on runs is unchanged.
- Four more kinds of malformed model file are refused when opened: gradient boosting with more trees per round than outputs, a support vector model with a false count array or kind, a histogram tree with no node, and a k-means model with a false thread count.
- A model file from another copy of DiGiTerra is read and asked for trial predictions in a separate process before the app loads the model. A fault ends that process, and the app refuses the file. `DIGITERRA_TRIAL_PREDICTION=0` turns the trial off.
- The run record states the class of the model in the file. A file whose model is of another class is refused.
- The summary of a model file states that the scores are the claim of the file when the sender is not verified.
- Reading a model file no longer imports the plotting library, so the trial process starts faster.
- More altered model files are refused: a forest that states more outputs than its trees, arrays that state more than the size limit (counted once for each place that names them), cluster centers or linear coefficients that are not numbers, and a model whose trial prediction runs out of memory.
- A model file whose run record has a part of the wrong kind is refused with a sentence. The session keeps the model and the result files that it had.
- `NaN` in the run record of a model file no longer reaches the answers that the page reads.
- A model file does not open during a run. The answer is HTTP 409 with the sentence that an upload during a run has.
- A K-Nearest or Radius Neighbors model with Algorithm `ball_tree`, the metric `manhattan` or `chebyshev`, or `p` other than 2 is written as a file that opens. Each copy refused such a file before.
- The setting for blanks on Data Exploration (column mean, column median, 0, or 0.01) reaches the descriptive statistics, the correlation matrices, and the pairplot. Versions 0.2.0 to 0.3.0 left the blanks in place, so the statistics and correlations were those of the file without a fill.
- The Model ZIP contains the results workbook `model_performance.xlsx`. The export of version 0.3.0 asked for a file name that no run writes.
- Elastic Net has its Alpha and l1 Ratio fields in Advanced mode. Advanced mode showed no field for this model, and a run used the values of the Simple form.
- Categorical Naive Bayes with scaling set to None finishes when a test row has a larger value than each training row. A value below 0, or of 100,000 or more, gives a message that names the column.
- A loaded model is checked for index arrays that point outside the model before a prediction. A malformed decision tree passed the list of allowed types and ended the process at prediction. The check is a list of known cases (`docs/SECURITY_REVIEW.md`).
- Text in a number column of a prediction file gives a message that names the column and the row when the model came from a file. The response was HTTP 500.
- `scripts/check_artifact_roundtrip.py` trains each model with the settings that `scripts/train_every_model.py` uses, and the exit code is 1 when a model does not train. At version 0.3.0 the script trained 62 of 69 models with exit code 0. The record of 2026-12-23 has 69 of 69 with equal predictions.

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
