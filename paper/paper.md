---
title: 'DiGiTerra: An interactive interface for machine learning model development'
tags:
  - Python
  - machine learning
  - graphical user interface
  - reproducibility
  - tabular data
authors:
  - name: Paige E. DiGirolamo
    orcid: 0009-0007-9028-3401
    equal-contrib: true
    affiliation: 1
  - name: Rowan R. Terra
    orcid: 0009-0001-3890-705X
    equal-contrib: true
    corresponding: true
    affiliation: "2, 3, 4"
  - name: Djuna M. Gulliver
    orcid: 0000-0003-4219-5849
    affiliation: 3
  - name: Nancy J. Trun
    orcid: 0000-0003-0149-3874
    affiliation: 2
affiliations:
  - name: Stevens Institute of Technology, Hoboken, NJ, United States
    index: 1
  - name: Duquesne University, Pittsburgh, PA, United States
    index: 2
  - name: United States Department of Energy, National Energy Technology Laboratory, Pittsburgh, PA, United States
    index: 3
  - name: Oak Ridge Institute for Science and Education, Oak Ridge, TN, United States
    index: 4
date: 3 October 2026
bibliography: paper.bib
---

# Summary

DiGiTerra is a graphical interface for data exploration and machine learning on tabular data, written for researchers who need a model but do not write code. A user uploads a CSV, Excel, or Parquet file, examines it through descriptive statistics and figures, selects columns, applies preprocessing, and trains a regression, classification, or clustering model. The application registers 69 estimators from scikit-learn, 33 for regression, 24 for classification, and 12 for clustering, and all hyperparameters that an estimator exposes can be edited. A guided page leads through four steps with a plain-language explanation of each control, and the classic page has Simple, Advanced, and AutoML modes. A fitted model can be applied to new rows. Each run writes a record of the input hash, random seed, requested settings, metrics, and the versions of Python and the core numerical packages, so the inputs and settings of a result can be checked after the session ends. DiGiTerra runs in a browser, build scripts package it as a desktop application for macOS, Windows, and Linux, and the source is released under the MIT license.

![One DiGiTerra run. The left lane is what the user does, the right lane is what the application does, and the band behind each group of steps marks the page it belongs to. A blocking data check stops the run before a model is fitted.](DiGiTerra_Figure1.png)

# Statement of need

Machine learning methods are widely adopted in scientific research [@kapoor2024reforms], yet a research group rarely has both the data and the expertise to apply the right method, and whether experimentalists can use these algorithms independently is still an open question [@greener2022guide]. Interfaces that require no code can lower that barrier, but the existing options force a trade between cost, approachability, and control. A second gap is provenance: reporting guidance for machine-learning-based science asks authors to describe the source of the data, the train-test split or cross-validation folds, and every model trained [@kapoor2024reforms]. An interface that trains a model without recording those facts leaves its user unable to meet that standard.

DiGiTerra was written for researchers, among them geochemistry and materials staff at the National Energy Technology Laboratory, who have tabular measurements and a prediction question but little programming practice. For these users a no-code tool has to fit a model with defaults, allow a setting to be changed when a default does not suit the data, stop a run when the data would make the result misleading, and record the run in the terms that the reporting guidance asks for.

# State of the field

Eleven no-code and low-code interfaces were read from their documentation on 24 September 2026 (`docs/competitor_survey_2026-09-24.txt`). Amazon SageMaker Canvas runs in the AWS cloud and bills for each hour a workspace is in use [@aws2025canvas], and Azure Machine Learning bills for the compute a run uses [@microsoft2025azureml]. RapidMiner AI Studio is now a Siemens product [@siemens2026rapidminer]. H2O-3 offers a no-code web interface, Flow, which its documentation marks as deprecated in favor of the Python and R clients [@h2o2026h2o3]. KNIME composes an analysis from processing nodes that pass data to each other [@fillbrunn2017knime], and Orange pairs a scripting library with a visual programming platform [@demsar2013orange]; in both, the analysis is a workflow of components. User interface design is fundamental to the success of interactive machine learning for non-experts [@dudley2018review], and the first Weka was built for the domain specialist [@holmes1994weka].

The surveyed tools differ from DiGiTerra in mode structure, per-model control, and provenance. RapidMiner and DataRobot [@datarobot2026] offer distinct novice and expert paths, Canvas and Azure add advanced settings to a default, and no free desktop tool documents either. Canvas and Azure offer no per-model hyperparameters in their no-code interfaces, and the desktop tools that do (Orange, KNIME, Weka, JASP) document no leakage, duplicate-row or class-imbalance check before training. No product read states that its run record includes a hash of the input data or the installed package versions, and among the free tools jamovi alone documents screen reader support [@jasp2026; @jamovi2026].

# Software design

DiGiTerra is a Flask application rather than a desktop toolkit program, so one code base serves a researcher's own machine and a hosted instance behind an institutional proxy. The desktop build opens the same server in a native window. When DiGiTerra runs as a hosted server, uploaded files are parsed in a separate process under a memory ceiling and a time limit. The application is written in Python 3.11 and 3.12 [@psf2026python], with HTML [@whatwg2026html] and JavaScript [@ecma2024ecmascript] on the front end, and Flask 3.1.3 [@pallets2026flask] with Werkzeug 3.1.9 [@pallets2026werkzeug] serves it. Scikit-learn 1.9.0 [@pedregosa2011sklearn] supplies the estimators, preprocessing steps, and metrics. NumPy 1.26.4 [@harris2020numpy], pandas 2.3.3 [@mckinney2010pandas], and SciPy 1.17.1 [@virtanen2020scipy] handle arrays, frames, and statistics, matplotlib 3.11.1 [@hunter2007matplotlib] and seaborn 0.13.2 [@waskom2021seaborn] draw the figures, SHAP 0.49.1 [@lundberg2017shap] computes the model explanations, and skops 0.14.0 [@skops2026] writes the model files.

Before a run starts, data checks look for a feature that duplicates the target, a categorical column that maps one to one onto the class, constant and identifier columns, heavy missingness, duplicate rows, class imbalance, and too few rows for the split. A blocking finding stops the run. The desktop build allows an override with a written justification, and the run is then labeled as not valid for decision use. Each fitted regression or classification model is scored together with a baseline, the training mean or the most common class, on the same test rows.

The classic page is for users who know which settings they want. The guided page (`/guided`) shows one of four steps at a time, and its Full mode fills a hyperparameter table from the signature of the estimator that the trainer builds, so parameter names and defaults are read from scikit-learn instead of being copied into the interface. A Chromium test runs axe-core on the guided page under the WCAG 2.2 A and AA rule sets and fails on any serious violation. `docs/ACCESSIBILITY.md` states what is checked and what is not claimed.

When no model is named on the AutoML page, regression or classification candidates are scored by five-fold cross-validation on the same folds over three seeds (one seed above 5,000 rows), and the candidate with the best score is trained. The fold scores are drawn as one box per candidate, so a lead over the runner-up that is smaller than the fold-to-fold spread is visible. On the inference page, a figure compares the spread of each numeric predictor in the training rows with the spread in the rows being predicted.

The run record is a manifest and a model card. The manifest records the SHA-256 of the uploaded bytes, the request as submitted, the seed, the estimator and its parameters, preprocessing and split, metrics, baseline, data-check findings, and the versions of Python, DiGiTerra, and the numerical packages. Models are stored with skops instead of pickle, so loading builds only allowlisted types, and each installation signs its bundles with an HMAC-SHA256 key that import verifies. Command-line scripts score and rerun a bundle without the interface. A bundle reloads the fitted model, while a refit reproduces a run only with the same data, package versions, and processor type. Random forest, extra trees, and bagging models can resolve tied splits differently on x86_64 and arm64 processors (`docs/tree_platform_difference_2026-09-25`).

# Verification

Three records in `docs/` describe tests of the numerical results. `scripts/train_every_model.py` trains each registered estimator on a matching example dataset through the function that the web route calls, with the defaults that an empty form submits (16 models also need a value for a required field), and 69 of 69 entries train. `scripts/check_artifact_roundtrip.py` writes and reloads each estimator through the bundle format, and for 69 of 69 estimators the predictions for the first eight rows are equal before and after the round trip. Birch is written as a centroid artifact because skops refuses its fitted tree.

The third record is a black-box differential test. Shuffled copies of the iris and diabetes example files were split once into fixed training and test sets (120 and 30 rows, and 353 and 89 rows) and run with the same predictors and settings in DiGiTerra, Orange 3.39.0, RapidMiner AI Studio 2026.0.1, and R 4.5.1, the reference programs twice each, with a scikit-learn script as the arbiter. For ordinary least squares the ten coefficients and all 89 test predictions agree across the four programs at six significant figures, and the intercept agrees in the three programs that export it. For k-nearest neighbors all 30 predicted classes agree, and for logistic regression DiGiTerra reproduces the class probabilities of scikit-learn to within 3e-16, 71 of 90 bit for bit. The test covers these three estimators on two datasets. The plan, case files, saved output of each program, and comparison script are in `docs/differential_test_E1/`, and `CHANGELOG.md` lists the defects that these tests found and their fixes.

A unit and integration suite, with browser and axe-core tests in Chromium, runs in continuous integration on Linux, macOS, and Windows with Python 3.11 and 3.12. The repository includes example datasets, among them the iris measurements of @fisher1936iris and the Palmer Archipelago penguin data of @gorman2014penguins.

# Research impact statement

The Department of Energy's National Energy Technology Laboratory hosts DiGiTerra on its internal Energy Data eXchange platform (EDX) as a laboratory-approved executable for staff who model geochemical and materials data without writing code. EDX is not reachable from outside the laboratory, so the deployment cannot be linked here; the Phase 2 application under which it was accepted into the EDX Incubator is included in the repository (`docs/EDX_Incubator_Phase2_Application_Answers.pdf`) and records the requested hosting arrangement and the initial user group. The hosted copy is built from the same repository as the public release and writes a run record with the same fields.

# AI usage disclosure

Claude (Anthropic) [@anthropic2026claudefable51; @anthropic2026claudeopus5; @anthropic2026claudeopus55] and Cursor [@anysphere2026cursor] assisted with code across the interface, pipeline, server and tests, and with audits. The author designed the software, reviewed and edited all changes, and validated them with the test suite.

# Author contributions

Paige E. DiGirolamo and Rowan R. Terra contributed to this project equally.

# Acknowledgements

Appreciation is extended to the Department of Energy, National Energy Technology Laboratory for agreeing to host DiGiTerra on their internal Energy Data eXchange platform (EDX). This research was supported in part by an appointment at the National Energy Technology Laboratory (NETL) through the Professional Internship Program (PIP), sponsored by the U.S. Department of Energy and administered by the U.S. Department of Energy Oak Ridge Institute for Science and Education (ORISE).

This article was prepared as an account of research sponsored by an agency of the United States Government. Neither the United States Government nor any agency thereof, nor any of their employees, makes any warranty, express or implied, or assumes any legal liability or responsibility for the accuracy, completeness, or usefulness of any information, apparatus, product, or process disclosed, or represents that its use would not infringe privately owned rights. Reference therein to any specific commercial product, process, or service by trade name, trademark, manufacturer, or otherwise does not necessarily constitute or imply its endorsement, recommendation, or favoring by the United States Government or any agency thereof. The views and opinions of authors expressed therein do not necessarily state or reflect those of the United States Government or any agency thereof.

# References
