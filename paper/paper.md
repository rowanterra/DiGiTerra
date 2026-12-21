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
    affiliation: "1, 2, 3"
  - name: Djuna M. Gulliver
    orcid: 0000-0003-4219-5849
    affiliation: 2
  - name: Nancy J. Trun
    orcid: 0000-0003-0149-3874
    affiliation: 1
affiliations:
  - name: Duquesne University, Pittsburgh, PA, United States
    index: 1
  - name: United States Department of Energy, National Energy Technology Laboratory, Pittsburgh, PA, United States
    index: 2
  - name: Oak Ridge Institute for Science and Education, Oak Ridge, TN, United States
    index: 3
date: 21 December 2026
bibliography: paper.bib
---

# Summary

DiGiTerra is a graphical interface for data exploration and machine learning using tabular data, written for researchers who would like to produce predictive models but do not have coding experience. Users upload a `.csv`, `.tsv`, `.txt`, `.xlsx`, `.xlsm`, or `.parquet` file, examine the data through descriptive statistics and figures, select predictors, targets, and preprocessing, train a model, and make predictions for new data. The application has 69 estimators from scikit-learn (33 regression, 24 classification, and 12 clustering), and all hyperparameters for a model type can be edited. Simple, Advanced, and AutoML modeling modes are available. Each model created records the input hash, random seed, settings, metrics, and package versions, so a computational collaborator can reproduce or audit a result. DiGiTerra can be run in a browser or as a desktop application on macOS, Windows, and Linux, with the source released under an MIT license.

![DiGiTerra workflow. The left lane shows the user's actions, and the right lane shows the application's backend steps. N (no) or Y (yes) is the condition required for the result to its right. File symbols show the steps where data files are uploaded or written.](DiGiTerra_Figure1.png)

# Statement of need

Machine learning methods are commonly used in scientific research [@kapoor2024reforms], but many research groups have limited programming support. Whether automated machine learning will become reliable and flexible enough for experimentalists to use without machine learning expertise is debated [@greener2022guide], and interfaces that need little or no code can lower that barrier. Accessibility and reproducibility are of greatest concern. Of eleven interfaces surveyed, four charge for use (SageMaker Canvas, Azure Machine Learning, Vertex AI, and DataRobot), and two (KNIME and Orange) require the user to assemble the analysis from connected components. An additional barrier to accessibility and reproducibility is the lack of a provenance record. Reporting guidance for machine-learning-based science asks authors to describe the source of the data, the train-test split or cross-validation folds, and models trained [@kapoor2024reforms]. Interfaces that do not record these details do not meet this guidance.

DiGiTerra was originally written for biogeochemical researchers at the U.S. Department of Energy National Energy Technology Laboratory and their collaborators, who have different levels of coding skill. Because of this origin, the name combines the words *digital* and *terra* (digital earth) and the surnames of the authors DiGirolamo and Terra. The analyses needed a machine learning process that records each run for replicability and requires little to no code. Each setting is explained in plain English, hyperparameters are editable, and a record of the model is saved.

# State of the field

Amazon SageMaker Canvas bills custom model training by the hour of training time [@aws2025canvas], and Azure Machine Learning bills for the virtual machine hours a run uses [@microsoft2025azureml]. H2O-3 has a no-code web interface, Flow, but Flow has been deprecated in favor of the Python and R clients, which require code [@h2o2026h2o3]. KNIME composes an analysis from processing nodes that pass data to each other [@fillbrunn2017knime], and Orange pairs a scripting library with a visual programming platform [@demsar2013orange]. Both require the user to assemble the analysis from connected components.

@dudley2018review share design principles for interfaces that let non-experts train models, among them explicit task goals and constraints and a display of model uncertainty and confidence. RapidMiner offers guided Turbo Prep and Auto Model paths and a blank process in its Design View [@rapidminer2026gettingstarted]. DataRobot runs Quick Autopilot by default, and its Manual mode lets the user choose which blueprints run [@datarobot2026basicworkflow]. Canvas and Azure add advanced settings to a default but have no per-model hyperparameters in their no-code interfaces, and no free desktop tool documents either design. The desktop tools that have per-model hyperparameters (Orange, KNIME, Weka, and JASP) do not document leakage, duplicate-row, or class-imbalance checks before training. No product in the survey states that its run record includes a hash of the input data or the installed package versions for reproducibility. Among the free tools, jamovi is the only offering that documents screen reader support [@jasp2026; @jamovi2026].

Here, a new application was developed instead of an extension to existing ones, because one code base had to serve a researcher's own machine and a hosted instance behind an institutional proxy, with a fixed order of steps and data checks with every model fit. DiGiTerra uses scikit-learn for all estimators, so a fitted model is a scikit-learn object that other Python code can load from the model file.

# Software design

The application is written in Python 3.11 to 3.13 [@psf2026python], with HTML [@whatwg2026html] and JavaScript [@ecma2024ecmascript] on the front end, and Flask 3.1.3 [@pallets2026flask] with Werkzeug 3.1.9 [@pallets2026werkzeug] serves it. When DiGiTerra runs as a hosted server, uploaded files are parsed in a separate process with a memory limit and an elapsed-time limit. Scikit-learn 1.9.0 [@pedregosa2011sklearn] contains the estimators, preprocessing steps, and metrics, and NumPy 1.26.4 [@harris2020numpy], pandas 2.3.3 [@mckinney2010pandas], and SciPy 1.17.1 [@virtanen2020scipy] create arrays, frames, and statistics. Matplotlib 3.11.1 [@hunter2007matplotlib] and seaborn 0.13.2 [@waskom2021seaborn] produce the figures. SHAP 0.49.1 [@lundberg2017shap] produces the model explanations, and skops 0.14.0 [@skops2026] writes the model files.

Preprocessing includes handling of missing values and zeros, one-hot encoding of text columns, stratified, time-ordered, and grouped holdouts, and scaling. Before a run starts, data checks test for a feature that duplicates the target, a categorical column that maps one to one onto the class, constant and identifier columns, heavy missingness, duplicate rows, class imbalance, and too few rows for the split. Findings such as these block and stop the run. In the desktop build, a user who overrides a blocking finding must write a justification, after which the run and its report are marked as trained past a blocking data check. Fitted regression and classification models are compared with a baseline (the training mean or the most common class) on the same test rows.

DiGiTerra has Simple, Advanced, and AutoML modes, and the guided page (`/guided`) has four steps that are shown one at a time. On the guided page, the Full view opens a hyperparameter table filled from the estimator's signature, so the names and defaults match scikit-learn. A Chromium test runs axe-core on the guided page under the WCAG 2.2 A and AA rule sets with no serious violation allowed. When no model is selected on the AutoML page, a regression or classification candidate set is scored by five-fold cross-validation on the training rows, on the same folds over three seeds (one above 5,000 rows), and the best is trained.

DiGiTerra models built have a manifest and model card [@mitchell2019modelcards], and the manifest records the SHA-256 of the uploaded bytes, request as submitted, seed, estimator and its parameters, preprocessing and split, metrics, baseline, data-check findings, and versions of Python, DiGiTerra, and numerical packages. Models are stored with skops, which loads only allowlisted types, so opening a shared model file does not run arbitrary code. Installation bundles are signed with an HMAC-SHA256 key that import verifies, and command-line scripts score and rerun a bundle without the interface. Reproducible refitting requires the same data, package versions, and processor type, because random forest, extra trees, and bagging models can resolve tied splits differently on x86_64 and arm64 processors.

# Verification

Repository records in `docs/` document the numerical verification of the software. `scripts/train_every_model.py` trains each registered estimator on a matching example dataset through the function the web route calls, with the defaults an empty form submits (16 models also need a value for a required field), and in this sweep 69 of 69 entries train. `scripts/check_artifact_roundtrip.py` writes and reloads each estimator through the bundle format, and for 69 of 69 estimators the predictions for the first eight rows are equal before and after the round trip.

In a black-box differential test, fixed training and test splits of the iris [@fisher1936iris] (120 and 30 rows) and diabetes [@efron2004lars] (353 and 89 rows) example files were run with the same predictors and settings in DiGiTerra, Orange 3.39.0, RapidMiner AI Studio 2026.0.1, and R 4.5.1, with a scikit-learn script as the reference. For ordinary least squares the ten coefficients and all 89 test predictions agree across the four programs at six significant figures, and the intercept agrees in the three programs that export it. For k-nearest neighbors, all 30 predicted classes agree. For logistic regression, DiGiTerra reproduces the class probabilities of scikit-learn to within 3e-16, 71 of 90 bit for bit. The plan, case files, saved output of each program, and comparison script are in `docs/differential_test_E1/`.

A unit and integration suite, with browser tests in Chromium, runs in continuous integration on Linux, macOS, and Windows with Python 3.11 to 3.13. The repository includes example datasets, among them the iris measurements of @fisher1936iris and the Palmer Archipelago penguin data of @gorman2014penguins.

# Research impact statement

DiGiTerra is available publicly on GitHub, with each release archived on Zenodo, and is hosted internally by the Department of Energy's National Energy Technology Laboratory on its Energy Data eXchange platform (EDX) as a laboratory-approved executable for staff who build models on biogeochemical and materials data. DiGiTerra was accepted into the EDX Incubator through a Phase 2 application that named the hosting arrangement and the initial user group.

# AI usage disclosure

Claude Opus 5.5 (Anthropic) [@anthropic2026claudeopus55] and Cursor in Auto mode [@anysphere2026cursor] assisted with code development across the interface, pipeline, server and tests, with audits, and with writing syntax. The authors designed the software, reviewed and edited all changes, and validated them with the test suite and one-at-a-time (OAT) tests.

# Author contributions

Paige E. DiGirolamo and Rowan R. Terra contributed to this project equally.

# Acknowledgements

The authors thank the Department of Energy, National Energy Technology Laboratory for agreeing to host DiGiTerra on its internal Energy Data eXchange platform (EDX).

This research was supported in part by an appointment at the National Energy Technology Laboratory (NETL) through the Professional Internship Program (PIP), sponsored by the U.S. Department of Energy and administered by the U.S. Department of Energy Oak Ridge Institute for Science and Education (ORISE). This project was also performed in support of the U.S. Department of Energy's Hydrocarbon and Geothermal Energy Research Program and the U.S. Department of Energy's Critical Minerals and Energy Innovation Research Program. It was executed by NETL's Research and Innovation Center, including research performed by Leidos Research Support Team staff.

This article was prepared as an account of research sponsored by an agency of the United States Government. Neither the United States Government nor any agency thereof, nor any of their employees, makes any warranty, express or implied, or assumes any legal liability or responsibility for the accuracy, completeness, or usefulness of any information, apparatus, product, or process disclosed, or represents that its use would not infringe privately owned rights. Reference therein to any specific commercial product, process, or service by trade name, trademark, manufacturer, or otherwise does not necessarily constitute or imply its endorsement, recommendation, or favoring by the United States Government or any agency thereof. The views and opinions of authors expressed therein do not necessarily state or reflect those of the United States Government or any agency thereof.

# References
