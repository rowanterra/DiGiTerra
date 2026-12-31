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
date: 31 December 2026
bibliography: paper.bib
---

# Summary

DiGiTerra is a desktop and browser application for data exploration and machine learning using tabular data, written for researchers who would like to produce predictive models but do not have coding experience. Desktop versions are available for macOS (Apple silicon), Windows (10 and 11), and Linux (Ubuntu and Red Hat). Users upload a `.csv`, `.tsv`, `.txt`, `.xlsx`, `.xlsm`, or `.parquet` file, examine data through descriptive statistics and figures, select predictors, targets, and preprocessing, train a model, and make predictions for new data. DiGiTerra has 69 estimators from scikit-learn (33 regression, 24 classification, and 12 clustering), and hyperparameters for a model type can be edited. Simple, Advanced, and AutoML modeling modes are available. DiGiTerra records input hash, random seed, settings, metrics, and package versions when a model is trained, which a computational collaborator can use to reproduce or audit a result. Source code is released under an MIT license.

![DiGiTerra workflow. The left lane shows the user's actions, and the right lane shows the application's backend steps. N (no) or Y (yes) is the condition required for the result to its right.](DiGiTerra_Figure1.png)

# Statement of need

Machine learning methods are commonly used in scientific research [@kapoor2024reforms], but many research groups have limited programming support. Whether automated machine learning will become reliable enough for experimentalists without machine learning expertise is debated [@greener2022guide], and interfaces that need little code can lower that barrier. SageMaker Canvas and DataRobot charge for use, Azure Machine Learning users pay for computing, and analyses in KNIME and Orange are built from connected components. Authors following best practices in machine learning reporting guidance should describe data sources, train-test splits or cross-validation folds, and models trained [@kapoor2024reforms].

DiGiTerra was originally written for biogeochemical researchers at the U.S. Department of Energy National Energy Technology Laboratory and their collaborators, who have different levels of coding skill. DiGiTerra's name combines the words *digital* and *terra* (digital earth) and the surnames of authors DiGirolamo and Terra. Biogeochemical analyses needed a machine learning process that records each run for replicability and requires little coding.

# State of the field

Amazon SageMaker Canvas bills custom model training by the hour [@aws2025canvas], and Azure Machine Learning bills for virtual machine hours [@microsoft2025azureml]. H2O-3 has a point-and-click web interface, Flow, but Flow has been deprecated in favor of Python and R clients, which require coding comfort [@h2o2026h2o3]. KNIME does analysis from processing nodes that pass data to each other [@fillbrunn2017knime], and Orange pairs a scripting library with a visual programming platform [@demsar2013orange].

Design principles for interfaces for non-experts should include explicit task goals, constraints, and displays of model uncertainty and confidence [@dudley2018review]. Some platforms pair a guided path with more user control. RapidMiner has guided Turbo Prep and Auto Model paths and a blank process in its Design View [@rapidminer2026gettingstarted], and Quick Autopilot is the default in DataRobot, where users can choose blueprints in Manual mode [@datarobot2026basicworkflow]. Canvas and automated machine learning in Azure have advanced settings and tune hyperparameters automatically, while Orange, KNIME, Weka, and JASP let users change hyperparameters. Orange, KNIME, and Weka also have tools that remove duplicate rows or balance classes, but users have to select them. DiGiTerra checks for these problems automatically before training, along with features that duplicate the target, and saves the input data hash and package versions with the trained model. Screen reader use is documented for jamovi [@jamovi2026], but JASP 0.96.0 does not support screen readers [@jasp2026].

DiGiTerra was written as a new application, instead of an extension of an existing one, to work on a researcher's computer or an institution's server, with a fixed order of steps and data checks before a model is trained. Standard installation uses scikit-learn estimators, and trained models can be loaded in Python as scikit-learn objects if DiGiTerra is also installed. Neural networks that use PyTorch [@paszke2019pytorch] are an optional install for Advanced mode and are not included in the desktop application.

# Software design

DiGiTerra can be downloaded as a desktop application for macOS (Apple silicon), Windows (10 and 11), Ubuntu, or Red Hat Enterprise Linux that includes Python and all required packages. DiGiTerra can also be installed locally with Python 3.11 to 3.13 or hosted on a server, where memory and time limits help keep large uploads from slowing down or crashing the server.

The software is written in Python [@psf2026python] using the web framework Flask [@pallets2026flask] and its library Werkzeug [@pallets2026werkzeug], with an interface written in HTML [@whatwg2026html] and JavaScript [@ecma2024ecmascript]. Models and preprocessing steps come from scikit-learn [@pedregosa2011sklearn]. Pandas [@mckinney2010pandas] reads and filters data tables, NumPy [@harris2020numpy] performs array calculations, SciPy [@virtanen2020scipy] computes statistics, Matplotlib [@hunter2007matplotlib] and seaborn [@waskom2021seaborn] plot results, SHAP [@lundberg2017shap] explains model predictions, and skops [@skops2026] saves models.

Before modeling, users can remove rows with missing values or zeros (or replace those values with a column mean or median), one-hot encode text columns, and scale features. Random data splits can be stratified, and data can also be split by time or group. Before training, DiGiTerra checks data for common problems and will not train a model if a feature duplicates the target or a categorical column matches classes one to one. Warnings are shown for constant columns, identifier columns, many missing values, duplicate rows, class imbalance, and too few rows for a split. Desktop users can train the model anyway by writing a justification, and the run and its report are then labeled "Less valid for conclusion making." Test results for regression and classification models are compared with a baseline (the training mean or the most common class).

A guided page is available in addition to Simple, Advanced, and AutoML modes. Accessibility was tested on the main and guided pages with axe-core, which did not find serious or critical violations of WCAG 2.2 A and AA rules. In AutoML, users can pick a model or let DiGiTerra choose one by comparing regression or classification models using five-fold cross-validation on training data, repeated with three random seeds (one seed for more than 5,000 rows), after which the best model is trained.

To help users and their collaborators reproduce analyses, DiGiTerra saves trained models with a model card [@mitchell2019modelcards] and a file (manifest) that lists the SHA-256 hash of uploaded data, model settings, random seed, preprocessing, data split, metrics, baseline, warnings, and package versions. DiGiTerra uses skops to save models because it only loads approved object types, which keeps code hidden in a shared model file from running when opened in DiGiTerra.

# Verification

DiGiTerra estimators were trained on example datasets (`scripts/train_every_model.py`), then saved and reloaded (`scripts/check_artifact_roundtrip.py`), and predictions or cluster labels for the first eight rows did not change.

Iris [@anderson1936iris] and diabetes [@efron2004lars] datasets, split 80/20 for training and testing, were used to compare DiGiTerra with Orange 3.39.0, RapidMiner AI Studio 2026.0.1, and R 4.5.1 with matching rows and model settings. Feature coefficients and test predictions from ordinary least squares differed by less than 1e-9, and class predictions from k-nearest neighbors did not differ. Logistic regression class probabilities in DiGiTerra were within 3e-16 of scikit-learn values.

New versions of DiGiTerra are tested on macOS, Windows, and Linux, including tests in a browser.

# Limitations

The application guides users through analyses in a fixed order, which is less flexible than connecting components but keeps run records consistent. Tree ensembles that are trained again can differ between Intel (x86_64) and ARM (arm64) processors. DiGiTerra is an exploration tool and is not intended for production use.

# Research impact statement

DiGiTerra is available publicly on GitHub, with releases archived on Zenodo. The Department of Energy's National Energy Technology Laboratory took DiGiTerra into the Incubator of its Energy Data eXchange platform (EDX) in December 2025 and began hosting it internally in March 2026 for staff who develop models for biogeochemical and critical materials data.

# AI usage disclosure

Claude Opus 5.5 (Anthropic) [@anthropic2026claudeopus55] assisted with code development and testing, and with drafting and editing the documentation, manuscript, and repository. Cursor in Auto mode [@anysphere2026cursor] and Codex (OpenAI) [@openai2026codex] assisted with adversarial audits. The authors designed the software and reviewed, edited, and validated all changes.

# Author contributions

Paige E. DiGirolamo and Rowan R. Terra contributed equally to the CRediT roles conceptualization, methodology, software, validation, and writing. Djuna M. Gulliver and Nancy J. Trun contributed conceptualization, supervision, resources, and funding acquisition.

# Acknowledgements

The authors thank the Department of Energy, National Energy Technology Laboratory, for hosting DiGiTerra on its internal Energy Data eXchange platform (EDX).

This research was supported in part by an appointment at the National Energy Technology Laboratory (NETL) through the Professional Internship Program (PIP), sponsored by the U.S. Department of Energy and administered by the U.S. Department of Energy Oak Ridge Institute for Science and Education (ORISE). This project was also performed in support of the U.S. Department of Energy's Hydrocarbon and Geothermal Energy Research Program and the U.S. Department of Energy's Critical Minerals and Energy Innovation Research Program. It was executed by NETL's Research and Innovation Center, including research performed by Leidos Research Support Team staff.

This article was prepared as an account of research sponsored by an agency of the United States Government. Neither the United States Government nor any agency thereof, nor any of their employees, makes any warranty, express or implied, or assumes any legal liability or responsibility for the accuracy, completeness, or usefulness of any information, apparatus, product, or process disclosed, or represents that its use would not infringe privately owned rights. Reference therein to any specific commercial product, process, or service by trade name, trademark, manufacturer, or otherwise does not necessarily constitute or imply its endorsement, recommendation, or favoring by the United States Government or any agency thereof. The views and opinions of authors expressed therein do not necessarily state or reflect those of the United States Government or any agency thereof.

# References
