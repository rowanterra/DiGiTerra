# Example datasets

Example datasets as CSV files for end-to-end checks of DiGiTerra (16 CSV files). The welcome screen examples work offline because the desktop builds include this folder.

Eight files are static copies of scikit-learn datasets ([scikit-learn.org/stable/datasets.html](https://scikit-learn.org/stable/datasets.html), BSD license). `synthetic_regression.csv` was produced once with `sklearn.datasets.make_regression`. `penguins.csv` is the Palmer Archipelago penguin data of Gorman, Williams, and Fraser (2014), distributed under CC0 through the palmerpenguins package and copied here unmodified. No generator script for these ten files is in the repository; `make_penguins_new.py` writes the two inference files described below.

## Welcome screen examples

The Try an Example menu on the welcome screen loads one example per task, sets the columns, seed, and model, and offers a file of new rows, which are not in the training file, on the Inference page.

| Task | Training file | New rows | Model |
|------|---------------|----------|-------|
| Classification | `penguins.csv` (344 rows) | `penguins_new.csv` (22 rows) | Random Forest |
| Regression | `diabetes_example.csv` (422 rows) | `diabetes_new.csv` (20 rows, with `progression_measured`) | Random Forest |
| Clustering | `iris_clustering_example.csv` (135 rows) | `iris_clustering_new.csv` (15 rows) | K-Means, 3 clusters |

`diabetes_example.csv` and `diabetes_new.csv` are the unscaled diabetes data of Efron, Hastie, Johnstone, and Tibshirani (2004), read with `sklearn.datasets.load_diabetes(scaled=False)` (BSD license). The columns are age, sex, body mass index (`bmi`), mean blood pressure (`bp`), six blood serum measurements (`tc` total cholesterol, `ldl`, `hdl`, `tch` total cholesterol over HDL, `ltg` log of serum triglycerides, `glu` blood sugar) and `progression`, a measure of disease progression one year after baseline. `iris_clustering_example.csv` and `iris_clustering_new.csv` are the four iris measurements of Fisher (1936) from `sklearn.datasets.load_iris`, with the species column removed. Both pairs were split once with NumPy seed 33; the rows of the new-rows files are not in the training files.

Efron, B., Hastie, T., Johnstone, I., and Tibshirani, R. (2004). Least angle regression. Annals of Statistics 32(2), 407-499. https://doi.org/10.1214/009053604000000067

Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. Annals of Eugenics 7(2), 179-188. https://doi.org/10.1111/j.1469-1809.1936.tb02137.x

## Classification

| File | Rows | Features | Target |
|------|------|----------|--------|
| `iris.csv` | 150 | 4 | `species` (setosa, versicolor, virginica) |
| `penguins.csv` | 344 | 6 | `species` (Adelie 152, Gentoo 124, Chinstrap 68) |
| `wine.csv` | 178 | 13 | `class` (class_0, class_1, class_2) |
| `breast_cancer.csv` | 569 | 30 | `diagnosis` (malignant, benign) |

## Regression

| File | Rows | Features | Target |
|------|------|----------|--------|
| `diabetes.csv` | 442 | 10 | `target` |
| `synthetic_regression.csv` | 200 | 10 | `y` |
| `linnerud.csv` | 20 | 3 | `Weight`, `Waist`, `Pulse` (3 targets) |

## Clustering

Feature-only files with no target column. Every column is an indicator.

| File | Rows | Features |
|------|------|----------|
| `iris_clustering.csv` | 150 | 4 (sepal and petal) |
| `wine_clustering.csv` | 178 | 13 |
| `breast_cancer_clustering.csv` | 569 | 30 |

## Procedure

1. Start the app (`python app.py` or the desktop build).
2. Upload the CSV, for example `examples/iris.csv`.
3. On Data Exploration, run the correlation matrix or pairplot.
4. On Model Preprocessing, enter the indicator and target columns as spreadsheet letters, then continue to Modeling.
5. On Modeling, pick the matching task (Classification, Regression, or Clustering) and a model, then train.

## Column setup

| File | Indicators | Target |
|------|------------|--------|
| `iris.csv` | `A-D` | `E` (species) |
| `wine.csv` | `A-M` | `N` (class) |
| `breast_cancer.csv` | `A-AD` | `AE` (diagnosis) |
| `diabetes.csv` | `A-J` | `K` (target) |
| `synthetic_regression.csv` | `A-J` | `K` (y) |
| `linnerud.csv` | `A-C` (Chins, Situps, Jumps) | `D-F` (Weight, Waist, Pulse), multi-target |
| `*_clustering.csv` | all columns | none (choose the Clustering task and a model such as K-Means or GMM) |

Column letters depend on the column order in the file. The headers of the uploaded file are the reference.

## penguins.csv

The other files are numeric and complete. This one is neither, which is why the
tutorial uses it.

| Column | Letter | Type | Note |
| --- | --- | --- | --- |
| `species` | A | text | The target. Adelie 152, Gentoo 124, Chinstrap 68. |
| `island` | B | text | Three values. A transform makes one indicator column per value. |
| `bill_length_mm` | C | number | 2 values missing. |
| `bill_depth_mm` | D | number | 2 values missing. |
| `flipper_length_mm` | E | number | 2 values missing. |
| `body_mass_g` | F | number | 2 values missing. |
| `sex` | G | text | 11 values missing. Two values otherwise. |

Eleven of the 344 rows have at least one missing value. Entering `B-G` as the
indicators and `A` as the target exercises one-hot encoding, missing-value
handling, a stratified split, and three-class classification in one run.

## penguins_new.csv

A file for the Inference on New Data page, made by `make_penguins_new.py`. It
has 22 rows and the six indicator columns of `penguins.csv` in the same order,
with a `row_id` in front and no `species` column. No row is a real penguin. Each
row is drawn from a normal distribution fitted to one species in `penguins.csv`
(8 Adelie, 6 Chinstrap, 8 Gentoo), and `penguins_new_key.csv` records which
species each `row_id` was drawn from, so a prediction can be checked against it.
All three islands and both sexes appear. The generator is seeded, so running it
again writes the same two files.
