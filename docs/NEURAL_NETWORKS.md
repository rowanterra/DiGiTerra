# Optional neural network models and TabICL

DiGiTerra has two neural network models that train with PyTorch, and the pretrained model TabICL 2. Both are one optional install.

## Install

The install adds PyTorch 2.16.0 and tabicl 2.2.1 to the environment that `requirements.txt` made. PyTorch has packages for Python 3.11 and 3.12 on Windows, on Linux, and on macOS with Apple silicon. PyTorch has no package for a Mac with an Intel processor, so the network models are not available there.

On Windows and macOS:

```bash
pip install -r requirements-nn.txt
```

On Linux the same command also downloads the NVIDIA libraries for a graphics card, and the environment then takes 6.3 GB. DiGiTerra trains on the CPU, so the smaller CPU-only package of PyTorch is sufficient:

```bash
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install tabicl==2.2.1
```

After a restart of DiGiTerra, Advanced mode lists the models under Neural Networks and TabICL, for regression and for classification. Simple mode, AutoML mode, and the guided page do not list them. With PyTorch and without the tabicl package, the list has the two networks.

The desktop build files exclude PyTorch and tabicl, so a desktop application does not list these models.

## Models

| Name in the list | Task | Network |
|------------------|------|---------|
| Neural Network (PyTorch) | Regression | Dense layers, each with a ReLU and dropout |
| Residual Network (PyTorch) | Regression | Blocks with batch normalization, two dense layers, dropout, and a skip connection |
| Neural Network Classifier (PyTorch) | Classification | The dense network with one output for each class |
| Residual Network Classifier (PyTorch) | Classification | The residual network with one output for each class |

The two networks follow Gorishniy and others (2021), "Revisiting Deep Learning Models for Tabular Data", https://arxiv.org/abs/2106.11959. The regression networks take one or more target columns.

A network run uses the same steps as a run of another model: the data checks, the split, the fill and scaling settings, the run record, the baseline comparison, the model card, and the model file. The network also standardizes the features and a numeric target with the mean and standard deviation of its fitting rows, so a run with the scaler set to none still trains.

## Settings

Advanced mode shows the settings of the selected network. A blank field keeps the default.

| Setting | Default | Meaning |
|---------|---------|---------|
| `n_layers` | 3 | Hidden layers of the dense network, or blocks of the residual network |
| `layer_width` | 128 | Units in each hidden layer |
| `dropout` | 0.1 | Share of units set to zero at random in each training step |
| `learning_rate` | 0.001 | Step size of the AdamW optimizer |
| `weight_decay` | 0.01 | Penalty on large weights in the AdamW optimizer |
| `batch_size` | auto | Rows in one training step. With auto, one tenth of the fitting rows, at least 16 and at most 256 |
| `max_epochs` | 300 | Largest number of passes over the fitting rows |
| `patience` | 30 | The fit stops after this number of passes without a lower validation loss |
| `validation_fraction` | 0.15 | Share of the training rows kept out of the fit and used to choose the stopping pass |

The validation rows come from the training rows. The test rows of the run are not used during the fit. The fit keeps the weights of the pass with the lowest validation loss. A table with fewer than 20 training rows has no validation rows, and the fit runs for `max_epochs` passes.

A hyperparameter search on a network tries `learning_rate` 0.0003, 0.001 and 0.003, `dropout` 0 and 0.2, and `layer_width` 64 and 256.

## Seed and repeat runs

The seed of the run sets the starting weights, the order of the rows in each pass, and the validation rows. PyTorch runs in its deterministic mode during the fit. Two runs with one seed on one computer give the same model, and `tests/unit/test_nn_addon.py` checks this. A fit with fewer than 5,000 fitting rows uses one processor thread. Another computer or another PyTorch version can give small differences.

## Small tables

A run of a network with fewer than 1,000 training rows shows a warning in the data checks. At that size, tree models usually score as well or better. The run finishes.

On a small table the result of a network also depends more on the seed, because the validation set for the stopping pass has few rows. On a table of 240 rows (`scripts/oat/oat_e10_network_models.py`), the test R² of the dense network was between 0.85 and 0.96 across cases that each changed one setting by 10%.

## Model file

The model file of a network contains the settings, the scaling values, and the weights as NumPy arrays. The file does not contain a PyTorch pickle.

When the file is opened, DiGiTerra builds the network from the settings and refuses a file whose stored arrays do not match in name and shape. The file opens only on an installation with PyTorch.

The run record lists the PyTorch version with the other package versions.

## TabICL 2

TabICL 2 is a pretrained model for tables (Qu and others, 2025, "TabICL: A Tabular Foundation Model for In-Context Learning on Large Data", https://arxiv.org/abs/2502.05564). DiGiTerra uses the version 2 weights, dated 2026-02-12. The authors of TabICL trained the weights once, on synthetic tables. DiGiTerra does not train weights for TabICL. For a prediction, the model reads the training rows of the run together with the new rows.

| Name in the list | Task |
|------------------|------|
| TabICL 2 (pretrained) | Regression, one or more target columns. Each target column is one TabICL model. |
| TabICL 2 Classifier (pretrained) | Classification, one target column |

A TabICL run uses the same steps as a run of another model: the data checks, the split, the fill and scaling settings, the run record, the baseline comparison, the model card, and the model file. TabICL runs on the CPU.

### Weights file

The weights are two files of the Hugging Face repository `jingang/TabICL`, one for regression (114 MB) and one for classification (110 MB). The repository states the BSD 3-Clause license and asks for no account. The first run of a task downloads its file from huggingface.co into the Hugging Face cache folder of the user. Later runs read the file from that folder and need no connection.

DiGiTerra asks for one fixed revision of the repository and computes the SHA-256 of the file before the file is read. A file with another hash is not read, and the message names the file.

For a computer with no connection, download the two files on another computer, put them in one folder, and set `DIGITERRA_TABICL_WEIGHTS` to that folder. The message of a failed download gives the address of the file. `DIGITERRA_TABICL_DOWNLOAD=0` stops DiGiTerra from downloading.

### Setting

| Setting | Default | Meaning |
|---------|---------|---------|
| `n_estimators` | 8 | Number of passes over the table, each with another order of the columns and another scaling. The prediction is the mean of the passes. From 1 to 32. |

A table with few feature columns has few distinct passes. With 3 feature columns there are 6, and 6 or more passes give the same predictions (`scripts/oat/oat_e16_tabicl.py`). With 10 feature columns, 8 and 9 passes gave different predictions.

A hyperparameter search on TabICL tries `n_estimators` 4, 8 and 16. The seed of the run sets the column orders. Two runs with one seed on one computer give the same predictions.

### Model file and training rows

The model file of a TabICL run contains the settings, the training rows after preprocessing, and the name and SHA-256 of the weights file. The weights are not in the model file, so the file is small. A person who receives the model file receives the training rows. The run states this in the data checks, and the Share This Model dialog states the count of rows.

A computer that opens the model file needs the tabicl package and the weights file. A model file opens without a download, and the first prediction reads the weights file. A reloaded model gives the predictions of the first fit.

### Size limit, memory, and time

A TabICL run takes at most 5,000 training rows and at most 100,000 training cells, which is rows times feature columns after encoding. A larger run stops with a message that states both counts. TabICL itself accepts larger tables. The limit is for a CPU and the memory of a personal computer.

DiGiTerra keeps the prepared training rows in memory between predictions, so a prediction of a few rows takes less than a second. The memory grows with the rows and with the columns. The process used 2.2 GB for 2,000 training rows of 8 columns, 3.9 GB for 5,000 rows of 8 columns, and 3.6 GB for 2,000 rows of 40 columns. Without the prepared rows, each prediction call at 8,000 training rows took 84 seconds, and a run asks the model for predictions many times.

The preparation took 12 seconds for 2,000 rows of 8 columns and 42 seconds for 5,000 rows of 8 columns on 4 CPU cores. A cross-validation or a hyperparameter search prepares the rows once for each fold.

On a table with 128 training rows and 3 features, a run with the SHAP plot took about 2.5 minutes, and about 15 seconds without the plot. The SHAP plot calls the model for many rows. When the estimate for the plot is above the limit (`DIGITERRA_SHAP_MAX_SECONDS`, 180 seconds), the plot is left out and a note takes its place, as for any model. With the 10 features of the diabetes example the plot is left out.

### Stop during a run

Stop Model takes effect after the step in progress. The page shows "The run was stopped." at once, and the stopped run writes no model and no file. The step itself runs to its end, which took 51 to 57 seconds for a TabICL fit in a test on Windows and 7 to 22 seconds for 2,400 training rows of 8 columns on Linux. The session can start one new run in that time, and the results on the page are the results of the new run. A second new run waits for the stopped step to end, with the message "A stopped run is still finishing its current step."

### Result in the comparison

TabICL 2 was run with the 14 cases of the comparison below, outside the application and with default settings. The six larger cases have more training rows than the limit above, so their scores do not describe a run in DiGiTerra. TabICL 2 had the highest mean score of the compared models in 10 of the 14 cases, one of them a tie, and was within 0.003 of the highest in 2 more. It scored above the best of the three tree models in 37 of 58 runs, and the median difference was +0.011. On the five larger tables with a random split, its mean score was 0.005 to 0.056 above the best tree model. On the grouped California housing case its mean score (0.634) was 0.004 below the best tree model and 0.038 below the Neural Network (PyTorch). The comparison has three grouped cases and no case with a split by time, so it does not show how TabICL scores on such splits in general.

Mean test score of TabICL 2: wine 1.000, penguins 0.994, diabetes 0.427, breast cancer 0.984, AMD REE 0.929, AMD REE classes 0.830, AMD REE grouped 0.864, AMD REE classes grouped 0.778, wine quality 0.547, cpu_act 0.989, covertype 0.856, California housing 0.862, electricity 0.848, California housing grouped 0.634.

## Comparison with the other models

The comparison of 2026-12-23 trained each model with its default settings on 14 cases. No model was tuned. The score is R² for regression and accuracy for classification, on a test set of 20 percent of the rows. The eight small cases have 142 to 760 training rows and five seeds each. The six larger cases have 5,197 to 8,678 training rows and three seeds each. A table with more than 10,000 rows was cut to 10,000 rows. Three cases use a grouped split, in which the rows of one group are all on one side: the AMD REE table of rare earth elements in drainage water by study and site (two cases), and the California housing table by cell of one degree of latitude and longitude.

Mean test score over the seeds. The last column is the best of Random Forest, Gradient Boosting, and Histogram Gradient Boosting.

| Case | Training rows | Linear or logistic | Best tree model | MLP (scikit-learn) | Neural Network (PyTorch) | Residual Network (PyTorch) |
|---|---|---|---|---|---|---|
| wine, classes | 142 | 0.989 | 1.000 | 0.989 | 0.994 | 0.972 |
| penguins, classes | 266 | 0.994 | 0.997 | 0.991 | 0.985 | 0.991 |
| diabetes | 353 | 0.418 | 0.334 | 0.351 | 0.414 | 0.345 |
| breast cancer, classes | 455 | 0.981 | 0.967 | 0.972 | 0.970 | 0.975 |
| AMD REE | 670 | 0.916 | 0.917 | 0.925 | 0.915 | 0.908 |
| AMD REE, classes | 670 | 0.771 | 0.816 | 0.787 | 0.800 | 0.789 |
| AMD REE, grouped | 760 | 0.868 | 0.853 | 0.864 | 0.843 | 0.843 |
| AMD REE, classes, grouped | 760 | 0.672 | 0.736 | 0.681 | 0.749 | 0.716 |
| wine quality | 5,197 | 0.280 | 0.507 | 0.384 | 0.409 | 0.375 |
| cpu_act | 6,553 | 0.722 | 0.984 | 0.980 | 0.983 | 0.985 |
| covertype, classes | 8,000 | 0.618 | 0.800 | 0.766 | 0.779 | 0.788 |
| California housing | 8,000 | 0.587 | 0.819 | 0.758 | 0.783 | 0.749 |
| electricity, classes | 8,000 | 0.744 | 0.843 | 0.776 | 0.784 | 0.786 |
| California housing, grouped | 8,678 | 0.572 | 0.638 | 0.666 | 0.672 | 0.661 |

- The networks were not better than the tree models overall. The Neural Network (PyTorch) scored above the best of the three tree models in 16 of 58 runs, and the Residual Network (PyTorch) in 14 of 58. The median difference was -0.004 and -0.014.
- On the larger tables with a random split, a tree model had the higher mean score in four of five cases, by 0.01 to 0.10. The fifth case (cpu_act) was a tie within 0.002.
- The Neural Network (PyTorch) had a higher mean score than the best tree model in four cases: diabetes (a linear model scored the same), breast cancer (by 0.003, below a logistic model), the grouped classes of the AMD REE table, and the grouped California housing table. The standard deviation between seeds in the two grouped cases (0.07 and 0.10) is larger than the difference.
- The Neural Network (PyTorch) scored above the MLP of scikit-learn in 10 of 14 cases, by 0.07 or less. The differences on the small tables are within the spread between seeds.
- A fit of a network on about 8,000 rows took 9 to 31 seconds on a CPU, and a fit of a tree model took about 2 seconds or less. Other jobs shared the CPU during the runs, so the times are approximate.

Tuned settings can change the order of the models. The script and the records of the comparison are not in the repository.
