# Optional neural network models

DiGiTerra has two neural network models that train with PyTorch. They are an optional install. Without the install, DiGiTerra has its 69 scikit-learn models and does not import PyTorch.

## Install

The install adds PyTorch 2.16.0 to the environment that `requirements.txt` made. PyTorch has packages for Python 3.11 and 3.12 on Windows, on Linux, and on macOS with Apple silicon. PyTorch has no package for a Mac with an Intel processor, so the network models are not available there.

On Windows and macOS:

```bash
pip install -r requirements-nn.txt
```

On Linux the same command also downloads the NVIDIA libraries for a graphics card. In the test of 2026-12-23 the environment took 6.3 GB. DiGiTerra trains on the CPU, and the PyTorch project publishes a CPU-only package that is much smaller:

```bash
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
```

The CPU-only command is the one on the PyTorch install page. The command was not run in the test of 2026-12-23, because the test computer had no access to that address.

After the install, DiGiTerra is started again. Advanced mode then lists the models under Neural Networks, for regression and for classification. Simple mode, AutoML mode, and the guided page do not list them.

The desktop builds do not include PyTorch, so a built desktop application does not list the network models. The build files exclude PyTorch, also when the build environment has the package.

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

The networks train on the CPU. A graphics card is not used.

## Small tables

A run of a network with fewer than 1,000 training rows shows a warning in the data checks. The warning states the row count and that tree models usually score as well or better at that size. The run finishes.

On a small table the result of a network also depends more on the seed than the result of a tree model, because 15% of a few hundred rows is a small set for the choice of the stopping pass. In the test of 2026-12-23 on a table of 240 rows (`scripts/oat/oat_e10_network_models.py`), the test R² of the dense network was between 0.85 and 0.96 across cases that each changed one setting by 10%.

## Model file

The model file of a network contains the settings, the scaling values, and the weights as NumPy arrays. The file names one type for the network, which is a DiGiTerra class, and no PyTorch type. PyTorch's own file format is a pickle, and DiGiTerra does not read or write it.

When DiGiTerra opens the file, DiGiTerra builds the network from the settings and compares the name and shape of each stored array with the built network. A file whose arrays do not match is refused with a message. A file of a network opens only on an installation with PyTorch. Without PyTorch the message names the install command.

The run record lists the PyTorch version with the other package versions.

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

Result of the comparison:

- With default settings, the two networks did not score above the tree models in general. The Neural Network (PyTorch) scored above the best of the three tree models in 16 of 58 runs, and the Residual Network (PyTorch) in 14 of 58. The median difference was -0.004 and -0.014.
- On the larger tables with a random split, a tree model had the higher mean score in four of five cases, by 0.01 to 0.10. The fifth case (cpu_act) was a tie within 0.002.
- The Neural Network (PyTorch) had a higher mean score than the best tree model in four cases: diabetes (a linear model scored the same), breast cancer (by 0.003, below a logistic model), the grouped classes of the AMD REE table, and the grouped California housing table. The standard deviation between seeds in the two grouped cases (0.07 and 0.10) is larger than the difference.
- The Neural Network (PyTorch) scored above the MLP of scikit-learn in 10 of 14 cases, by 0.07 or less. The differences on the small tables are within the spread between seeds.
- A fit of a network on about 8,000 rows took 9 to 31 seconds on a CPU, and a fit of a tree model took about 2 seconds or less. Other jobs shared the CPU during the runs, so the times are approximate.

The comparison does not show what tuned settings give. A hyperparameter search of a network can change the order of the models on a table.

The script and the records of the comparison are not in the repository.
