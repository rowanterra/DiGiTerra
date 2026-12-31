# Third-party notices

DiGiTerra is MIT licensed (see `LICENSE`). The application imports the packages below at
runtime, and a PyInstaller build copies them into the distributed application. The
license column was read from each package's installed metadata on 2026-09-04 with
`importlib.metadata`, and from the license file in the distribution where the metadata
gave no expression; the full license text of each package is in its own distribution.

| Package | Version | License | Source |
| --- | --- | --- | --- |
| flask | 3.1.3 | BSD-3-Clause | https://github.com/pallets/flask/ |
| waitress | 3.0.2 | ZPL-2.1 | https://github.com/Pylons/waitress |
| matplotlib | 3.11.1 | Python Software Foundation License | https://matplotlib.org |
| numpy | 2.4.6 | BSD License | https://numpy.org |
| openpyxl | 3.1.5 | MIT | https://openpyxl.readthedocs.io |
| pandas | 3.1.2 | BSD License | https://pandas.pydata.org |
| scikit-learn | 1.9.1 | BSD-3-Clause | https://scikit-learn.org |
| scipy | 1.17.1 | BSD License | https://scipy.org/ |
| scikit-optimize | 0.10.2 | BSD 3-clause | https://scikit-optimize.readthedocs.io/en/latest/contents.html |
| seaborn | 0.13.2 | BSD License | https://github.com/mwaskom/seaborn |
| shap | 0.49.1 | MIT License | http://github.com/shap/shap |
| werkzeug | 3.1.9 | BSD-3-Clause | https://github.com/pallets/werkzeug/ |
| xlsxwriter | 3.3.7 | BSD-2-Clause | https://github.com/jmcnamara/XlsxWriter |
| pywebview | 5.4 | BSD License | https://pywebview.flowrl.com/ |
| pyarrow | 25.0.1 | Apache-2.0 | https://arrow.apache.org/ |
| prettytable | 3.18.0 | BSD-3-Clause | https://github.com/prettytable/prettytable |
| skops | 0.14.0 | MIT | https://github.com/skops-dev/skops |
| cryptography | 51.0.1 | Apache-2.0 OR BSD-3-Clause | https://github.com/pyca/cryptography |

The application for Red Hat Enterprise Linux (`build/build_redhat.sh`) also contains its window library, which the
source install and the other builds do not include. License read from the package metadata on 2026-12-28.

| Package | Version | License | Source |
| --- | --- | --- | --- |
| PySide6 with Qt and Qt WebEngine | 6.12.1 | LGPL-3.0-only (or GPL) | https://pyside.org |
| QtPy | 2.4.3 | MIT | https://github.com/spyder-ide/qtpy |
| XCB utility libraries | those of AlmaLinux 9 | MIT | https://xcb.freedesktop.org |

DiGiTerra keeps its MIT license and uses Qt under the LGPL version 3. The Qt libraries are unchanged and stay separate
files in `_internal/PySide6`, where a user can replace them. The folder `licenses` of the application has the license texts,
the licenses of all packages, and the addresses of the Qt source code. Qt offers some of its parts, such as Qt Virtual
Keyboard, under the GPL only. `build/DiGiTerra_Linux.spec` names the parts that go into the application, and those are
not among them.

The optional network models and TabICL 2 (`requirements/nn.txt`, `docs/NEURAL_NETWORKS.md`) use two more packages,
which the base install does not include. The tabicl package installs huggingface-hub (Apache-2.0),
tokenizers (Apache-2.0), einops (MIT), psutil (BSD-3-Clause), and tqdm (MPL-2.0 and MIT) at the versions that pip
selects. Licenses of tabicl and of the weights were read from the package and from the repository page on 2026-12-24.

| Package | Version | License | Source |
|---------|---------|---------|----------|
| torch | 2.16.0 | BSD-3-Clause for PyTorch. The package states other licenses for the libraries inside it. | https://pytorch.org |
| tabicl | 2.2.1 | BSD-3-Clause | https://github.com/soda-inria/tabicl |

The TabICL weights files (`tabicl-regressor-v2-20260212.ckpt`, `tabicl-classifier-v2-20260212.ckpt`) are not part of
DiGiTerra or of the tabicl package. A TabICL run downloads the file of its task from the Hugging Face repository
`jingang/TabICL`, which states the BSD-3-Clause license and asks for no account.

The optional boosting add-on (`requirements/boost.txt`) is not part of the base install
and is not copied into a PyInstaller build. License read from the package metadata on
2026-12-23.

| Package | Version | License | Source |
| --- | --- | --- | --- |
| lightgbm | 4.7.0 | MIT | https://github.com/lightgbm-org/LightGBM |
| catboost | 1.2.10 | Apache-2.0 | https://catboost.ai |

The frontend has no runtime JavaScript dependency. ESLint is a development
dependency only (see `scripts/frontend/package.json`).
