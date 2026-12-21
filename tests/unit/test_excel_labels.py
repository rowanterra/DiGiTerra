"""Performance XLSX: full feature names and class names on the confusion matrix."""

import numpy as np

from python_scripts.helpers import _class_labels


def test_class_labels_come_from_the_report():
    report = {
        "Adelie": {"precision": 1.0},
        "Chinstrap": {"precision": 1.0},
        "Gentoo": {"precision": 1.0},
        "accuracy": 1.0,
        "macro avg": {"precision": 1.0},
        "weighted avg": {"precision": 1.0},
    }
    assert _class_labels(report, np.zeros((3, 3))) == ["Adelie", "Chinstrap", "Gentoo"]


def test_class_labels_fall_back_to_numbers_when_the_report_does_not_match():
    assert _class_labels({"accuracy": 1.0}, np.zeros((2, 2))) == ["0", "1"]


def test_feature_names_are_not_cut():
    import inspect

    from python_scripts import helpers

    assert "[:10]" not in inspect.getsource(helpers.write_to_excelClassifier)
    assert "[:10]" not in inspect.getsource(helpers.write_to_excelRegression)
    assert "[:10]" not in inspect.getsource(helpers.write_to_excelCluster)
