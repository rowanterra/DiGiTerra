"""Computer check: the launch line and the estimate for one run."""

from python_scripts import system_check as sc


def computer(ram=16.0, available=12.0, cores=8, disk=100.0):
    return {"ram_gb": ram, "available_ram_gb": available, "cores": cores, "free_disk_gb": disk}


def test_the_summary_reads_this_computer(tmp_path):
    out = sc.computer_summary(tmp_path)
    assert out["status"] in {"pass", "warn", "fail"}
    assert out["cores"] and out["cores"] >= 1
    assert out["ram_gb"] and out["ram_gb"] > 0
    assert out["free_disk_gb"] is not None
    assert out["line"].startswith("Computer check: ")
    for word in (" you", " your", " we ", "!"):
        assert word not in out["line"].lower()


def test_the_summary_marks_low_ram(monkeypatch, tmp_path):
    monkeypatch.setattr(sc, "_total_ram_bytes", lambda: 3 * sc.GB)
    out = sc.computer_summary(tmp_path)
    assert out["checks"]["ram"] == "fail" and out["status"] == "fail"
    monkeypatch.setattr(sc, "_total_ram_bytes", lambda: 6 * sc.GB)
    out = sc.computer_summary(tmp_path)
    assert out["checks"]["ram"] == "warn"


def test_a_small_run_passes():
    out = sc.run_estimate(333, 6, model="RF_classifier", workers=4, computer=computer())
    assert out["status"] == "pass"
    assert out["fits"] == 1
    assert "1 model fit." in out["line"]


def test_a_quadratic_memory_model_on_a_large_table_names_a_sample():
    out = sc.run_estimate(60000, 20, model="spectral", workers=1, computer=computer())
    assert out["status"] == "fail"
    assert "random sample of 5,000 rows" in out["line"]


def test_svm_on_a_large_table_warns_about_time_and_names_the_linear_model():
    out = sc.run_estimate(60000, 20, model="SVM", workers=1, computer=computer())
    assert out["status"] == "warn"
    assert "LinearSVR" in out["line"]


def test_parallel_fits_that_exceed_memory_name_fewer_workers():
    # Each Random Forest fit on 200,000 rows needs about 2.4 GB. Eight at a time
    # exceed 12 GB, three fit.
    out = sc.run_estimate(
        200000,
        30,
        model="RF",
        mode="advanced",
        search="randomized",
        iterations=50,
        search_folds=5,
        workers=8,
        computer=computer(),
    )
    assert out["status"] == "fail"
    assert "fits at a time in place of 8" in out["line"]


def test_automl_on_a_slow_computer_names_quick():
    out = sc.run_estimate(20000, 40, mode="automl", intensity="medium", workers=2, computer=computer(cores=2))
    assert out["status"] in {"warn", "fail"}
    assert "Quick intensity" in out["line"] or "sample" in out["line"] or "fits at a time" in out["line"]


def test_fit_counts():
    assert sc._fit_count("simple", None, None, None, None, None) == 1
    assert sc._fit_count("advanced", "randomized", 20, 3, None, None) == 61
    assert sc._fit_count("advanced", None, None, None, 5, None) == 6
    assert sc._fit_count("automl", None, None, None, None, "quick") == sc.AUTOML_FITS["quick"]


def _client():
    from app import app

    app.config["TESTING"] = True
    return app.test_client()


def test_the_launch_route_returns_a_line():
    out = _client().get("/system-check").get_json()
    assert out["status"] in {"pass", "warn", "fail"}
    assert out["line"].startswith("Computer check: ")


def test_the_run_route_is_empty_before_a_file_is_loaded():
    out = _client().post("/system-check/run", json={"mode": "simple", "model": "RF"}).get_json()
    assert out["status"] == "none" and out["line"] == ""
