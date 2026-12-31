"""Join of the uploaded table with a second file: the counts of the check, the joined table, and the records."""

import io
import json
import time
import uuid
import zipfile

import numpy as np
import pandas as pd
import pytest

from core.flask_app import app
from core.state import get_session_storage
from python_scripts.preprocessing import join_tables as jt
from python_scripts.preprocessing.progress_tracker import get_result
from python_scripts.reporting.bundle import render_model_card
from python_scripts.reporting.run_code import _reasons
from tests.unit.test_features_2026_12_19 import _request, _upload


def _samples():
    return pd.DataFrame(
        {
            "sample": ["S1", "S2", "S3", "S4", "S5", "S6"],
            "site": ["A", "A", "B", "C", None, "b"],
            "pH": [6.1, 6.4, 7.0, 5.2, 6.6, 6.9],
        }
    )


def _sites():
    return pd.DataFrame({"site": ["A", "B", "D"], "depth": [10.0, 20.0, 40.0], "pH": [1, 2, 3]})


# ---- the check ------------------------------------------------------------


def test_the_check_counts_matched_unmatched_and_blank_rows_of_both_files():
    report = jt.check_join(_samples(), _sites(), ["site"], ["site"])
    assert report["first_rows"] == 6 and report["second_rows"] == 3
    assert report["first_rows_matched"] == 3
    assert report["first_rows_unmatched"] == 2  # C and b
    assert report["first_rows_blank"] == 1
    assert report["second_rows_matched"] == 2 and report["second_rows_unmatched"] == 1
    assert report["first_repeated_values"] == 1  # A is in two rows of the first file
    assert report["rows_multiply"] is False
    assert report["rows_if_one_row_per_value"] == {"all": 6, "matching": 3}
    assert report["examples"]["first_unmatched"] == ["C", "b"]
    assert report["examples"]["second_unmatched"] == ["D"]
    assert report["more_rows_if_case_ignored"] == 1
    assert report["added_columns"] == ["depth", "pH (file 2)"]
    assert report["renamed_columns"] == {"pH": "pH (file 2)"}
    assert report["joined_columns"] == 5


def test_the_check_counts_the_rows_of_a_join_with_repeated_values_in_the_second_file():
    sites = pd.concat([_sites(), pd.DataFrame({"site": ["A", "A", "D"], "depth": [11.0, 12.0, 41.0], "pH": 0})])
    report = jt.check_join(_samples(), sites, ["site"], ["site"])
    assert report["rows_multiply"] is True
    assert report["multiplying_values"] == 1  # A; D repeats and is not in the first file
    assert report["second_repeated_values"] == 2 and report["second_largest_repeat"] == 3
    # Two rows of the first file have A, and each gets three rows.
    assert report["rows_if_all_repeats"] == {"all": 2 * 3 + 1 + 3, "matching": 2 * 3 + 1}
    assert report["examples"]["second_repeated"] == ["A"]
    assert any("more than one row of the second file" in m for m in report["messages"])


def test_a_repeat_outside_the_first_file_does_not_stop_the_join():
    sites = pd.concat([_sites(), pd.DataFrame({"site": ["D"], "depth": [41.0], "pH": [0]})])
    report = jt.check_join(_samples(), sites, ["site"], ["site"])
    assert report["rows_multiply"] is False and report["second_repeated_values"] == 1
    joined, record = jt.join_tables(_samples(), sites, ["site"], ["site"])
    assert len(joined) == 6 and record["repeated_values"] == "none in the matching rows"


def test_numbers_compare_as_numbers_and_text_keeps_its_zeros():
    first = pd.DataFrame({"id": [1, 2, 3]})
    assert (
        jt.check_join(first, pd.DataFrame({"id": [1.0, 2.0, 9.0], "v": 1}), ["id"], ["id"])["first_rows_matched"] == 2
    )
    assert (
        jt.check_join(first, pd.DataFrame({"id": ["1", " 2 ", "x"], "v": 1}), ["id"], ["id"])["first_rows_matched"] == 2
    )
    assert jt.check_join(first, pd.DataFrame({"id": ["001", "002"], "v": 1}), ["id"], ["id"])["first_rows_matched"] == 0
    assert jt.key_series(pd.DataFrame({"id": [1.5, np.nan]}), ["id"]).tolist() == ["1.5", None]


def test_a_blank_matches_no_row_also_no_blank_of_the_other_file():
    first = pd.DataFrame({"k": ["a", None, ""], "x": [1, 2, 3]})
    second = pd.DataFrame({"k": [None, "a", " "], "v": [7, 8, 9]})
    joined, record = jt.join_tables(first, second, ["k"], ["k"])
    assert joined["v"].tolist()[0] == 8 and joined["v"].isna().tolist() == [False, True, True]
    assert record["first_rows_blank"] == 2 and record["second_rows_not_used"] == 2


def test_two_pairs_of_columns_match_on_both():
    first = pd.DataFrame({"site": ["A", "A", "B"], "year": [2020, 2021, 2020], "x": [1, 2, 3]})
    second = pd.DataFrame({"Site": ["A", "B", "A"], "Year": [2021, 2020, 2019], "rain": [5.0, 6.0, 7.0]})
    joined, _ = jt.join_tables(first, second, ["site", "year"], ["Site", "Year"])
    assert joined.columns.tolist() == ["site", "year", "x", "rain"]
    assert joined["rain"].isna().tolist() == [True, False, False] and joined["rain"].tolist()[1:] == [5.0, 6.0]


# ---- the join ---------------------------------------------------------------


def test_keep_all_keeps_every_row_in_the_order_of_the_first_file():
    joined, record = jt.join_tables(_samples(), _sites(), ["site"], ["site"])
    assert joined["sample"].tolist() == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert joined.columns.tolist() == ["sample", "site", "pH", "depth", "pH (file 2)"]
    assert joined["depth"].tolist()[:3] == [10.0, 10.0, 20.0] and joined["depth"].isna().tolist()[3:] == [True] * 3
    assert joined["pH"].tolist() == _samples()["pH"].tolist()
    assert record["rows_before"] == 6 and record["rows_after"] == 6 and record["columns_after"] == 5
    assert record["first_rows_matched"] == 3 and record["second_rows_not_used"] == 1


def test_keep_matching_keeps_the_rows_with_a_match():
    joined, record = jt.join_tables(_samples(), _sites(), ["site"], ["site"], keep="matching")
    assert joined["sample"].tolist() == ["S1", "S2", "S3"] and record["rows_after"] == 3
    assert joined.index.tolist() == [0, 1, 2]


def test_ignore_case_matches_b_with_B():
    joined, record = jt.join_tables(_samples(), _sites(), ["site"], ["site"], ignore_case=True)
    assert joined["depth"].tolist()[5] == 20.0 and record["first_rows_matched"] == 4 and record["ignore_case"] is True


def test_repeated_values_stop_the_join_until_a_rule_is_sent():
    sites = pd.concat([_sites(), pd.DataFrame({"site": ["A"], "depth": [11.0], "pH": [0]})], ignore_index=True)
    with pytest.raises(jt.JoinRefused, match="more than one row of the second file"):
        jt.join_tables(_samples(), sites, ["site"], ["site"])
    first_rule, record = jt.join_tables(_samples(), sites, ["site"], ["site"], repeated="first")
    assert len(first_rule) == 6 and first_rule["depth"].tolist()[:2] == [10.0, 10.0]
    assert record["repeated_values"] == "first"
    every, record = jt.join_tables(_samples(), sites, ["site"], ["site"], repeated="all")
    assert every["sample"].tolist() == ["S1", "S1", "S2", "S2", "S3", "S4", "S5", "S6"]
    assert every["depth"].tolist()[:4] == [10.0, 11.0, 10.0, 11.0]
    assert record["rows_after"] == 8 and record["repeated_values"] == "all"


def test_the_join_equals_a_pandas_merge_on_a_table_with_unique_values():
    rng = np.random.default_rng(4)
    first = pd.DataFrame({"id": rng.permutation(200), "x": rng.normal(size=200)})
    second = pd.DataFrame({"id": rng.permutation(260)[:150], "v": rng.normal(size=150)})
    joined, _ = jt.join_tables(first, second, ["id"], ["id"])
    expected = first.merge(second, how="left", on="id")
    pd.testing.assert_frame_equal(joined, expected)


def test_requests_that_name_no_join_are_refused_with_the_reason():
    with pytest.raises(jt.JoinRefused, match="no column named"):
        jt.check_join(_samples(), _sites(), ["nope"], ["site"])
    with pytest.raises(jt.JoinRefused, match="same number"):
        jt.check_join(_samples(), _sites(), ["site", "sample"], ["site"])
    with pytest.raises(jt.JoinRefused, match="Select a matching column"):
        jt.check_join(_samples(), _sites(), [], [])
    with pytest.raises(jt.JoinRefused, match="no row of the first file"):
        jt.join_tables(_samples(), _sites(), ["sample"], ["site"])
    with pytest.raises(jt.JoinRefused, match="rows to keep"):
        jt.join_tables(_samples(), _sites(), ["site"], ["site"], keep="outer")
    with pytest.raises(jt.JoinRefused, match="The limit is 20 cells"):
        jt.join_tables(_samples(), _sites(), ["site"], ["site"], max_cells=20)


def test_a_third_name_clash_gets_a_number():
    first = pd.DataFrame({"k": [1], "v": [1], "v (file 2)": [1]})
    names = jt.added_column_names(first, pd.DataFrame({"k": [1], "v": [2]}), ["k"])
    assert names == {"v": "v (file 2, 2)"}


def test_the_sentence_of_a_join_states_the_files_the_columns_and_the_counts():
    _, record = jt.join_tables(_samples(), _sites(), ["site"], ["site"])
    record["second_file"] = {"filename": "sites.csv"}
    text = jt.describe_join(record)
    assert text == (
        "The table was joined with sites.csv on site, and every row of the first file was kept. "
        "The table has 6 rows (6 before the join) and 2 added columns. 3 rows of the first file had a match. "
        "The added columns are blank in 3 rows with no match."
    )
    assert jt.describe_joins([]) is None and jt.describe_joins([record]) == text


# ---- the routes ---------------------------------------------------------------


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _second(frame, name="sites.csv", **form):
    data = {"file": (io.BytesIO(frame.to_csv(index=False).encode()), name)}
    data.update({k: json.dumps(v) if isinstance(v, list) else v for k, v in form.items()})
    return data


def _post(client, route, frame, **form):
    return client.post(route, data=_second(frame, **form), content_type="multipart/form-data")


def _store(client):
    return get_session_storage(client.get_cookie("digiterra_session").value)


def test_the_check_route_suggests_the_same_name_column_with_the_most_matches(client):
    assert _upload(client, _samples(), name="samples.csv").status_code == 200
    r = _post(client, "/join/check", _sites())
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    # site and pH have the same name in both files. site has 3 matching rows and pH has none.
    assert body["suggested"] == ["site", "site"]
    assert body["check"]["first_rows_matched"] == 3
    assert body["second_file"] == {"filename": "sites.csv", "rows": 3, "columns": 3}
    assert body["second_columns"] == ["site", "depth", "pH"]
    # The check changes no table.
    assert _store(client)["data"].columns.tolist() == ["sample", "site", "pH"]
    assert "joins" not in _store(client)["data_fingerprint"]


def test_the_check_route_counts_the_columns_of_the_request(client):
    _upload(client, _samples(), name="samples.csv")
    r = _post(client, "/join/check", _sites(), firstColumns=["site"], secondColumns=["site"], ignoreCase="true")
    assert r.get_json()["check"]["first_rows_matched"] == 4
    r = _post(client, "/join/check", _sites(), firstColumns=["site"], secondColumns=["nope"])
    assert r.status_code == 400 and "no column named 'nope'" in r.get_json()["error"]


def test_a_join_without_an_uploaded_table_or_a_second_file_is_refused(client):
    r = _post(client, "/join/apply", _sites(), firstColumns=["site"], secondColumns=["site"])
    assert r.status_code == 400 and "Upload a file first" in r.get_json()["error"]
    _upload(client, _samples())
    r = client.post("/join/apply", data={"firstColumns": '["site"]'}, content_type="multipart/form-data")
    assert r.status_code == 400 and "no second file" in r.get_json()["error"]
    r = client.post("/join/check", data={"file": (io.BytesIO(b"x"), "notes.docx")}, content_type="multipart/form-data")
    assert r.status_code == 400 and "file type" in r.get_json()["error"]


def test_the_apply_route_replaces_the_table_and_records_the_join(client):
    _upload(client, _samples(), name="samples.csv")
    before = dict(_store(client)["data_fingerprint"])
    r = _post(client, "/join/apply", _sites(), firstColumns=["site"], secondColumns=["site"])
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["rows"] == 6 and body["numcols"] == 5
    assert body["columns"] == ["sample", "site", "pH", "depth", "pH (file 2)"]
    assert body["filename"] == "samples.csv" and body["second_filename"] == "sites.csv"
    assert body["join_note"].startswith("The table was joined with sites.csv on site, and")
    store = _store(client)
    assert store["data"].columns.tolist() == body["columns"] and len(store["data"]) == 6
    record = store["data_fingerprint"]
    assert record["sha256"] == before["sha256"] and record["filename"] == "samples.csv"
    assert record["rows"] == 6 and record["columns"] == 5
    assert record["file_rows"] == 6 and record["file_columns"] == 3
    join = record["joins"][0]
    assert join["second_file"]["filename"] == "sites.csv" and len(join["second_file"]["sha256"]) == 64
    assert join["second_file"]["rows"] == 3
    assert join["first_columns"] == ["site"] and join["keep"] == "all" and join["rows_after"] == 6
    json.dumps(record)  # the session file and the run record are JSON
    # The joined table is a file of the session.
    assert body["table_file"] == "joined_table.csv"
    saved = pd.read_csv(io.BytesIO(client.get("/download/joined_table.csv").data))
    assert saved.columns.tolist() == body["columns"] and len(saved) == 6
    assert saved["depth"].tolist()[:3] == [10.0, 10.0, 20.0]


def test_a_refused_join_leaves_the_table_as_uploaded(client):
    _upload(client, _samples())
    sites = pd.concat([_sites(), pd.DataFrame({"site": ["A"], "depth": [11.0], "pH": [0]})])
    r = _post(client, "/join/apply", sites, firstColumns=["site"], secondColumns=["site"])
    assert r.status_code == 400 and "Select a rule for repeated values" in r.get_json()["error"]
    assert _store(client)["data"].columns.tolist() == ["sample", "site", "pH"]
    r = _post(client, "/join/apply", sites, firstColumns=["site"], secondColumns=["site"], repeated="first")
    assert r.status_code == 200 and r.get_json()["rows"] == 6


def test_a_second_join_adds_a_second_record(client):
    _upload(client, _samples())
    _post(client, "/join/apply", _sites(), firstColumns=["site"], secondColumns=["site"])
    labs = pd.DataFrame({"sample": ["S1", "S2"], "lab": ["x", "y"]})
    r = _post(client, "/join/apply", labs, name="labs.csv", firstColumns=["sample"], secondColumns=["sample"])
    assert r.status_code == 200 and r.get_json()["columns"][-1] == "lab"
    record = _store(client)["data_fingerprint"]
    assert [j["second_file"]["filename"] for j in record["joins"]] == ["sites.csv", "labs.csv"]
    assert record["file_columns"] == 3 and record["columns"] == 6


def test_detection_limit_cells_of_the_second_file_wait_for_the_rule(client):
    _upload(client, _samples())
    sites = pd.DataFrame({"site": ["A", "B", "C"], "Fe": ["<0.5", "1.2", "3.4"], "Mn": ["--", "2", "3"]})
    r = _post(client, "/join/apply", sites, firstColumns=["site"], secondColumns=["site"])
    body = r.get_json()
    assert body["detection_limit_count"] == 2  # two rows of the first file have site A
    assert "The column 'Mn' has 1 cell that is not a number" in body["missing_codes_note"]
    store = _store(client)
    assert store["detection_limits"] == {"rule": None, "columns": {}}
    assert store["detection_limits_pending"]["source"]["Fe"][:3] == ["<0.5", "<0.5", "1.2"]
    assert store["missing_codes"]["Mn"]["count"] == 1
    # Model Preprocessing then applies the rule to the joined table.
    r = client.post(
        "/preprocess", json={"indicators": [2, 3], "predictors": [4], "stratify": 0, "detectionLimitRule": "half"}
    )
    assert r.status_code == 200, r.get_json()
    assert _store(client)["data"]["Fe"].tolist()[:3] == [0.25, 0.25, 1.2]


def test_a_rule_sent_at_upload_applies_to_the_second_file(client):
    first = _samples().assign(As=["<2", "3", "4", "5", "6", "7"])
    assert _upload(client, first, detectionLimitRule="limit").status_code == 200
    sites = pd.DataFrame({"site": ["A", "B", "C"], "Fe": ["<0.5", "1.2", "3.4"]})
    r = _post(client, "/join/apply", sites, firstColumns=["site"], secondColumns=["site"])
    assert r.status_code == 200, r.get_json()
    store = _store(client)
    assert store["data"]["Fe"].tolist()[:3] == [0.5, 0.5, 1.2] and store["data"]["As"].tolist()[0] == 2.0
    assert store["detection_limits"]["rule"] == "limit"
    assert set(store["detection_limits"]["columns"]) == {"As", "Fe"}
    assert "detection_limits_pending" not in store


def test_a_join_after_the_rule_of_model_preprocessing_starts_from_the_cells_of_the_file(client):
    first = _samples().assign(As=["<2", "3", "4", "5", "6", "7"])
    _upload(client, first)
    client.post("/preprocess", json={"indicators": [2], "predictors": [3], "stratify": 0, "detectionLimitRule": "zero"})
    assert _store(client)["data"]["As"].tolist()[0] == 0.0
    r = _post(client, "/join/apply", _sites(), firstColumns=["site"], secondColumns=["site"], keep="matching")
    assert r.status_code == 200 and r.get_json()["detection_limit_count"] == 1
    store = _store(client)
    assert store["data"]["As"].tolist() == ["<2", "3", "4"]
    assert store["detection_limits_pending"]["source"]["As"] == ["<2", "3", "4"]


def test_the_run_record_the_model_card_and_the_run_notes_state_the_join(client):
    rng = np.random.default_rng(0)
    n = 120
    first = pd.DataFrame({"sample": [f"S{i}" for i in range(n)], "a": rng.normal(size=n), "b": rng.normal(size=n)})
    second = pd.DataFrame({"sample": first["sample"][::-1].tolist(), "c": rng.normal(size=n)})
    second["y"] = 2 * first["a"][::-1].to_numpy() + second["c"] + rng.normal(scale=0.1, size=n)
    _upload(client, first, name="x.csv")
    r = _post(client, "/join/apply", second, name="targets.csv", firstColumns=["sample"], secondColumns=["sample"])
    assert r.status_code == 200, r.get_json()
    r = client.post("/preprocess", json={"indicators": [1, 2, 3], "predictors": [4], "stratify": 0})
    assert r.status_code == 200, r.get_json()
    r = client.post("/process", json=_request([1, 2, 3], [4], "Linear"))
    assert r.status_code in (200, 202), r.get_json()
    result = None
    for _ in range(2400):
        result = get_result(r.get_json()["session_id"])
        if result is not None:
            break
        time.sleep(0.25)
    assert result is not None and "error" not in result, result
    assert result["join_note"].startswith("The table was joined with targets.csv on sample, and")
    assert float(result["valscore"]) > 0.9  # the rows of the two files are aligned by sample
    manifest = json.loads(client.get("/download/manifest.json").data)
    join = manifest["data"]["joins"][0]
    assert join["second_file"]["filename"] == "targets.csv" and join["rows_after"] == n
    assert join["added_columns"] == ["c", "y"]
    assert client.get("/download/joined_table.csv").status_code == 200  # the file is there after a run
    card = render_model_card(manifest)
    assert "Joined files" in card and "targets.csv" in card and join["second_file"]["sha256"] in card
    reasons = _reasons(_store(client), {}, "regression", "Linear", None)
    assert "The table is a join of two files." in reasons
    code = client.get("/run-code").get_json()
    assert code["available"] is False and "The table is a join of two files." in code["reasons"]


def test_a_join_costs_the_request_budget_as_an_upload_does(monkeypatch):
    from core import security

    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.setenv("DIGITERRA_TRUSTED_PROXIES", "127.0.0.1/32")
    monkeypatch.setenv("DIGITERRA_REQUIRE_CSRF", "0")
    monkeypatch.setenv("DIGITERRA_RATE_PER_MINUTE", "6")
    monkeypatch.setenv("DIGITERRA_RATE_BURST", "24")
    monkeypatch.setenv("DIGITERRA_ISOLATE_WORK", "0")
    monkeypatch.setenv("DIGITERRA_SESSION_BACKEND", "memory")
    security.reset_rate_state()
    headers = {"X-Forwarded-User": "rowan"}
    form = {"firstColumns": ["site"], "secondColumns": ["site"]}

    def send(route):
        return app.test_client().post(
            route, data=_second(_sites(), **form), content_type="multipart/form-data", headers=headers
        )

    try:
        # A check takes 4 and a join takes 10 of the 24 tokens. No table is uploaded, so each
        # request that the limit lets through gets status 400.
        assert [send("/join/apply").status_code, send("/join/apply").status_code] == [400, 400]
        assert send("/join/check").status_code == 400
        assert send("/join/check").status_code == 429
    finally:
        security.reset_rate_state()


# --- a join and past-value columns ------------------------------------------------

PAST = {"timeColumn": "date", "siteColumn": "site", "columns": ["x"], "stepsBack": "1", "meanOver": ""}


def _readings(n=12):
    """Daily readings of two sites."""
    rows = []
    for site in ("A", "B"):
        for i, stamp in enumerate(pd.date_range("2024-01-01", periods=n, freq="D")):
            rows.append((site, stamp.strftime("%Y-%m-%d"), float(i) + (100.0 if site == "B" else 0.0)))
    return pd.DataFrame(rows, columns=["site", "date", "x"])


def _site_facts(repeat=False):
    rows = [("A", 310.0), ("B", 455.0)] + ([("A", 999.0)] if repeat else [])
    return pd.DataFrame(rows, columns=["site", "elevation"])


def test_a_join_removes_past_value_columns_and_states_it(client):
    _upload(client, _readings(), name="readings.csv")
    added = client.post("/past-values", json=PAST).get_json()
    assert added["columns"][-1] == "x [1 d before]"
    check = _post(client, "/join/check", _site_facts(), firstColumns=["site"], secondColumns=["site"]).get_json()
    assert check["first_columns"] == ["site", "date", "x"]
    r = _post(
        client, "/join/apply", _site_facts(repeat=True), firstColumns=["site"], secondColumns=["site"], repeated="all"
    )
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["rows"] == 36 and body["columns"] == ["site", "date", "x", "elevation"]
    assert body["past_values_removed"] == ["x [1 d before]"]
    assert "past-value column was removed" in body["past_values_removed_note"]
    assert body["past_values_removed_note"] in body["warnings"]
    store = _store(client)
    assert "past_values" not in store
    assert list(store["data"].columns) == ["site", "date", "x", "elevation"]
    # A later request for past values starts from the joined table and not from stale columns.
    again = client.post("/past-values", json=PAST)
    assert again.status_code == 400 and "share a site and a time" in again.get_json()["error"]
    assert list(_store(client)["data"].columns) == ["site", "date", "x", "elevation"]


def test_a_join_without_past_value_columns_states_no_removal(client):
    _upload(client, _readings(), name="readings.csv")
    body = _post(client, "/join/apply", _site_facts(), firstColumns=["site"], secondColumns=["site"]).get_json()
    assert "past_values_removed" not in body and "warnings" not in body


def test_a_past_value_column_is_not_a_column_of_the_join(client):
    _upload(client, _readings(), name="readings.csv")
    client.post("/past-values", json=PAST)
    second = pd.DataFrame({"x [1 d before]": [1.0, 2.0], "k": [5, 6]})
    r = _post(client, "/join/apply", second, firstColumns=["x [1 d before]"], secondColumns=["x [1 d before]"])
    assert r.status_code == 400 and "no column named" in r.get_json()["error"]
    # A refused join leaves the past-value columns and their record.
    store = _store(client)
    assert "x [1 d before]" in store["data"].columns and store["past_values"]["new_columns"] == ["x [1 d before]"]


def test_past_values_after_a_join_equal_the_past_values_of_the_first_file(client):
    readings = _readings()
    _upload(client, readings, name="readings.csv")
    alone = client.post("/past-values", json=PAST)
    expected = _store(client)["data"]["x [1 d before]"].to_numpy()
    assert alone.status_code == 200
    _upload(client, readings, name="readings.csv")
    r = _post(
        client, "/join/apply", _site_facts(repeat=True), firstColumns=["site"], secondColumns=["site"], repeated="first"
    )
    assert r.status_code == 200 and r.get_json()["rows"] == len(readings)
    body = client.post("/past-values", json=PAST).get_json()
    assert body["columns"] == ["site", "date", "x", "elevation", "x [1 d before]"]
    got = _store(client)["data"]["x [1 d before]"].to_numpy()
    assert np.array_equal(got, expected, equal_nan=True)
    assert np.nansum(got) > 0


def test_past_values_are_refused_on_a_join_that_repeats_site_and_time_rows(client):
    _upload(client, _readings(), name="readings.csv")
    r = _post(
        client, "/join/apply", _site_facts(repeat=True), firstColumns=["site"], secondColumns=["site"], repeated="all"
    )
    assert r.status_code == 200 and r.get_json()["rows"] == 36
    refused = client.post("/past-values", json=PAST)
    assert refused.status_code == 400
    assert "24 rows share a site and a time" in refused.get_json()["error"]
    store = _store(client)
    assert "past_values" not in store and list(store["data"].columns) == ["site", "date", "x", "elevation"]


# --- audit findings 8 and 13 --------------------------------------------------------


def test_a_number_typed_as_text_equals_the_number_and_text_with_zeros_stays_text():
    first = pd.DataFrame({"k": [2, 3, 7], "a": [1, 2, 3]})
    second = pd.DataFrame({"k": ["2.0", " 3 ", "007", "x"], "b": [10, 20, 30, 40]})
    report = jt.check_join(first, second, ["k"], ["k"])
    assert report["first_rows_matched"] == 2 and report["first_rows_unmatched"] == 1
    joined, _ = jt.join_tables(first, second, ["k"], ["k"])
    assert joined["b"].tolist()[:2] == [10, 20] and pd.isna(joined["b"].iloc[2])
    assert jt._cell_text("1e3", False) == "1e3" and jt._cell_text("-0.50", False) == jt._cell_text(-0.5, False)


def test_a_date_cell_equals_a_date_as_text():
    first = pd.DataFrame(
        {"d": pd.to_datetime(["2024-01-01 00:00", "2024-01-02 06:30", "2024-01-03 00:00"]), "a": [1, 2, 3]}
    )
    second = pd.DataFrame(
        {"d": ["2024-01-01", "2024-01-02T06:30", "2024-01-03 00:00:00", "1/4/2024"], "b": [1, 2, 3, 4]}
    )
    report = jt.check_join(first, second, ["d"], ["d"])
    assert report["first_rows_matched"] == 3 and report["second_rows_unmatched"] == 1


def test_the_sentences_of_the_check_agree_in_number():
    first = pd.DataFrame({"k": ["a", "b", None], "v": [1, 2, 3]})
    second = pd.DataFrame({"k": ["a", "z"], "w": [1, 2]})
    text = " ".join(jt.describe_check(jt.check_join(first, second, ["k"], ["k"])))
    assert "1 of 3 rows of the first file has a match" in text
    assert "1 row of the first file has no match" in text and "blank in this row" in text
    assert "1 row of the first file has a blank in a matching column and matches no row" in text
    assert "1 of 2 rows of the second file matches no row of the first file" in text and "This row is not" in text
    assert " row of the first file have " not in text


def test_the_sentences_follow_the_rows_to_keep():
    first = pd.DataFrame({"k": ["a", "b", "c", None], "v": [1, 2, 3, 4]})
    second = pd.DataFrame({"k": ["a", "a", "z"], "w": [1, 2, 3]})
    report = jt.check_join(first, second, ["k"], ["k"])
    every, matching = " ".join(report["messages"]), " ".join(report["messages_matching"])
    assert "The added columns are blank in these rows." in every and "leaves out" not in every
    assert "The joined table leaves out these rows." in matching and "columns are blank" not in matching
    for keep, text in (("all", every), ("matching", matching)):
        joined, _ = jt.join_tables(first, second, ["k"], ["k"], keep=keep, repeated="all")
        assert f"A join that keeps every match has {len(joined):,} rows." in text


def _train_on(client, features, target):
    """Train Linear on columns by position (1 for the first column) and return the result."""
    r = client.post("/preprocess", json={"indicators": features, "predictors": [target], "stratify": 0})
    assert r.status_code == 200, r.get_json()
    r = client.post("/process", json=_request(features, [target], "Linear"))
    assert r.status_code in (200, 202), r.get_json()
    for _ in range(2400):
        result = get_result(r.get_json()["session_id"])
        if result is not None:
            return result
        time.sleep(0.25)
    raise AssertionError("the run did not finish")


def test_file_rows_after_a_join_of_matching_rows_are_rows_of_the_uploaded_file(client):
    rng = np.random.default_rng(2)
    first = pd.DataFrame({"id": np.arange(100), "x": rng.normal(size=100)})
    first["y"] = (first.x * 2 + rng.normal(size=100) * 0.3).round(6)
    second = pd.DataFrame({"id": rng.permutation(100)[:80], "w": rng.normal(size=80)})
    _upload(client, first, name="first.csv")
    r = _post(client, "/join/apply", second, firstColumns=["id"], secondColumns=["id"], keep="matching")
    assert r.status_code == 200
    kept = np.flatnonzero(first["id"].isin(second["id"]).to_numpy())
    assert _store(client)["file_rows"] == [int(p) + 2 for p in kept]
    assert r.get_json()["columns"] == ["id", "x", "y", "w"]
    result = _train_on(client, [1, 3], 2)
    rows = pd.read_csv(io.BytesIO(client.get("/download/test_row_predictions.csv").data))
    assert len(rows) >= 10
    assert np.allclose(first["y"].to_numpy()[rows["File row"].to_numpy() - 2], rows["Measured y"].to_numpy())
    for item in result["largest_errors"]["items"]:
        assert first["y"].iloc[item["file_row"] - 2] == pytest.approx(item["measured"])


def test_a_join_that_keeps_every_row_once_leaves_no_list_of_file_rows(client):
    _upload(client, _samples(), name="samples.csv")
    assert _post(client, "/join/apply", _sites(), firstColumns=["site"], secondColumns=["site"]).status_code == 200
    assert "file_rows" not in _store(client)


def test_copied_rows_of_a_join_have_the_file_row_of_the_first_file(client):
    _upload(client, _readings(n=3), name="readings.csv")
    form = {"firstColumns": ["site"], "secondColumns": ["site"], "repeated": "all"}
    assert _post(client, "/join/apply", _site_facts(repeat=True), **form).status_code == 200
    assert _store(client)["file_rows"] == [2, 2, 3, 3, 4, 4, 5, 6, 7]


def test_blank_lines_of_a_text_file_do_not_shift_the_file_rows(client):
    lines = ["x,y", "1,10", "", "2,20", "   ", "3,30", '4,"4', "", '0"', "5,50", ""]
    data = {"file": (io.BytesIO("\n".join(lines).encode()), "gaps.csv")}
    assert client.post("/upload", data=data, content_type="multipart/form-data").status_code == 200
    store = _store(client)
    assert len(store["data"]) == 5
    # A spreadsheet program shows the rows 2, 4, 6, 7 and 8. The quoted cell of row 7 has two line breaks.
    assert store["file_rows"] == [2, 4, 6, 7, 8]
    # A new file without blank lines has no list.
    _upload(client, _samples(), name="samples.csv")
    assert "file_rows" not in _store(client)


def test_a_last_blank_line_gives_no_list_of_file_rows(tmp_path):
    from core.helpers import text_file_rows

    path = tmp_path / "t.csv"
    path.write_text("x,y\n1,2\n3,4\n\n\n")
    assert text_file_rows(str(path), 2) is None
    path.write_text("\n\nx;y\n1;2\n\n3;4\n")
    assert text_file_rows(str(path), 2) == [4, 6]
    assert text_file_rows(str(path), 5) is None


def test_the_rows_of_a_run_and_what_if_use_the_list_of_file_rows():
    from python_scripts import what_if
    from python_scripts.preprocessing import holdout_rows as hr

    listed = [2, 4, 4, 9]
    rows = hr.build_holdout_rows("regression", [1.0, 2.0, 3.0], [1.5, 2.0, 5.0], index=[0, 2, 3], target_names=["y"])
    assert [i["file_row"] for i in hr.largest_errors(rows, file_rows=listed)["items"]] == [9, 2, 4]
    assert hr.holdout_table(rows, file_rows=listed)["File row"].tolist() == [2, 4, 9]
    assert hr.holdout_table(rows)["File row"].tolist() == [2, 4, 5]
    assert hr.table_file_rows({"file_rows": listed, "data": pd.DataFrame({"a": [1, 2, 3]})}) is None
    table = pd.DataFrame({"a": [10.0, 20.0, 30.0, 40.0], "y": [1.0, 2.0, 3.0, 4.0]})
    fields = [{"name": "a", "kind": "number", "start": 0.0}]
    assert what_if._row_values(table, fields, ["y"], 9, listed=listed)["values"] == {"a": 40.0}
    assert what_if._row_values(table, fields, ["y"], 4, listed=listed)["values"] == {"a": 20.0}
    assert what_if._row_values(table, fields, ["y"], 3)["values"] == {"a": 20.0}
    with pytest.raises(what_if.WhatIfError, match="no file row 3"):
        what_if._row_values(table, fields, ["y"], 3, listed=listed)


# --- findings of the Windows tests on 8fad678 -----------------------------------------


def test_a_whole_number_of_any_size_has_one_comparison_text():
    big = 1000000000000000
    for value in (big, float(big), f"{big}.0", f"{big}", np.int64(big), np.float64(big)):
        assert jt._cell_text(value, False) == str(big), repr(value)
    assert jt._cell_text(1e20, False) == jt._cell_text("100000000000000000000", False) == "1" + "0" * 20
    assert jt._cell_text(7.0, False) == jt._cell_text("7.00", False) == jt._cell_text(7, False) == "7"
    assert jt._cell_text("-0.0", False) == jt._cell_text(0, False) == "0"
    assert jt._cell_text(2.5, False) == jt._cell_text("2.50", False) == "2.5"
    assert jt._cell_text("007", False) == "007" and jt._cell_text(float("inf"), False) == "inf"
    first = pd.DataFrame({"id": [big, big + 1], "a": [1, 2]})
    second = pd.DataFrame({"id": [float(big), float(big + 1)], "b": [5, 6]})
    joined, record = jt.join_tables(first, second, ["id"], ["id"])
    assert record["first_rows_matched"] == 2 and joined["b"].tolist() == [5, 6]


def test_the_check_states_that_text_with_zeros_in_front_is_not_a_number():
    first = pd.DataFrame({"id": [7, 8, 10], "a": [1, 2, 3]})
    second = pd.DataFrame({"id": ["007", "8", "W-10"], "b": [5, 6, 7]})
    report = jt.check_join(first, second, ["id"], ["id"])
    assert report["first_rows_matched"] == 1 and report["leading_zero_values"] == ["007"]
    assert any("007 does not equal 7" in m for m in report["messages"])
    plain = jt.check_join(first, pd.DataFrame({"id": [7, 8, 10], "b": [1, 2, 3]}), ["id"], ["id"])
    assert not any("zeros in front" in m for m in plain["messages"])


def test_the_file_of_the_joined_table_shows_whole_number_ids_without_a_decimal_point(client):
    first = pd.DataFrame({"id": [7, 8, None, 10], "v": [1.5, 2.0, 3.0, 4.0]})
    second = pd.DataFrame({"id": [7, 8, 10.0], "w": [1, 2, 3]})
    _upload(client, first, name="ids.csv")
    assert str(_store(client)["data"]["id"].dtype) == "float64"
    body = _post(client, "/join/apply", second, firstColumns=["id"], secondColumns=["id"]).get_json()
    lines = client.get(f"/download/{body['table_file']}").data.decode().splitlines()
    assert lines[0] == "id,v,w" and [line.split(",")[0] for line in lines[1:]] == ["7", "8", "", "10"]
    # The other columns and the table of the session are as before.
    assert lines[2].split(",")[1] == "2.0" and str(_store(client)["data"]["id"].dtype) == "float64"


def test_a_locked_file_of_the_joined_table_gives_the_next_name_or_a_reason(client, monkeypatch):
    import os as _os

    from routes import join as join_route

    _upload(client, _samples(), name="samples.csv")
    form = {"firstColumns": ["site"], "secondColumns": ["site"]}
    assert _post(client, "/join/apply", _sites(), **form).get_json()["table_file"] == "joined_table.csv"
    real = _os.replace
    locked = {"joined_table.csv"}

    def replace(source, target):
        if _os.path.basename(str(target)) in locked:
            raise PermissionError(13, "Permission denied")
        return real(source, target)

    monkeypatch.setattr(join_route.os, "replace", replace)
    # Another program has joined_table.csv open: the new table has the next name.
    _upload(client, _samples(), name="samples.csv")
    body = _post(client, "/join/apply", _sites().rename(columns={"depth": "deep"}), **form).get_json()
    assert body["table_file"] == "joined_table_2.csv" and "table_file_note" not in body
    assert "deep" in client.get("/download/joined_table_2.csv").data.decode().splitlines()[0]
    # No name can be written: the response and the sentences of the page give the reason.
    locked.update(f"joined_table_{n}.csv" for n in range(2, 6))
    _upload(client, _samples(), name="samples.csv")
    body = _post(client, "/join/apply", _sites(), **form).get_json()
    assert body["table_file"] is None and "another program has the file open" in body["table_file_note"]
    assert body["table_file_note"] in body["warnings"]
    assert not list(join_route.ensure_user_vis_dir().glob("*.tmp"))


def test_the_prediction_message_names_the_join_for_a_missing_joined_column():
    from python_scripts.app_prediction import _joined_columns_hint

    record = {"added_columns": ["elev", "pH (file 2)"], "second_file": {"filename": "sites.csv"}}
    store = {"data_fingerprint": {"joins": [record]}}
    hint = _joined_columns_hint(store, ["elev", "x"])
    assert "The column elev came from the join with sites.csv" in hint and "Joined Table CSV" in hint
    assert "The columns elev, pH (file 2) came" in _joined_columns_hint(store, ["elev", "pH (file 2)"])
    assert _joined_columns_hint(store, ["x"]) == "" and _joined_columns_hint({}, ["elev"]) == ""


def test_joins_sent_at_once_in_one_session_all_add_their_columns():
    import threading

    app.config["TESTING"] = True
    session = uuid.uuid4().hex
    first = pd.DataFrame({"id": range(200), "x": np.arange(200.0)})
    with app.test_client() as c:
        c.set_cookie("digiterra_session", session)
        _upload(c, first, name="first.csv")
    count = 8
    statuses = [None] * count
    start = threading.Barrier(count)

    def send(n):
        with app.test_client() as c:
            c.set_cookie("digiterra_session", session)
            second = pd.DataFrame({"id": range(200), f"w{n}": np.arange(200.0) + n})
            start.wait()
            r = _post(c, "/join/apply", second, name=f"s{n}.csv", firstColumns=["id"], secondColumns=["id"])
            statuses[n] = r.status_code

    threads = [threading.Thread(target=send, args=(n,)) for n in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert statuses == [200] * count
    store = get_session_storage(session)
    assert sorted(store["data"].columns) == sorted(["id", "x", *(f"w{n}" for n in range(count))])
    assert len(store["data_fingerprint"]["joins"]) == count
    assert store["data_fingerprint"]["columns"] == count + 2
    for n in range(count):
        assert store["data"][f"w{n}"].tolist() == (np.arange(200.0) + n).tolist()


@pytest.mark.parametrize("model, target", [("Linear", [4]), ("Logistic_classifier", [3]), ("kmeans", [])])
def test_every_saved_record_of_a_run_names_the_joined_file(client, model, target):
    rng = np.random.default_rng(3)
    first = pd.DataFrame({"site": np.arange(60), "x": rng.normal(size=60)})
    second = pd.DataFrame({"site": np.arange(60), "w": rng.normal(size=60), "kind": ["a", "b"] * 30})
    second["y"] = first["x"] + rng.normal(size=60) * 0.3
    _upload(client, first, name="first.csv")
    joined = _post(client, "/join/apply", second, firstColumns=["site"], secondColumns=["site"])
    assert joined.get_json()["columns"] == ["site", "x", "w", "kind", "y"]
    r = client.post("/preprocess", json={"indicators": [1, 2], "predictors": target, "stratify": 0})
    assert r.status_code == 200, r.get_json()
    r = client.post("/process", json=_request([1, 2], target, model))
    assert r.status_code in (200, 202), r.get_json()
    result = None
    for _ in range(2400):
        result = get_result(r.get_json()["session_id"])
        if result is not None:
            break
        time.sleep(0.25)
    assert result and "error" not in result, result
    workbook = client.get("/download/model_performance.xlsx").data
    sheet = pd.read_excel(io.BytesIO(workbook), sheet_name="Preprocessing", header=None)
    rows = dict(zip(sheet[0], sheet[1], strict=True))
    assert rows["Joined files"] == result["join_note"] and "sites.csv" in rows["Joined files"]
    history = pd.read_csv(io.BytesIO(client.get("/download/run_history.csv").data))
    assert list(history["Joined files"]) == ["sites.csv"]
    assert "sites.csv" in client.get(result["model_card_url"]).get_data(as_text=True)
    with zipfile.ZipFile(io.BytesIO(client.get("/export-bundle").data)) as z:
        assert "sites.csv" in z.read("manifest.json").decode() and "sites.csv" in z.read("model_card.html").decode()


def test_a_join_that_leaves_out_the_last_text_cell_gives_a_column_of_numbers():
    """The column stayed text, and each number became a category (2026-12-29)."""
    from python_scripts.preprocessing.join_tables import join_tables

    first = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "flow": ["<30", "1.5", None, "2"],
            "code": ["x", "007", "7", "8"],
            "typed": ["1", "2", "3", "4"],
            "rock": ["1", "2", "shale", "4"],
        }
    )
    second = pd.DataFrame({"id": ["b", "c", "d", "e"], "lab": ["1", "2", "3", "ND"], "note": ["1", "2", "x", "y"]})
    joined, _record = join_tables(first, second, ["id"], ["id"], keep="matching")
    assert joined["flow"].dtype == float and joined["flow"].fillna(-1).tolist() == [1.5, -1, 2]
    assert pd.api.types.is_numeric_dtype(joined["lab"])
    assert joined["code"].tolist() == ["007", "7", "8"] and joined["typed"].tolist() == ["2", "3", "4"]
    assert not any(pd.api.types.is_numeric_dtype(joined[name]) for name in ("rock", "note"))
    kept, _record = join_tables(first, second, ["id"], ["id"], keep="all")
    assert kept["flow"].tolist()[0] == "<30" and not pd.api.types.is_numeric_dtype(kept["code"])
