"""Excel and Parquet import, Excel export of predictions.

The bounded reader in core/helpers.py dispatches on extension. These tests upload
each format through the Flask test client, check that a Parquet file over the cell
budget is refused without a full read, and check that the predictions export
route answers with a workbook openpyxl can open.
"""

import io
import warnings

import pandas as pd
import pytest

from python_scripts import config
from tests.traced_memory import traced

warnings.filterwarnings("ignore")

READER = "from core.helpers import read_table_bounded"


@pytest.fixture
def client():
    from app import app

    app.config["TESTING"] = True
    return app.test_client()


def _frame(rows=20, cols=4):
    return pd.DataFrame({f"c{i}": range(rows) for i in range(cols)})


def _xlsx_bytes(rows=20, cols=4):
    buf = io.BytesIO()
    _frame(rows, cols).to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)
    return buf


def _parquet_bytes(rows=20, cols=4):
    buf = io.BytesIO()
    _frame(rows, cols).to_parquet(buf, index=False, engine="pyarrow")
    buf.seek(0)
    return buf


def test_allowed_file_accepts_the_six_formats():
    from core.helpers import allowed_file

    assert all(allowed_file(f"d.{ext}") for ext in ("csv", "tsv", "txt", "xlsx", "xlsm", "parquet", "XLSX", "TSV"))
    assert not allowed_file("d.json") and not allowed_file("d")


def test_upload_xlsx(client):
    r = client.post("/upload", data={"file": (_xlsx_bytes(rows=25, cols=5), "d.xlsx")})
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["numcols"] == 5 and body["rows"] == 25


def test_upload_parquet(client):
    r = client.post("/upload", data={"file": (_parquet_bytes(rows=30, cols=6), "d.parquet")})
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["numcols"] == 6 and body["rows"] == 30


def test_upload_rejects_an_unknown_extension(client):
    r = client.post("/upload", data={"file": (io.BytesIO(b"a,b\n1,2\n"), "d.json")})
    assert r.status_code == 400
    assert ".parquet" in r.get_json()["error"]


def test_read_csv_bounded_alias_still_works(tmp_path):
    from core.helpers import read_csv_bounded, read_table_bounded

    path = tmp_path / "d.csv"
    _frame(5, 3).to_csv(path, index=False)
    assert read_csv_bounded(str(path)).shape == read_table_bounded(str(path)).shape == (5, 3)


def test_bounded_reader_rejects_an_unsupported_extension(tmp_path):
    from core.helpers import read_table_bounded

    path = tmp_path / "d.json"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_table_bounded(str(path))


def test_bounded_parquet_reader_stops_at_the_budget(tmp_path):
    """A Parquet file over the budget is refused from the schema, not after a full read."""
    from core.helpers import read_table_bounded

    # The peak of a refused file does not grow with its rows. A comparison with a full read does not
    # show this in pandas 3, whose full read keeps the cells in memory that tracemalloc does not see.
    path, longer = tmp_path / "wide.parquet", tmp_path / "longer.parquet"
    _frame(60_000, 10).to_parquet(path, index=False, engine="pyarrow", row_group_size=5_000)
    _frame(300_000, 10).to_parquet(longer, index=False, engine="pyarrow", row_group_size=5_000)

    peaks = []
    for name in (path, longer):
        peak, error = traced(READER, "read_table_bounded(path, max_cells=10_000)", name)
        assert error.startswith("FrameTooLarge") and "more than" in error
        peaks.append(peak)

    assert peaks[1] < 1.5 * peaks[0] and peaks[1] < 1_000_000
    assert read_table_bounded(str(path), max_cells=10_000_000).shape == (60_000, 10)


def test_bounded_parquet_reader_rejects_too_many_columns(tmp_path):
    from core.helpers import FrameTooLarge, read_table_bounded

    path = tmp_path / "cols.parquet"
    _frame(2, 12).to_parquet(path, index=False, engine="pyarrow")
    with pytest.raises(FrameTooLarge, match="columns"):
        read_table_bounded(str(path), max_cells=10)


def test_bounded_excel_reader_stops_at_the_budget(tmp_path):
    """pandas passes nrows to openpyxl as file_rows_needed and the row iterator stops there."""
    from core.helpers import read_table_bounded

    path = tmp_path / "wide.xlsx"
    _frame(20_000, 10).to_excel(path, index=False, engine="openpyxl")

    bounded_peak, error = traced(READER, "read_table_bounded(path, max_cells=1_000)", path)
    assert error.startswith("FrameTooLarge") and "more than" in error
    full_peak, error = traced("import pandas as pd", "pd.read_excel(path, engine='openpyxl')", path)
    assert not error

    assert bounded_peak < full_peak / 2
    assert read_table_bounded(str(path), max_cells=10_000_000).shape == (20_000, 10)


def test_bounded_excel_reader_reads_the_first_sheet_at_the_limit(tmp_path):
    from core.helpers import read_table_bounded

    path = tmp_path / "two.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        _frame(10, 3).to_excel(writer, sheet_name="first", index=False)
        _frame(50, 8).to_excel(writer, sheet_name="second", index=False)
    assert read_table_bounded(str(path), max_cells=30).shape == (10, 3)


def test_predictions_xlsx_export(client):
    import uuid

    import openpyxl

    sid = uuid.uuid4().hex
    client.set_cookie("digiterra_session", sid)
    r = client.get("/download/predictions.xlsx")
    assert r.status_code == 404

    token = config.set_session_scope(sid)
    try:
        vis_dir = config.VIS_DIR.current()
        _frame(4, 2).assign(prediction=[0.5, 1.5, 2.5, 3.5]).to_csv(vis_dir / "predictions.csv", index=False)
    finally:
        config.reset_session_scope(token)

    r = client.get("/download/predictions.xlsx")
    assert r.status_code == 200, r.get_json()
    assert r.headers["Content-Disposition"].endswith("filename=predictions.xlsx")
    book = openpyxl.load_workbook(io.BytesIO(r.data), read_only=True)
    sheet = book["Predictions"]
    rows = list(sheet.iter_rows(values_only=True))
    book.close()
    assert rows[0] == ("c0", "c1", "prediction")
    assert len(rows) == 5


def _zip_bomb_xlsx(tmp_path, inflated_mb: int):
    """A real workbook whose sheet XML is padded with a highly compressible run."""
    import zipfile

    src = tmp_path / "small.xlsx"
    _frame(5, 3).to_excel(src, index=False, engine="openpyxl")
    out = tmp_path / "bomb.xlsx"
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            payload = zin.read(info.filename)
            if info.filename.startswith("xl/worksheets/sheet"):
                payload = payload.replace(b"</worksheet>", b"<!--" + b"A" * (inflated_mb << 20) + b"--></worksheet>")
            zout.writestr(info.filename, payload)
    return out


def test_workbook_that_inflates_past_the_budget_is_refused_before_opening(tmp_path):

    path = _zip_bomb_xlsx(tmp_path, inflated_mb=40)
    assert path.stat().st_size < 1 << 20  # under a megabyte on disk
    peak, error = traced(READER, "read_table_bounded(path, max_cells=1_000_000, max_frame_mb=1)", path)
    assert error.startswith("ZipTooLarge") and "inflate" in error
    # The 40 MB comment was never inflated.
    assert peak < 8 << 20, f"peak {peak / 2**20:.1f} MB"


def test_parquet_over_the_decoded_budget_is_refused_from_the_footer(tmp_path):
    import numpy as np

    from core.helpers import estimate_decoded_bytes, read_table_bounded

    rows = 600_000
    df = pd.DataFrame({"a": np.arange(rows, dtype="int64"), "b": np.arange(rows, dtype="float64")})
    path = tmp_path / "wide.parquet"
    df.to_parquet(path, index=False, engine="pyarrow")
    assert estimate_decoded_bytes(path) > 9 << 20
    # 1 MB frame budget times the factor of 8 is below the 9.6 MB the file decodes to.
    peak, error = traced(READER, "read_table_bounded(path, max_cells=0, max_frame_mb=1)", path)
    assert error.startswith("FrameTooLarge") and "decodes to" in error
    assert peak < 2 << 20, f"peak {peak / 2**20:.1f} MB"
    # Within budget the same file reads in batches.
    assert len(read_table_bounded(path, max_cells=0, max_frame_mb=64)) == rows


def test_estimate_decoded_bytes_by_format(tmp_path):
    from core.helpers import estimate_decoded_bytes

    csv = tmp_path / "x.csv"
    _frame(100, 3).to_csv(csv, index=False)
    assert estimate_decoded_bytes(csv) == csv.stat().st_size
    xlsx = tmp_path / "x.xlsx"
    _frame(100, 3).to_excel(xlsx, index=False, engine="openpyxl")
    assert estimate_decoded_bytes(xlsx) > xlsx.stat().st_size


@pytest.mark.parametrize(
    ("name", "text", "columns"),
    [
        ("d.tsv", "site\tFe, total\tpH\nA\t1.5\t7\nB\t2.5\t6\n", ["site", "Fe, total", "pH"]),
        ("d.txt", "site\tFe\tpH\nA\t1.5\t7\nB\t2.5\t6\n", ["site", "Fe", "pH"]),
        ("d.txt", "site,Fe,pH\nA,1.5,7\nB,2.5,6\n", ["site", "Fe", "pH"]),
        ("d.txt", "site|Fe|pH\nA|1.5|7\nB|2.5|6\n", ["site", "Fe", "pH"]),
        ("d.txt", "site;Fe;pH\nA;1,5;7\nB;2,5;6\n", ["site", "Fe", "pH"]),
    ],
)
def test_delimited_text_files_are_read(tmp_path, name, text, columns):
    """A .tsv file is read with tabs. The separator of a .txt file is detected."""
    from core.helpers import read_table_bounded

    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    data = read_table_bounded(path, max_cells=1000)
    assert list(data.columns) == columns
    assert data.iloc[:, 1].tolist() == [1.5, 2.5]
    assert data["pH"].tolist() == [7, 6]


def test_upload_tsv_and_txt(client):
    text = _frame(25, 5).to_csv(index=False, sep="\t").encode()
    for name in ("d.tsv", "d.txt"):
        r = client.post("/upload", data={"file": (io.BytesIO(text), name)})
        assert r.status_code == 200, r.get_json()
        body = r.get_json()
        assert body["numcols"] == 5 and body["rows"] == 25


def test_binary_file_named_txt_is_refused(client):
    r = client.post("/upload", data={"file": (io.BytesIO(b"\x00\x01\x02PK\x00\x00"), "d.txt")})
    assert r.status_code == 400


def test_the_workbook_of_one_response_keeps_its_rows_after_a_later_prediction(client):
    """The workbook read predictions.csv, which the newest prediction of the session replaces."""
    import uuid

    sid = uuid.uuid4().hex
    client.set_cookie("digiterra_session", sid)
    token = config.set_session_scope(sid)
    try:
        vis_dir = config.VIS_DIR.current()
        first = "predictions_" + "a" * 16 + ".csv"
        pd.DataFrame({"row": [1, 2], "prediction": [10.0, 20.0]}).to_csv(vis_dir / first, index=False)
        pd.DataFrame({"row": [7, 8, 9], "prediction": [70.0, 80.0, 90.0]}).to_csv(
            vis_dir / "predictions.csv", index=False
        )
    finally:
        config.reset_session_scope(token)

    of_first = pd.read_excel(
        io.BytesIO(client.get("/download/predictions.xlsx?file=" + first).data), sheet_name="Predictions"
    )
    assert of_first["prediction"].tolist() == [10.0, 20.0]
    newest = pd.read_excel(io.BytesIO(client.get("/download/predictions.xlsx").data), sheet_name="Predictions")
    assert newest["prediction"].tolist() == [70.0, 80.0, 90.0]
    assert not (vis_dir / "predictions.xlsx").exists()
    for name in ("manifest.json", "../predictions.csv", "predictions_" + "b" * 16 + ".csv"):
        assert client.get("/download/predictions.xlsx?file=" + name).status_code == 404
