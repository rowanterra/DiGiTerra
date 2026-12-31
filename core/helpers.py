"""Shared helpers for DiGiTerra routes (paths, URLs, validation)."""

from pathlib import Path

from python_scripts import config


def ensure_user_vis_dir() -> Path:
    """Return this session's output directory, creating it if needed."""
    return config.VIS_DIR.current()


class FrameTooLarge(ValueError):
    """The file is larger than the reader is allowed to parse or keep."""


class TableRefused(FrameTooLarge):
    """The file is not a table DiGiTerra reads, and the message says why.

    A subclass of FrameTooLarge so that the upload and prediction routes show the
    message as written, as for a file over the size limits.
    """


# A column name longer than this is not a name. The limit also bounds the labels of
# every figure and table that prints the name.
MAX_COLUMN_NAME_CHARS = 500


def _check_column_names(columns) -> None:
    for position, name in enumerate(columns, start=1):
        length = len(str(name))
        if length > MAX_COLUMN_NAME_CHARS:
            raise TableRefused(
                f"Column {position} has a name of {length:,} characters. The limit is {MAX_COLUMN_NAME_CHARS}. "
                "Shorten the name in the file, then upload the file again."
            )


def parser_error_sentence(error) -> str:
    """A pandas parser error as a sentence about the file, without the library's wording."""
    import re

    text = str(error)
    fields = re.search(r"Expected (\d+) fields in line (\d+), saw (\d+)", text)
    if fields:
        expected, line, saw = fields.groups()
        return (
            f"DiGiTerra cannot parse the file. Line {line} has {saw} values and the header has {expected} columns. "
            "Correct the line, then upload the file again."
        )
    quote = re.search(r"EOF inside string starting at row (\d+)", text)
    if quote:
        return (
            f"DiGiTerra cannot parse the file. A quotation mark opens near row {int(quote.group(1)) + 1} "
            "and has no closing mark. Correct the row, then upload the file again."
        )
    return "DiGiTerra cannot parse the file. Save the file again as CSV from a spreadsheet program."


def text_encoding_note(filepath) -> str | None:
    """A note for a text file that is not UTF-8, which is read as Windows-1252.

    Windows-1252 gives a character to almost every byte, so a file in another encoding,
    such as Shift-JIS, is read without an error and its non-Latin text comes out wrong.
    The note states the assumption so the reader can see the cause.
    """
    import codecs

    if str(filepath).rsplit(".", 1)[-1].lower() not in TEXT_EXTENSIONS:
        return None
    with open(filepath, "rb") as fh:
        if fh.read(2) in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
            return None
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        with open(filepath, "rb") as fh:
            while block := fh.read(1024 * 1024):
                decoder.decode(block)
            decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return (
            "The file is not UTF-8 text. DiGiTerra read it as Windows-1252, the Western European encoding of Excel. "
            "If names or text look wrong, save the file as CSV UTF-8 and upload it again."
        )
    except OSError:
        return None
    return None


TABLE_EXTENSIONS = {"csv", "tsv", "txt", "xlsx", "xlsm", "parquet"}
# Delimited text. A .tsv file is read with tabs. The separator of a .csv or .txt file
# is detected from the first lines (comma, semicolon, tab, or vertical bar).
TEXT_EXTENSIONS = {"csv", "tsv", "txt"}

# A compressed container is measured before it is opened. Its decoded size may be
# this many times the frame limit: sheet XML and Arrow buffers are larger than the
# pandas frame they become, so a tighter factor would refuse legitimate files.
DECODED_BUDGET_FACTOR = 8
# A zip member that inflates past this ratio is refused outright; ordinary
# spreadsheets compress 5 to 30 times, a crafted one thousands of times.
MAX_ZIP_RATIO = 200
MAX_ZIP_MEMBERS = 10_000


class _BinaryContent(Exception):
    """A NUL byte in a file that was uploaded as text."""


def _table_extension(filepath) -> str:
    ext = Path(str(filepath)).suffix.lower().lstrip(".")
    if ext not in TABLE_EXTENSIONS:
        raise ValueError(f"Unsupported file type '.{ext}'. Accepted types: .csv, .tsv, .txt, .xlsx, .xlsm, .parquet.")
    return ext


def _check_width(n_cols: int, max_cells: int):
    if n_cols == 0:
        import pandas as pd

        raise pd.errors.EmptyDataError("No columns to parse from file")
    if max_cells and n_cols > max_cells:
        raise FrameTooLarge(
            f"The file has {n_cols:,} columns. The limit is {max_cells:,} cells. Remove columns from the file."
        )


def _too_many_rows(max_rows: int, n_cols: int, max_cells: int) -> FrameTooLarge:
    return FrameTooLarge(
        f"The file has more than {max_rows:,} rows across {n_cols} columns. The limit is {max_cells:,} cells."
    )


def estimate_decoded_bytes(filepath) -> int:
    """Bytes the file is expected to occupy once decoded, from metadata only.

    CSV: the file size, since a parsed frame is about the size of the text.
    Excel: the sum of the zip members' uncompressed sizes. Parquet: the sum of the
    row groups' uncompressed byte sizes from the footer. Nothing is decompressed.
    """
    ext = _table_extension(filepath)
    if ext in TEXT_EXTENSIONS:
        return int(Path(filepath).stat().st_size)
    if ext in ("xlsx", "xlsm"):
        import zipfile

        with zipfile.ZipFile(filepath) as z:
            return int(sum(info.file_size for info in z.infolist()))
    import pyarrow.parquet as pq

    md = pq.ParquetFile(filepath).metadata
    return int(sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups)))


class ZipTooLarge(FrameTooLarge):
    """A zip's directory describes more data than the caller is allowed to inflate."""


def preflight_zip(
    source,
    *,
    max_total_bytes: int = 0,
    max_member_bytes: int = 0,
    max_members: int = MAX_ZIP_MEMBERS,
    max_ratio: int = MAX_ZIP_RATIO,
    allowed_names: set[str] | None = None,
    label: str = "file",
) -> list:
    """Check a zip's central directory before any member is inflated.

    Every consumer of a zip in this application goes through here: a workbook on
    its way to openpyxl and a model bundle on its way to the signature check. The
    directory gives member count, declared uncompressed size, and compressed size,
    so a container that would inflate past the caller's budget is refused while it
    is still a few kilobytes of directory. The declared sizes come from the file
    itself and can lie, which is why ``read_zip_member_bounded`` enforces the same
    cap again while streaming. Returns the member list.
    """
    import zipfile

    with zipfile.ZipFile(source) as z:
        infos = z.infolist()
        if len(infos) > max_members:
            raise ZipTooLarge(f"The {label} has {len(infos):,} parts. The limit is {max_members:,} parts.")
        if allowed_names is not None:
            unexpected = sorted({i.filename for i in infos} - allowed_names)
            if unexpected:
                raise ZipTooLarge(f"The {label} holds unexpected parts: {', '.join(unexpected[:5])}.")
        total = 0
        for info in infos:
            total += info.file_size
            if max_member_bytes and info.file_size > max_member_bytes:
                mb, limit_mb = info.file_size / (1024 * 1024), max_member_bytes / (1024 * 1024)
                raise ZipTooLarge(
                    f"Part {info.filename!r} of the {label} is {mb:.0f} MB. The limit is {limit_mb:.0f} MB."
                )
            if info.compress_size and info.file_size / info.compress_size > max_ratio and info.file_size > 1 << 20:
                ratio = info.file_size / info.compress_size
                raise ZipTooLarge(
                    f"Part {info.filename!r} of the {label} inflates {ratio:.0f} times. The limit is {max_ratio} times."
                )
        if max_total_bytes and total > max_total_bytes:
            mb, limit_mb = total / (1024 * 1024), max_total_bytes / (1024 * 1024)
            raise ZipTooLarge(f"The {label} inflates to {mb:.0f} MB. The limit is {limit_mb:.0f} MB.")
        return infos


def read_zip_member_bounded(z, name: str, max_bytes: int, label: str = "file") -> bytes:
    """Read one member, stopping at max_bytes.

    ``ZipFile.read`` inflates the whole member whatever the directory claimed, so
    a member whose declared size passed the preflight can still expand without
    bound. This streams and gives up as soon as the cap is passed.
    """
    chunk_size = 1 << 20
    out = bytearray()
    with z.open(name) as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            out.extend(chunk)
            if max_bytes and len(out) > max_bytes:
                del out
                mb = max_bytes / (1024 * 1024)
                raise ZipTooLarge(f"Part {name!r} of the {label} is larger than the {mb:.0f} MB limit.")
    return bytes(out)


def _preflight_zip(filepath, max_decoded_bytes: int):
    """Refuse a workbook whose members would inflate past the budget, before opening it."""
    preflight_zip(filepath, max_total_bytes=max_decoded_bytes, label="workbook")


def _preflight_parquet(pf, max_decoded_bytes: int):
    """Refuse a Parquet file whose row groups decode past the budget, from the footer alone."""
    if not max_decoded_bytes:
        return
    md = pf.metadata
    total = sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
    if total > max_decoded_bytes:
        mb, limit_mb = total / (1024 * 1024), max_decoded_bytes / (1024 * 1024)
        raise FrameTooLarge(f"The file decodes to {mb:.0f} MB. The limit is {limit_mb:.0f} MB.")


CSV_SAMPLE_BYTES = 64 * 1024


def _csv_options(filepath) -> dict:
    """Pick the encoding, separator and decimal mark a CSV was written with.

    Excel on Windows saves "CSV" in Windows-1252, and in many European locales it
    separates fields with semicolons and writes a decimal comma. UTF-8 (with or
    without a byte-order mark) is tried first; Windows-1252 is the fallback. The
    "Unicode Text" of Excel is UTF-16, which its byte-order mark names. Bytes
    that none decodes, or a NUL character, still raise, so a binary file is refused.
    """
    import codecs
    import csv
    import re

    def _decodes(name: str) -> bool:
        # Read in blocks so that the check holds one block in memory, not the file.
        decoder = codecs.getincrementaldecoder(name)()
        with open(filepath, "rb") as fh:
            try:
                while block := fh.read(1024 * 1024):
                    if name != "utf-16" and b"\x00" in block:
                        raise _BinaryContent
                    if "\x00" in decoder.decode(block):
                        raise _BinaryContent
                decoder.decode(b"", final=True)
            except UnicodeDecodeError:
                return False
        return True

    binary_message = "The file contains binary data, not text. Save it as CSV (comma delimited) and upload it again."
    with open(filepath, "rb") as fh:
        head = fh.read(CSV_SAMPLE_BYTES)
    unicode_text = head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    if not unicode_text and b"\x00" in head:
        raise TableRefused(binary_message)
    # The scan for the encoding reads the whole file, so a NUL byte after the
    # first sample is found there. The parser would cut the cell at that byte.
    try:
        if unicode_text:
            if not _decodes("utf-16"):
                raise _BinaryContent
            encoding = "utf-16"
        elif _decodes("utf-8"):
            encoding = "utf-8-sig"
        elif _decodes("cp1252"):
            encoding = "cp1252"
        else:
            raise TableRefused(
                "DiGiTerra cannot tell how the file's text is encoded. Save it as CSV UTF-8 and upload it again."
            )
    except _BinaryContent:
        raise TableRefused(binary_message) from None
    sample = head.decode(encoding, errors="replace")
    first_line = sample.lstrip("\ufeff").splitlines()[0] if sample.strip() else ""
    options = {"encoding": encoding}
    if "," not in first_line and any(d in first_line for d in ";\t|"):
        try:
            sep = csv.Sniffer().sniff(sample[: 16 * 1024], delimiters=";\t|").delimiter
        except csv.Error:
            sep = next(d for d in ";\t|" if d in first_line)
        options["sep"] = sep
        if sep == ";" and re.search(r"(^|;)\s*-?\d+,\d+\s*(;|$)", sample, flags=re.MULTILINE):
            options["decimal"] = ","
    # A .tsv file is read with tabs, and its column names can contain a comma.
    _refuse_two_separators(sample, "\t" if _table_extension(filepath) == "tsv" else options.get("sep", ","))
    return options


_SEPARATOR_NAMES = {",": "commas", ";": "semicolons", "\t": "tabs", "|": "vertical bars"}


def _refuse_two_separators(sample: str, sep: str) -> None:
    """Refuse a file whose header row has one separator and whose data rows have another.

    Such a file was read as one column of text and empty columns, with no message.
    """
    lines = [line for line in sample.lstrip("\ufeff").splitlines()[:50] if line.strip()]
    if len(lines) < 2 or sep not in lines[0] or '"' in "".join(lines):
        return
    # The sample can end inside a line, so the last of several lines is not read.
    rows = lines[1:-1] or lines[1:]
    if any(sep in row for row in rows):
        return
    separators = lines[0].count(sep)
    for other in _SEPARATOR_NAMES:
        if other != sep and all(row.count(other) == separators for row in rows):
            raise TableRefused(
                f"The header row separates the columns with {_SEPARATOR_NAMES[sep]}, and the data rows use "
                f"{_SEPARATOR_NAMES[other]}. Use one separator in the whole file, then upload the file again."
            )


def _read_csv(filepath, max_cells: int, tab_separated: bool = False):
    import pandas as pd

    opts = _csv_options(filepath)
    if tab_separated:
        # The extension states the separator, so a comma in a column name is kept.
        opts["sep"] = "\t"
        opts.pop("decimal", None)
    header = pd.read_csv(filepath, nrows=0, **opts)
    n_cols = len(header.columns)
    _check_width(n_cols, max_cells)
    if not max_cells:
        return _keep_zeros_in_front(pd.read_csv(filepath, **opts), filepath, opts)
    max_rows = max(1, max_cells // n_cols)
    data = pd.read_csv(filepath, nrows=max_rows + 1, **opts)
    if len(data) > max_rows:
        del data
        raise _too_many_rows(max_rows, n_cols, max_cells)
    return _keep_zeros_in_front(data, filepath, opts)


# A whole number with a zero in front, such as 007 or 00. 0, 0.5 and 0.05 are not such a value.
ZEROS_IN_FRONT = r"^0[0-9]+$"


def zeros_in_front_columns(data) -> list[str]:
    """The text columns of whole numbers in which a cell has a zero in front, such as 007."""
    import pandas as pd

    from python_scripts.preprocessing.utilities import is_text_column

    names = []
    for name in data.columns:
        column = data[name]
        if isinstance(column, pd.DataFrame) or not is_text_column(column):
            continue
        cells = column.dropna()
        if not len(cells) or not all(isinstance(c, str) for c in cells.iloc[:50]):
            continue
        cells = cells.astype(str)
        if cells.str.match(r"^[+-]?[0-9]+(\.[0-9]+)?$").all() and cells.str.match(ZEROS_IN_FRONT).any():
            names.append(str(name))
    return names


def zeros_in_front_note(names) -> str | None:
    if not names:
        return None
    shown = ", ".join(f"'{n[:60]}'" for n in names[:5]) + (", and more" if len(names) > 5 else "")
    one = len(names) == 1
    return (
        f"{'The column' if one else 'The columns'} {shown} {'is' if one else 'are'} in text format, "
        f"because cells such as 007 have a zero in front. 007 and 7 are two values, and a model reads "
        f"{'the column' if one else 'the columns'} as categories."
    )


def _has_zeros_in_front(filepath, encoding: str) -> bool:
    """True when a line of the file can have a cell such as 007. A fast scan that can say True too often."""
    import re

    candidate = re.compile(r"(?:^|[,;\t|\"'])[ ]*0[0-9]", flags=re.MULTILINE)
    with open(filepath, encoding=encoding, errors="replace", newline="") as fh:
        tail = ""
        while block := fh.read(1024 * 1024):
            if candidate.search(tail + block):
                return True
            tail = block[-8:]
    return False


def _keep_zeros_in_front(data, filepath, opts: dict):
    """Keep a column as text when a cell is a whole number with a zero in front, such as 007.

    The reader makes a number of each cell of a number column, so the site ID 007
    became 7, and 007 and 7 were one ID. Such a column is an ID or a code, and the
    text of each cell is kept. A column of numbers such as 0, 0.5 and 12 stays numbers.
    The column is read a second time as text, and only for a file with such a cell.
    """
    import pandas as pd

    positions = _number_positions(data)
    if not positions or not len(data) or not _has_zeros_in_front(filepath, opts["encoding"]):
        return data
    as_text_options = {k: v for k, v in opts.items() if k != "decimal"}
    text = pd.read_csv(filepath, usecols=positions, dtype=str, nrows=len(data), **as_text_options)
    if len(text) != len(data) or text.shape[1] != len(positions):
        return data
    return _with_ids_as_text(data, positions, text)


def _number_positions(data) -> list[int]:
    """The positions of the columns that the reader made numbers."""
    import pandas as pd

    return [
        i
        for i, kind in enumerate(data.dtypes)
        if pd.api.types.is_numeric_dtype(kind) and not pd.api.types.is_bool_dtype(kind)
    ]


def _with_ids_as_text(data, positions: list[int], text):
    """data with the columns of `text` that have a cell such as 007. `text` has the columns at `positions`."""
    for place, position in enumerate(positions):
        cells = text.iloc[:, place]
        stripped = cells.str.strip()
        if stripped.str.match(ZEROS_IN_FRONT, na=False).any():
            data.isetitem(position, stripped.where(cells.notna(), float("nan")).astype(object).to_numpy())
    return data


def _workbook_has_zeros_in_front(filepath) -> bool:
    """True when the workbook can have a text cell such as 007. A fast scan that can say True too often.

    A number cell with the number format 000 shows 007 and has the value 7 in the file,
    so it is the number 7 and the scan does not find it.
    """
    import re
    import zipfile

    candidate = re.compile(rb"<(?:\w+:)?[tv](?:\s[^>]*)?>\s*0[0-9]")
    with zipfile.ZipFile(filepath) as archive:
        for name in archive.namelist():
            if not re.search(r"(?:sharedStrings|worksheets/[^/]*)\.xml$", name, flags=re.IGNORECASE):
                continue
            with archive.open(name) as part:
                tail = b""
                while block := part.read(1024 * 1024):
                    if candidate.search(tail + block):
                        return True
                    tail = block[-64:]
    return False


def _keep_zeros_in_front_excel(data, filepath, sheet: int):
    """The rule of _keep_zeros_in_front for a workbook, which is read a second time as text."""
    import pandas as pd

    positions = _number_positions(data)
    if not positions or not len(data) or not _workbook_has_zeros_in_front(filepath):
        return data
    text = pd.read_excel(filepath, sheet_name=sheet, engine="openpyxl", dtype=str, nrows=len(data))
    if text.shape != data.shape:
        return data
    return _with_ids_as_text(data, positions, text.iloc[:, positions])


def _as_the_cells_are(data, filepath, sheet: int):
    """The table of a workbook with the IDs and the True and False cells as the file has them."""
    return _keep_zeros_in_front_excel(_keep_true_and_false_excel(data, filepath, sheet), filepath, sheet)


def _keep_true_and_false_excel(data, filepath, sheet: int):
    """Keep True and False in a column that also has a blank cell.

    The reader makes 1.0 and 0.0 of such a column. The same table as a CSV file has True and
    False. The workbook is read a second time, and only for a column of 0, 1 and blanks.
    """
    import pandas as pd

    places = [
        i
        for i, kind in enumerate(data.dtypes)
        if pd.api.types.is_float_dtype(kind)
        and data.iloc[:, i].isna().any()
        and data.iloc[:, i].notna().any()
        and data.iloc[:, i].dropna().isin([0.0, 1.0]).all()
    ]
    if not places:
        return data
    cells = pd.read_excel(filepath, sheet_name=sheet, engine="openpyxl", dtype=object, nrows=len(data))
    if cells.shape != data.shape:
        return data
    for i in places:
        column = cells.iloc[:, i]
        if all(isinstance(v, bool) for v in column.dropna()):
            data.isetitem(i, column.where(column.notna(), float("nan")).astype(object).to_numpy())
    return data


# The attribute of a table read from a workbook that holds the name of its sheet.
SHEET_KEY = "digiterra_sheet"


def take_sheet(data):
    """Remove the sheet facts from a table and return (sheet name, names of the sheets not read)."""
    facts = data.attrs.pop(SHEET_KEY, None) or {}
    return facts.get("name"), list(facts.get("others") or [])


def describe_sheet(name, others, limit: int = 3) -> str | None:
    """One sentence on the sheet that was read, or None when the workbook has no other sheet."""
    if not name or not others:
        return None
    shown = ", ".join(f"'{other}'" for other in others[:limit])
    if len(others) > limit:
        shown += f" and {len(others) - limit} more"
    noun = "sheet" if len(others) == 1 else "sheets"
    return (
        f"DiGiTerra read the sheet '{name}' of the workbook and not the {noun} {shown}. "
        "If the data are in another sheet, move that sheet to the first place, then upload the file again."
    )


def _read_excel(filepath, max_cells: int, max_decoded_bytes: int = 0):
    """Read the first sheet of a workbook, after the sheet About This File of a DiGiTerra workbook.

    The zip directory is checked first: member count, inflation ratio, and total
    inflated size against the decoded budget, so a workbook that would expand past
    the budget is refused without any part being inflated. openpyxl in read-only
    mode then streams the sheet XML; the header row is taken from the first row of
    ``iter_rows`` and pandas is asked for at most ``max_rows + 1`` rows, which it
    passes to openpyxl as ``file_rows_needed``. openpyxl still loads the shared
    string table in full, which is why the size check comes before the open.
    """
    import openpyxl
    import pandas as pd

    from python_scripts.reporting.workbook_style import data_sheet_index

    _preflight_zip(filepath, max_decoded_bytes)
    book = openpyxl.load_workbook(filepath, read_only=True, data_only=True, keep_links=False)
    try:
        place = data_sheet_index(book)
        sheet = book.worksheets[place]
        first = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True), ())
        # Every column of the sheet counts, also one with an empty header cell.
        # pandas reads such a column and names it "Unnamed".
        filled = [i for i, v in enumerate(first or ()) if v is not None]
        n_cols = filled[-1] + 1 if filled else 0
        n_sheets = len(book.worksheets)
        sheet_name = sheet.title
        # Sheets that a person may have meant. The sheet About This File is not one of them.
        other_sheets = [s.title for i, s in enumerate(book.worksheets) if i > place]
    finally:
        book.close()
    if n_cols == 0 and n_sheets > 1:
        raise TableRefused(
            f"The first sheet of the workbook has no header row. DiGiTerra reads the first sheet only, "
            f"and the workbook has {n_sheets} sheets. Move the data to the first sheet, then upload the file again."
        )
    _check_width(n_cols, max_cells)
    if not max_cells:
        data = _as_the_cells_are(pd.read_excel(filepath, sheet_name=place, engine="openpyxl"), filepath, place)
        data.attrs[SHEET_KEY] = {"name": sheet_name, "others": other_sheets}
        return data
    max_rows = max(1, max_cells // n_cols)
    data = pd.read_excel(filepath, sheet_name=place, engine="openpyxl", nrows=max_rows + 1)
    if len(data) > max_rows:
        del data
        raise _too_many_rows(max_rows, n_cols, max_cells)
    data = _as_the_cells_are(data, filepath, place)
    data.attrs[SHEET_KEY] = {"name": sheet_name, "others": other_sheets}
    return data


def _read_parquet(filepath, max_cells: int, max_decoded_bytes: int = 0):
    """Read a Parquet file, stopping at the cell budget.

    The column count, row count, and uncompressed row-group sizes come from the
    footer, so a file over the cell budget or the decoded budget is refused with
    nothing decoded. Within budget, rows are read in batches of at most 65,536 and
    reading stops past the row cap, so one oversized row group cannot be
    materialized whole.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(filepath)
    # A list, struct or map column has several values in one cell. The app reads one value per cell.
    nested = [field.name for field in pf.schema_arrow if pa.types.is_nested(field.type)]
    if nested:
        names = ", ".join(f"'{str(n)[:60]}'" for n in nested[:5])
        raise TableRefused(
            f"These columns of the Parquet file have a list or a record in each cell. {names}. "
            "DiGiTerra reads one value per cell. Remove the columns or write one column per value, "
            "then upload the file again."
        )
    n_cols = pf.metadata.num_columns
    _check_width(n_cols, max_cells)
    _preflight_parquet(pf, max_decoded_bytes)
    if not max_cells:
        return pf.read().to_pandas()
    max_rows = max(1, max_cells // n_cols)
    if pf.metadata.num_rows > max_rows:
        raise _too_many_rows(max_rows, n_cols, max_cells)
    batches = []
    rows_read = 0
    for batch in pf.iter_batches(batch_size=min(65_536, max_rows + 1)):
        rows_read += batch.num_rows
        batches.append(batch)
        if rows_read > max_rows:
            del batches
            raise _too_many_rows(max_rows, n_cols, max_cells)
    if not batches:
        return pf.schema_arrow.empty_table().to_pandas()
    return pa.Table.from_batches(batches).to_pandas()


def text_file_rows(filepath, rows: int) -> list[int] | None:
    """The row in a spreadsheet program of each data row of a delimited text file.

    The reader leaves out blank lines, and a spreadsheet program shows a blank line as an
    empty row. Each data row after a blank line then has a higher row number than its
    position in the table. Returns None when data row n is row n + 2, which is the case
    for a file with no blank line before its last data row, and when the count of the
    rows differs from ``rows``. The header is row 1 of a file with no blank line.
    """
    import csv

    if _table_extension(filepath) not in TEXT_EXTENSIONS:
        return None
    try:
        opts = _csv_options(filepath)
        sep = "\t" if _table_extension(filepath) == "tsv" else opts.get("sep", ",")
        # A first pass over the lines is fast. The second pass runs for a file with a blank line.
        with open(filepath, encoding=opts["encoding"], newline="") as fh:
            blank_seen = found = False
            for line in fh:
                if not line.strip():
                    blank_seen = True
                elif blank_seen:
                    found = True
                    break
        if not found:
            return None
        numbers = []
        header_seen = False
        with open(filepath, encoding=opts["encoding"], newline="") as fh:
            for number, record in enumerate(csv.reader(fh, delimiter=sep), start=1):
                if not record or (len(record) == 1 and not record[0].strip()):
                    continue
                if header_seen:
                    numbers.append(number)
                header_seen = True
    except (OSError, ValueError, csv.Error, UnicodeError):
        return None
    if len(numbers) != rows or numbers == list(range(2, rows + 2)):
        return None
    return numbers


def read_table_bounded(filepath, max_cells: int = 0, max_frame_mb: float = 0):
    """Read a delimited text, Excel, or Parquet file without letting the parse exceed the cell budget.

    A full read allocates before any size check can run, so the column count is
    taken from the header (CSV, Excel) or the schema (Parquet) first and the row
    count is capped at the budget divided by that width. One extra row is read
    to tell a file at the limit from a file over the limit. The parsed frame is then
    measured, since object columns take far more bytes per cell than numeric ones.
    """
    ext = _table_extension(filepath)
    max_decoded = int(max_frame_mb * DECODED_BUDGET_FACTOR * 1024 * 1024) if max_frame_mb else 0
    if ext in TEXT_EXTENSIONS:
        data = _read_csv(filepath, max_cells, tab_separated=ext == "tsv")
    elif ext in ("xlsx", "xlsm"):
        data = _read_excel(filepath, max_cells, max_decoded)
    else:
        data = _read_parquet(filepath, max_cells, max_decoded)

    # The readers cap the rows from the width of the header. The parsed frame is
    # counted again, so a width that the header did not show cannot pass the budget.
    _check_column_names(data.columns)
    if max_cells and int(data.shape[0]) * int(data.shape[1]) > max_cells:
        cols = int(data.shape[1])
        del data
        raise _too_many_rows(max(1, max_cells // max(cols, 1)), cols, max_cells)

    # An Excel or Parquet header can be a number, such as a year. Every later step
    # addresses a column by its name as text, and the session record stores names as text.
    if any(not isinstance(name, str) for name in data.columns):
        data.columns = [str(name) for name in data.columns]

    # A Parquet file can store row labels, and the labels can repeat, for example after
    # two tables were joined end to end. The split selects rows by label, so a repeated
    # label put copies of a row in the training rows and in the test rows. Each table
    # leaves this function with the labels 0, 1, 2 and so on.
    if (
        list(data.index[:1]) != [0]
        or not data.index.is_monotonic_increasing
        or not data.index.is_unique
        or data.index[-1] != len(data) - 1
    ):
        data = data.reset_index(drop=True)

    if max_frame_mb:
        frame_mb = float(data.memory_usage(index=True, deep=True).sum()) / (1024 * 1024)
        if frame_mb > max_frame_mb:
            del data
            raise FrameTooLarge(f"The file uses {frame_mb:.0f} MB once parsed. The limit is {max_frame_mb:.0f} MB.")
    return data


def read_csv_bounded(filepath, max_cells: int = 0, max_frame_mb: float = 0):
    """Alias of ``read_table_bounded`` kept for existing imports."""
    return read_table_bounded(filepath, max_cells=max_cells, max_frame_mb=max_frame_mb)


def with_prefix(path: str) -> str:
    """Return path with URL_PREFIX applied."""
    normalized = path if path.startswith("/") else f"/{path}"
    if not config.URL_PREFIX:
        return normalized
    return f"{config.URL_PREFIX}{normalized}"


UPLOAD_NAME_STEM_LENGTH = 100


def clean_upload_name(filename: str) -> str:
    """The name of an uploaded file as the app shows and records it.

    Letters and digits of every script are kept, with ".", "_" and "-". A space becomes
    "_". Markup, quotes, path parts and a leading "=" are removed. The part before
    the extension is cut to UPLOAD_NAME_STEM_LENGTH characters. The name is for display
    and for the run record. The copy on disk has a generated name (see upload_disk_name).
    """
    import re
    import unicodedata

    name = unicodedata.normalize("NFC", str(filename or ""))
    name = re.split(r"[\\/]", name)[-1]
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""

    def keep(text: str) -> str:
        out = []
        for ch in text:
            if unicodedata.category(ch)[0] in "LNM" or ch in "._-":
                out.append(ch)
            elif ch.isspace():
                out.append("_")
        return "".join(out)

    stem = re.sub(r"_+", "_", keep(stem)).strip("._-")[:UPLOAD_NAME_STEM_LENGTH] or "file"
    ext = keep(ext).strip("._-").lower()
    return f"{stem}.{ext}" if ext else stem


def original_upload_name(filename: str) -> str:
    """The name of an uploaded file on the computer that it came from, without a folder.

    The code of a run reads the file by this name. clean_upload_name gives the name that
    the page and the records show, which can differ, as my_data.csv for "my data.csv".
    """
    import re
    import unicodedata

    name = re.split(r"[\\/]", str(filename or ""))[-1]
    return "".join(ch for ch in name if unicodedata.category(ch)[0] != "C").strip()


def upload_disk_name(filename: str) -> str:
    """A generated name for the copy on disk, with the extension of the uploaded file.

    The uploaded name is not part of the path, so a name in any script and a name of
    any length are stored the same way.
    """
    import uuid

    ext = filename.rsplit(".", 1)[1].lower() if "." in filename else ""
    ext = "".join(ch for ch in ext if ch.isascii() and ch.isalnum())
    return f"{uuid.uuid4().hex[:16]}.{ext}" if ext else uuid.uuid4().hex[:16]


def allowed_file(filename: str) -> bool:
    """Return True when the filename extension is one of ALLOWED_EXTENSIONS (csv, tsv, txt, xlsx, xlsm, parquet)."""
    from core.constants import ALLOWED_EXTENSIONS

    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def normalize_predict_preprocess_mode(mode: str) -> str:
    """The scope of a blank or zero setting for new rows, which have no target to clean.

    A setting for the target columns only did nothing to the features in training, so it
    does nothing to them here.
    """
    return {"target": "none", "indicatorAndTarget": "indicator"}.get(mode, mode)


def make_console_streams_tolerant() -> None:
    """Let stdout and stderr write a character that their encoding does not have.

    On Windows the console streams of a built application use Windows-1252. A log
    line with a character outside that set, such as the minus sign U+2212 in a column
    name, raised UnicodeEncodeError inside the logging call. The error left the run
    without a result, and the page waited with no end. The streams now write such a
    character as an escape sequence.
    """
    import sys

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="backslashreplace")
        except (ValueError, OSError):
            continue
