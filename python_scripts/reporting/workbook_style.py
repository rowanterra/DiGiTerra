"""One look for every Excel file that DiGiTerra writes.

Arial is installed with Windows and with macOS, so a workbook has the same letters on both.
Header cells are bold on light gray with a line below. A table has its header row frozen, a
sheet of settings its column of labels. A score of a run shows the decimal places of the page
(score_formats), and other numbers keep the General format. The cell keeps the full value.

The first sheet of a workbook is About This File, with one line on what the file includes.

This module changes the look alone. A cell value is never changed here, and a workbook that a
person uploads is never passed to it.
"""

import datetime
import re

from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE, MergedCell
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.styles.cell_style import StyleArray
from openpyxl.utils import get_column_letter
from openpyxl.utils.indexed_list import IndexedList

FONT_NAME = "Arial"
FONT_SIZE = 10
MIN_WIDTH = 8
MAX_WIDTH = 60

# Sheets of the results workbook with labels in the first column and no header row.
SETTINGS_SHEETS = ("Preprocessing", "Model Selection", "Overall Performance")

# The reader of uploaded files knows the first sheet by its name and by the line in A1, so a
# workbook of DiGiTerra can be uploaded again. A file with an earlier line needs the line kept there.
ABOUT_SHEET = "About This File"
ABOUT_LINE = "Includes the most recent settings and results, not everything explored."

_HEADER_FONT = Font(name=FONT_NAME, size=FONT_SIZE, bold=True)
_HEADER_FILL = PatternFill("solid", start_color="FFEDEDED", end_color="FFEDEDED")
_HEADER_BORDER = Border(bottom=Side(style="thin", color="FF808080"))
_NO_BORDER = Border()


def _set_default_font(workbook) -> None:
    """Make Arial the font of the Normal style, which every cell without a style of its own has.

    One font for the whole file also covers empty cells, and a table of a million cells
    needs no style for each cell. openpyxl has no public setting for it.
    """
    font = Font(name=FONT_NAME, size=FONT_SIZE)
    fonts = list(workbook._fonts)
    if fonts[0] != font:
        fonts[0] = font
        workbook._fonts = IndexedList()
        # list.append keeps the position of each font, which the cells refer to.
        for entry in fonts:
            list.append(workbook._fonts, entry)
        workbook._fonts.clean = False
    workbook._named_styles["Normal"].font = font


def _shown(value, number_format: str = "General") -> str:
    if isinstance(value, (int, float)) and _DECIMALS.fullmatch(number_format):
        return f"{value:.{len(number_format.partition('.')[2])}f}"
    return f"{value:.6g}" if isinstance(value, float) else str(value)


_DECIMALS = re.compile(r"0(\.0+)?")
# Sheets of a run whose numbers are scores or values in the units of the target.
_SCORE_SHEETS = (
    "Overall Performance",
    "Classification Report",
    "Additional Metrics",
    "Per-Class Metrics",
    "Per-Class ROC AUC",
    "Per-Class Average Precision",
    "Train Results",
    "Test Results",
    "Score Ranges",
    "Largest Errors",
    "Scores by Group",
    "Learning Curve",
    "Summary",
    "Fold Scores",
)
# Rows and columns of those sheets with a count, or with a value of the file as it was measured.
_NOT_SCORES = ("Support", "Best K", "File row", "Test rows", "Training rows", "Measured", "Rows", "Folds", "Fold")


def score_formats(workbook, digits: int) -> None:
    """Show the scores of a run with the decimal places of the page: 0.51 is 0.510 on both."""
    digits = max(0, min(10, int(digits)))
    form = "0." + "0" * digits if digits else "0"
    for sheet in workbook.worksheets:
        if sheet.title not in _SCORE_SHEETS:
            continue
        head = {cell.column: str(cell.value or "") for cell in sheet[1]}
        by_row = head.get(1) in ("Metric", "Units")
        grid = False
        for row in sheet.iter_rows():
            texts = [cell.value for cell in row if isinstance(cell.value, str)]
            label = texts[-1] if texts else ""
            if label.startswith("Confusion matrix") or str(row[0].value).startswith("Confusion matrix"):
                break
            grid = grid or label == "Silhouette for each K"
            if by_row and label.startswith(_NOT_SCORES):
                continue
            for cell in row:
                value = cell.value
                if isinstance(value, bool) or not isinstance(value, (int, float)) or abs(value) >= 1e15:
                    continue
                # The column of K beside its silhouette holds whole numbers.
                if (grid and cell.column == 2) or (not by_row and head.get(cell.column, "").startswith(_NOT_SCORES)):
                    continue
                cell.number_format = form


def _header_cells(sheet, is_settings: bool) -> list:
    """The cells with a name in them: a header row, and labels in the first column."""
    if not is_settings:
        cells = [cell for cell in sheet[1] if cell.value is not None]
        if sheet["A1"].value is None:
            # A correlation or confusion matrix has a name for each row too.
            cells += [row[0] for row in sheet.iter_rows(min_row=2, max_col=1) if row[0].value is not None]
        return cells
    cells = []
    for row in sheet.iter_rows():
        if row[0].value is not None:
            cells.append(row[0])
        if sheet.title == "Model Selection" and row[0].row == 3:
            cells += [cell for cell in row[1:] if cell.value is not None]
        if str(row[0].value).startswith("Confusion matrix"):
            cells += [cell for cell in row[1:] if cell.value is not None]
    return cells


def _style_sheet(sheet, is_settings: bool) -> None:
    if sheet.max_row == 1 and sheet["A1"].value is None and sheet.max_column == 1:
        return
    header = {cell.coordinate for cell in _header_cells(sheet, is_settings)}
    widths: dict[int, float] = {}
    numeric: set[int] = set()
    wrapped: set[int] = set()
    for row in sheet.iter_rows():
        wraps = False
        for cell in row:
            if isinstance(cell, MergedCell):
                continue
            named = cell.coordinate in header if (cell.row == 1 or cell.column == 1 or is_settings) else False
            if cell.has_style and not named:
                # The writers of pandas and xlsxwriter set a look of their own.
                look = StyleArray()
                look.numFmtId = cell._style.numFmtId
                cell._style = look
            if cell.value is None:
                continue
            if isinstance(cell.value, (int, float)) and not isinstance(cell.value, bool):
                numeric.add(cell.column)
            text = _shown(cell.value, cell.number_format)
            longest = max((len(line) for line in text.splitlines()), default=0)
            # Bold letters are wider than the letters that Excel measures a column in.
            widths[cell.column] = max(widths.get(cell.column, 0), longest * 1.15 if named else longest)
            wraps = wraps or (isinstance(cell.value, str) and longest > MAX_WIDTH - 2)
        if wraps:
            wrapped.add(row[0].row)
            # Long text wraps inside its cell, and the other cells of the row stay at its first line.
            for cell in row:
                if cell.value is not None:
                    long = isinstance(cell.value, str) and len(cell.value) > MAX_WIDTH - 2
                    cell.alignment = Alignment(wrap_text=long or None, vertical="top")
    for coordinate in header:
        cell = sheet[coordinate]
        in_header_row = cell.row == 1 and not is_settings
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
        cell.border = _HEADER_BORDER if in_header_row else _NO_BORDER
        cell.alignment = Alignment(
            horizontal="right" if in_header_row and cell.column in numeric else "left",
            vertical="top" if cell.row in wrapped else None,
            wrap_text=len(str(cell.value)) > MAX_WIDTH - 2 or None,
        )
    if sheet.title == "Preprocessing" and is_settings:
        # One column of texts and numbers, such as the file name and the seed, starts at one edge.
        for row in sheet.iter_rows(min_col=2, max_col=2):
            if isinstance(row[0].value, (int, float)):
                row[0].alignment = Alignment(horizontal="left", vertical=row[0].alignment.vertical)
    for column, longest in widths.items():
        width = min(MAX_WIDTH, max(MIN_WIDTH, longest + 2))
        sheet.column_dimensions[get_column_letter(column)].width = width
    if is_settings:
        sheet.freeze_panes = "B1"
    else:
        sheet.freeze_panes = "B2" if sheet["A1"].value is None else "A2"


def about_facts(data_file=None, joined_files=(), model=None, created=None) -> list[str]:
    """The lines below the first cell of About This File. A fact that is not known has no line."""
    created = created or datetime.datetime.now(datetime.UTC)
    lines = [f"Data file: {data_file}"] if data_file else []
    lines += [f"Joined file: {name}" for name in joined_files if name]
    if model:
        lines.append(f"Model: {model}")
    from python_scripts.reporting.bundle import package_versions

    version = package_versions().get("digiterra")
    if version:
        lines.append(f"DiGiTerra version: {version}")
    lines.append(f"Created: {created:%Y-%m-%d %H:%M} UTC")
    return [ILLEGAL_CHARACTERS_RE.sub("\ufffd", line) for line in lines]


def table_facts(record, model=None) -> list[str]:
    """about_facts for the file record of an uploaded table (data_record in reporting/bundle.py)."""
    record = record or {}
    joined = [(join.get("second_file") or {}).get("filename") for join in record.get("joins") or []]
    return about_facts(record.get("filename"), joined, model)


def add_about_sheet(workbook, facts=None) -> None:
    """Put About This File in front of the other sheets, or give the one that is there new facts."""
    if ABOUT_SHEET in workbook.sheetnames:
        sheet = workbook[ABOUT_SHEET]
        if facts is None:
            return
        sheet.delete_rows(2, sheet.max_row)
    else:
        sheet = workbook.create_sheet(ABOUT_SHEET, 0)
    sheet["A1"] = ABOUT_LINE
    for row, fact in enumerate(facts or [], start=2):
        sheet.cell(row, 1).value = fact
    # The file opens on this sheet. Two selected sheets are a group, and typing in one changes both.
    for other in workbook.worksheets:
        other.sheet_view.tabSelected = other is sheet
    workbook.active = 0


def _style_about_sheet(sheet) -> None:
    sheet["A1"].font = _HEADER_FONT
    longest = max(len(str(cell.value or "")) for cell in sheet["A"])
    sheet.column_dimensions["A"].width = max(longest, len(ABOUT_LINE) * 1.15) + 2


def data_sheet_index(workbook) -> int:
    """The position of the sheet that an upload reads: the first one that is not About This File.

    A sheet of a person's own with that name and another first cell is read as any sheet.
    """
    sheets = workbook.worksheets
    if len(sheets) > 1 and sheets[0].title == ABOUT_SHEET:
        first = next(sheets[0].iter_rows(min_row=1, max_row=1, max_col=1, values_only=True), (None,))
        if first and first[0] == ABOUT_LINE:
            return 1
    return 0


def style_workbook(workbook, settings_sheets=()) -> None:
    """Give every sheet of an openpyxl workbook the look of this module.

    settings_sheets names the sheets with labels in the first column and no header row.
    A second call on the same workbook changes nothing.
    """
    _set_default_font(workbook)
    for sheet in workbook.worksheets:
        if sheet.title == ABOUT_SHEET and sheet["A1"].value == ABOUT_LINE:
            _style_about_sheet(sheet)
        else:
            _style_sheet(sheet, sheet.title in settings_sheets)
