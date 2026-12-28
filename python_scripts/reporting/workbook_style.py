"""One look for every Excel file that DiGiTerra writes.

Arial is installed with Windows and with macOS, so a workbook has the same letters on both.
Header cells are bold on light gray with a line below. A table has its header row frozen, a
sheet of settings its column of labels. Numbers keep the General format, which shows as many
digits as the column has room for, and the cell keeps the full value.

This module changes the look alone. A cell value is never changed here, and a workbook that a
person uploads is never passed to it.
"""

from openpyxl.cell.cell import MergedCell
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


def _shown(value) -> str:
    return f"{value:.6g}" if isinstance(value, float) else str(value)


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
            text = _shown(cell.value)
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


def style_workbook(workbook, settings_sheets=()) -> None:
    """Give every sheet of an openpyxl workbook the look of this module.

    settings_sheets names the sheets with labels in the first column and no header row.
    A second call on the same workbook changes nothing.
    """
    _set_default_font(workbook)
    for sheet in workbook.worksheets:
        _style_sheet(sheet, sheet.title in settings_sheets)
