"""The report as a PDF with the look of a LaTeX article, written by matplotlib.

DiGiTerra runs on computers without LaTeX. matplotlib has the Computer Modern typefaces of LaTeX
in its own files, so the PDF needs no other program and no other package.
"""

import io
import logging
import unicodedata
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import LoadFlags
from matplotlib.image import imread
from matplotlib.lines import Line2D

from python_scripts.plotting.plot_style import drawing
from python_scripts.reporting.report import NOTE, TITLE, Plot, Report, Table

logger = logging.getLogger(__name__)
# The library that puts the typefaces in the PDF writes about 60 lines into the log for each one.
logging.getLogger("fontTools").setLevel(logging.ERROR)

PAGE_WIDTH, PAGE_HEIGHT = 612.0, 792.0
LEFT, TOP, BOTTOM = 72.0, 72.0, 66.0
WIDTH = PAGE_WIDTH - 2 * LEFT
LINE = 1.28
CELL_GAP = 12.0
KEPT_WHOLE = 320.0
ROW_LINE = "0.8"
MAX_PLOT_HEIGHT = 300.0
# A plot whose width is more than this many times its height has the full width of the page.
WIDE = 1.75
# The Computer Modern files of matplotlib keep the old TeX layout, in which these characters
# are other signs. For example, the place of "<" has an inverted exclamation mark.
_OTHER_IN_COMPUTER_MODERN = set('"<>\\_{|}^~`')
_TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_COMPUTER_MODERN = {"regular": "cmr10.ttf", "bold": "cmb10.ttf"}
_STIX = {"regular": "STIXGeneral.ttf", "bold": "STIXGeneralBol.ttf"}
_DEJAVU = {"regular": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf"}
# Typefaces of Windows, macOS and Linux for names in Chinese, Japanese and Korean.
_EAST_ASIAN = (
    "Microsoft YaHei",
    "Yu Gothic",
    "Malgun Gothic",
    "SimSun",
    "PingFang SC",
    "Hiragino Sans",
    "Apple SD Gothic Neo",
    "Arial Unicode MS",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
)


@lru_cache(maxsize=16)
def _characters(path: str) -> frozenset:
    return frozenset(font_manager.get_font(path).get_charmap())


@lru_cache(maxsize=1)
def _east_asian() -> tuple[str, ...]:
    files = {f.name: f.fname for f in font_manager.fontManager.ttflist}
    return tuple(files[name] for name in _EAST_ASIAN if name in files)


@lru_cache(maxsize=4096)
def _font_of(character: str, weight: str) -> str | None:
    """The file of the first typeface that has the character, or None when none has it."""
    if character.isascii() and character not in _OTHER_IN_COMPUTER_MODERN:
        return str(_TTF / _COMPUTER_MODERN[weight])
    for path in (str(_TTF / _STIX[weight]), str(_TTF / _DEJAVU[weight]), *_east_asian()):
        if ord(character) in _characters(path):
            return path
    return None


@lru_cache(maxsize=8192)
def _advance(character: str, path: str) -> float:
    """The width of a character at size 1."""
    font = font_manager.get_font(path)
    font.set_size(100, 72)
    return font.load_char(ord(character), flags=LoadFlags.NO_HINTING).linearHoriAdvance / 65536 / 100


@lru_cache(maxsize=4096)
def _runs(text: str, weight: str) -> tuple[tuple[str, str, float], ...]:
    """The text in parts of one typeface each, with the width of a part at size 1."""
    out: list[list] = []
    for character in unicodedata.normalize("NFC", text):
        if unicodedata.category(character) in ("Cc", "Cf", "Cs", "Mn"):
            continue
        path = _font_of(character, weight)
        if path is None:
            character = "?"
            path = _font_of(character, weight)
        width = _advance(character, path)
        if out and out[-1][1] == path:
            out[-1][0] += character
            out[-1][2] += width
        else:
            out.append([character, path, width])
    return tuple((a, b, c) for a, b, c in out)


def text_width(text: str, size: float, weight: str = "regular") -> float:
    return sum(run[2] for run in _runs(text, weight)) * size


def wrap(text: str, size: float, width: float, weight: str = "regular") -> list[str]:
    """Lines no wider than the width. A word that is too long breaks between characters."""
    lines, line = [], ""
    for word in text.split(" "):
        longer = f"{line} {word}" if line else word
        if text_width(longer, size, weight) <= width:
            line = longer
            continue
        if line:
            lines.append(line)
        while text_width(word, size, weight) > width and len(word) > 1:
            cut = next(
                (i for i in range(1, len(word)) if text_width(word[: i + 1], size, weight) > width), len(word) - 1
            )
            # A break after an underscore, a dash or a slash reads better than one inside a word.
            better = max(word.rfind(c, 0, cut) for c in "_-/.,") + 1
            cut = better if better > cut / 2 else cut
            lines.append(word[:cut])
            word = word[cut:]
        line = word
    return [*lines, line]


class _Pages:
    """The pages of the PDF. `y` is the distance from the top of the page to the next free line."""

    def __init__(self, pdf: PdfPages):
        self.pdf, self.number, self.figure = pdf, 0, None
        # The title of a section, until the first table or plot of the section has its place.
        self.heading: tuple[int, str] | None = None
        self.new_page()

    def new_page(self) -> None:
        self.close()
        self.number += 1
        self.figure = Figure(figsize=(PAGE_WIDTH / 72, PAGE_HEIGHT / 72))
        self.y = TOP
        self.text(PAGE_WIDTH / 2, PAGE_HEIGHT - 36, str(self.number), 10, align="center")

    def close(self) -> None:
        if self.figure is not None:
            self.pdf.savefig(self.figure)
            self.figure = None

    @property
    def left(self) -> float:
        return PAGE_HEIGHT - BOTTOM - self.y

    @property
    def at_top(self) -> bool:
        return self.y <= TOP

    def need(self, height: float) -> None:
        """Start a new page when the height is not left on this one, then write a waiting section title."""
        if height + (33 if self.heading else 0) > self.left and not self.at_top:
            self.new_page()
        if self.heading:
            number, title = self.heading
            self.heading = None
            self.y += 24
            self.text(LEFT, self.y, str(number), 14, "bold")
            self.text(LEFT + 21, self.y, title, 14, "bold")
            self.y += 9

    def text(self, x: float, y: float, text: str, size: float, weight: str = "regular", align: str = "left") -> None:
        """Text whose baseline is at y."""
        if align != "left":
            x -= text_width(text, size, weight) * (1 if align == "right" else 0.5)
        for run, path, width in _runs(text, weight):
            if run.strip():
                self.figure.text(
                    x / PAGE_WIDTH,
                    1 - y / PAGE_HEIGHT,
                    run,
                    fontproperties=FontProperties(fname=path, size=size),
                    va="baseline",
                    ha="left",
                )
            x += width * size

    def rule(self, x: float, y: float, width: float, thickness: float, color: str = "black") -> None:
        ends = [x / PAGE_WIDTH, (x + width) / PAGE_WIDTH], [1 - y / PAGE_HEIGHT] * 2
        self.figure.add_artist(Line2D(*ends, linewidth=thickness, color=color, solid_capstyle="butt"))

    def picture(self, image, x: float, y: float, width: float, height: float) -> None:
        axes = self.figure.add_axes(
            (x / PAGE_WIDTH, 1 - (y + height) / PAGE_HEIGHT, width / PAGE_WIDTH, height / PAGE_HEIGHT)
        )
        axes.imshow(image, aspect="auto", interpolation="none")
        axes.set_axis_off()


def column_widths(table: Table, size: float) -> list[float] | None:
    """The width of each column, or None when the table does not fit at this size."""
    columns = len(table.rows[0])
    natural = [0.0] * columns
    for i in range(columns):
        cells = [text_width(row[i], size) for row in table.rows]
        if table.head:
            cells.append(text_width(table.head[i], size, "bold"))
        natural[i] = max(cells) + 0.5
    room = WIDTH - CELL_GAP * (columns - 1)
    if sum(natural) <= room:
        return natural
    if columns == 1:
        return [room]
    if not table.head and columns == 2:
        first = min(natural[0], room * 0.38)
        return [first, room - first]
    wide = [i for i in range(columns) if table.align[i] == "l"]
    fixed = sum(natural[i] for i in range(columns) if i not in wide)
    if not wide or (room - fixed) / len(wide) < 72:
        return None
    # A column that needs less than its share leaves the rest to the others.
    left, waiting = room - fixed, sorted(wide, key=lambda i: natural[i])
    while waiting:
        i = waiting.pop(0)
        natural[i] = min(natural[i], left / (len(waiting) + 1))
        left -= natural[i]
    return natural


def _table(pages: _Pages, table: Table) -> None:
    for size in (10.0, 9.0, 8.0, 7.0):
        widths = column_widths(table, size)
        if widths:
            break
    else:
        # Names that are too long for the page wrap in columns of equal width.
        room = WIDTH - CELL_GAP * (len(table.rows[0]) - 1)
        widths = [room / len(table.rows[0])] * len(table.rows[0])
    step = size * LINE
    # A table of names and values has the full width, so that the tables of a section line up.
    if not table.head:
        widths[-1] = WIDTH - CELL_GAP * (len(widths) - 1) - sum(widths[:-1])
        if len(widths) == 2:
            widths = [max(widths[0], 150.0), WIDTH - CELL_GAP - max(widths[0], 150.0)]
    total = sum(widths) + CELL_GAP * (len(widths) - 1)

    def cells(row, weight="regular"):
        return [wrap(text, size, width, weight) for text, width in zip(row, widths, strict=True)]

    def draw(lines, weight="regular"):
        x = LEFT
        for column, width, align in zip(lines, widths, table.align, strict=True):
            for i, line in enumerate(column):
                right = align == "r"
                y = pages.y + 3 + size * 0.8 + i * step
                pages.text(x + width if right else x, y, line, size, weight, "right" if right else "left")
            x += width + CELL_GAP
        pages.y += max(map(len, lines)) * step + 5

    head = cells(table.head, "bold") if table.head else None

    def begin():
        pages.rule(LEFT, pages.y, total, 0.9)
        if head:
            draw(head, "bold")
            pages.rule(LEFT, pages.y, total, 0.5)

    page = [cells(row) for row in table.rows]
    heights = [max(map(len, lines)) * step + 5 for lines in ([head] if head else []) + page]
    title = 24 if table.title else 0
    # A short table stays on one page. A longer one has at least its first rows under its title.
    whole = sum(heights) + title + 4
    pages.need(whole if whole <= KEPT_WHOLE else sum(heights[:3]) + title + 4)
    if table.title:
        pages.y += 14
        for line in wrap(table.title, 11, WIDTH, "bold"):
            pages.text(LEFT, pages.y, line, 11, "bold")
            pages.y += 14
        pages.y -= 7
    begin()
    for number, lines in enumerate(page):
        # A row longer than a page continues on the next one.
        while lines:
            fits = max(int((pages.left - 8) // step), 0)
            tallest = max(map(len, lines))
            if tallest > fits and (not pages.at_top and tallest <= 45):
                pages.rule(LEFT, pages.y, total, 0.9)
                pages.new_page()
                begin()
                fits = tallest
            fits = max(fits, 1)
            draw([column[:fits] or [""] for column in lines])
            lines = [column[fits:] for column in lines] if tallest > fits else None
            if lines:
                pages.rule(LEFT, pages.y, total, 0.9)
                pages.new_page()
                begin()
        if number < len(page) - 1:
            pages.rule(LEFT, pages.y, total, 0.4, ROW_LINE)
    pages.rule(LEFT, pages.y, total, 0.9)
    pages.y += 12


def _read(plot: Plot):
    """The picture on white, because a PDF keeps a see-through layer as a second picture."""
    image = imread(io.BytesIO(plot.data), format="png")
    if image.dtype != np.uint8:
        image = np.round(image * 255).astype(np.uint8)
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    if image.shape[2] == 4:
        seen = image[:, :, 3:].astype(np.float32) / 255
        image = np.round(image[:, :, :3] * seen + 255 * (1 - seen)).astype(np.uint8)
    return image


def _size(image) -> tuple[int, int]:
    """The width and height of a picture in pixels."""
    return image.shape[1], image.shape[0]


def _plot_rows(plots: list) -> list[list]:
    """Two plots in a row. A plot that is much wider than high has a row of its own."""
    rows, waiting = [], []
    for item in plots:
        width, height = _size(item[0])
        if width > WIDE * height:
            if waiting:
                rows.append(waiting)
                waiting = []
            rows.append([item])
            continue
        waiting.append(item)
        if len(waiting) == 2:
            rows.append(waiting)
            waiting = []
    return [*rows, waiting] if waiting else rows


def _plots(pages: _Pages, plots: list[Plot], number: int) -> int:
    read = []
    for plot in plots:
        try:
            read.append((_read(plot), plot.caption))
        except (OSError, ValueError, SyntaxError) as error:
            logger.warning("The plot %s is not in the report: %s", plot.name, error)
    for row in _plot_rows(read):
        width, height = _size(row[0][0])
        room = (WIDTH - 18) / 2 if len(row) == 2 else WIDTH * (1.0 if width > WIDE * height else 0.6)
        sizes = []
        for image, _ in row:
            width, height = _size(image)
            scale = min(room / width, MAX_PLOT_HEIGHT / height)
            sizes.append((width * scale, height * scale))
        height = max(h for _, h in sizes)
        captions = []
        for _, caption in row:
            number += 1
            captions.append(wrap(f"Figure {number}: {caption}", 9, room))
        below = 8 + max(map(len, captions)) * 9 * LINE + 10
        pages.need(height + below)
        middle = LEFT + room / 2 if len(row) == 2 else PAGE_WIDTH / 2
        for (image, _), (w, h), lines in zip(row, sizes, captions, strict=True):
            pages.picture(image, middle - w / 2, pages.y + height - h, w, h)
            for i, line in enumerate(lines):
                pages.text(middle, pages.y + height + 13 + i * 9 * LINE, line, 9, align="center")
            middle += room + 18
        pages.y += height + below
    return number


def write_pdf(report: Report) -> bytes:
    """The report as the bytes of a PDF file."""
    out = io.BytesIO()
    details = {"Title": TITLE, "Creator": f"DiGiTerra {report.version or ''}".strip(), "CreationDate": report.made_at}
    # The style of the plots is not the style of the report, so the settings go back to those of matplotlib.
    with drawing(), matplotlib.rc_context({"pdf.fonttype": 42, "text.parse_math": False, "text.usetex": False}):
        with PdfPages(out, metadata=details) as pdf:
            pages = _Pages(pdf)
            pages.y += 14
            pages.text(PAGE_WIDTH / 2, pages.y, TITLE, 17, align="center")
            pages.y += 24
            pages.text(PAGE_WIDTH / 2, pages.y, report.stamp, 12, align="center")
            pages.y += 18
            pages.text(PAGE_WIDTH / 2, pages.y, NOTE, 9, align="center")
            pages.y += 8
            figures = 0
            for number, section in enumerate(report.sections, start=1):
                pages.heading = (number, section.title)
                if not section.used:
                    pages.need(20)
                    pages.y += 11
                    pages.text(LEFT, pages.y, report.not_applicable, 10)
                    pages.y += 4
                for table in section.tables:
                    if table.rows:
                        _table(pages, table)
                figures = _plots(pages, section.plots, figures)
            texts = [wrap(text, 8, WIDTH) for text in (report.citation, report.disclaimer) if text]
            lines = [line for text in texts for line in text]
            starts = {sum(map(len, texts[:i])) for i in range(len(texts))}
            pages.need(len(lines) * 8 * LINE + 26)
            pages.y += 14
            pages.rule(LEFT, pages.y, WIDTH * 0.4, 0.4)
            for i, line in enumerate(lines):
                pages.y += 8 * LINE + (2 if i in starts else 0)
                pages.text(LEFT, pages.y, line, 8)
            pages.close()
    return out.getvalue()
