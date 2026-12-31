"""The report as LaTeX source for pdflatex, with the sections, tables and plots of the PDF."""

import re
import unicodedata

from python_scripts.reporting.report import NOTE, TITLE, Plot, Report, Table
from python_scripts.reporting.report_pdf import column_widths

PREAMBLE = r"""% Run pdflatex two or three times, because the columns of the tables line up from the second time on.
\documentclass[10pt,letterpaper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\IfFileExists{lmodern.sty}{\usepackage{lmodern}}{}
\usepackage[margin=1in]{geometry}
\usepackage{textcomp}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{colortbl}
\setlength{\parindent}{0pt}
\setlength{\LTleft}{0pt}
\setlength{\LTpre}{2pt}
\setlength{\LTpost}{10pt}
\setlength{\aboverulesep}{1.5pt}
\setlength{\belowrulesep}{1.5pt}
\newcommand{\rowline}{\arrayrulecolor[gray]{0.8}\midrule[0.4pt]\arrayrulecolor{black}}
% A new page when less than this height is left, so that a title stays with its table.
\newcommand{\need}[1]{\par\dimen0=\pagegoal\advance\dimen0 by -\pagetotal
  \ifdim\pagetotal>0pt\relax\ifdim\dimen0<#1\relax\newpage\fi\fi}
\newcommand{\plotcaption}[1]{\par\medskip\refstepcounter{figure}{\small Figure \thefigure: #1}}
"""

_SPECIAL = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_\allowbreak{}",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "|": r"\textbar{}",
    '"': r"\textquotedbl{}",
    "`": r"\textasciigrave{}",
    # A bracket or a star at the start of a row would be read as an argument of the line break before it.
    "[": "{[}",
    "]": "{]}",
    "*": "{*}",
    # Two of these in a row are one sign in the typeface.
    "-": "-{}",
    ",": ",{}",
    "'": "'{}",
    "/": r"/\allowbreak{}",
    ".": r".\allowbreak{}",
}
_LETTERS = {
    "ß": r"\ss{}", "æ": r"\ae{}", "Æ": r"\AE{}", "œ": r"\oe{}", "Œ": r"\OE{}", "ø": r"\o{}", "Ø": r"\O{}",
    "ł": r"\l{}", "Ł": r"\L{}", "đ": r"\dj{}", "Đ": r"\DJ{}", "ð": r"\dh{}", "Ð": r"\DH{}", "þ": r"\th{}",
    "Þ": r"\TH{}", "ı": r"\i{}",
    "°": r"\textdegree{}", "±": r"$\pm$", "×": r"$\times$", "÷": r"$\div$", "·": r"$\cdot$", "−": "$-$",
    "≤": r"$\leq$", "≥": r"$\geq$", "≠": r"$\neq$", "≈": r"$\approx$", "∞": r"$\infty$", "√": r"$\surd$",
    "→": r"$\rightarrow$", "←": r"$\leftarrow$", "‰": r"\textperthousand{}", "€": r"\texteuro{}",
    "£": r"\pounds{}", "¥": r"\textyen{}", "§": r"\S{}", "©": r"\textcopyright{}", "®": r"\textregistered{}",
    "™": r"\texttrademark{}", "–": r"\textendash{}", "—": r"\textemdash{}", "‐": "-{}", "‑": "-{}",
    "‘": r"\textquoteleft{}", "’": r"\textquoteright{}", "“": r"\textquotedblleft{}", "”": r"\textquotedblright{}",
    "„": r"\quotedblbase{}", "«": r"\guillemotleft{}", "»": r"\guillemotright{}", "…": r"\dots{}",
    "•": r"\textbullet{}",
    "¿": r"\textquestiondown{}", "¡": r"\textexclamdown{}", "ª": r"\textordfeminine{}", "º": r"\textordmasculine{}",
    "¼": r"\textonequarter{}", "½": r"\textonehalf{}", "¾": r"\textthreequarters{}", "µ": r"\textmu{}", "μ": r"$\mu$",
    "α": r"$\alpha$", "β": r"$\beta$", "γ": r"$\gamma$", "δ": r"$\delta$", "ε": r"$\varepsilon$", "ζ": r"$\zeta$",
    "η": r"$\eta$", "θ": r"$\theta$", "ι": r"$\iota$", "κ": r"$\kappa$", "λ": r"$\lambda$", "ν": r"$\nu$",
    "ξ": r"$\xi$",
    "ο": "$o$", "π": r"$\pi$", "ρ": r"$\rho$", "σ": r"$\sigma$", "ς": r"$\varsigma$", "τ": r"$\tau$",
    "υ": r"$\upsilon$", "φ": r"$\varphi$", "χ": r"$\chi$", "ψ": r"$\psi$", "ω": r"$\omega$", "Γ": r"$\Gamma$",
    "Δ": r"$\Delta$", "∆": r"$\Delta$", "Θ": r"$\Theta$", "Λ": r"$\Lambda$", "Ξ": r"$\Xi$", "Π": r"$\Pi$",
    "Σ": r"$\Sigma$", "Φ": r"$\Phi$", "Ψ": r"$\Psi$", "Ω": r"$\Omega$",
    "¹": r"$^{1}$", "²": r"$^{2}$", "³": r"$^{3}$", "⁻": "$^{-}$", "⁺": "$^{+}$", "₋": "$_{-}$", "₊": "$_{+}$",
}  # fmt: skip
_LETTERS |= {c: f"$^{{{i}}}$" for i, c in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")} | {
    c: f"$_{{{i}}}$" for i, c in enumerate("₀₁₂₃₄₅₆₇₈₉")
}
_ACCENTS = {
    "\u0300": "`", "\u0301": "'", "\u0302": "^", "\u0303": "~", "\u0304": "=", "\u0306": "u", "\u0307": ".",
    "\u0308": '"', "\u030a": "r", "\u030b": "H", "\u030c": "v", "\u0323": "d", "\u0327": "c", "\u0328": "k",
}  # fmt: skip
_LONG_WORD = 24


def _character(character: str) -> str:
    if character in _SPECIAL:
        return _SPECIAL[character]
    if character.isascii():
        return character if character.isprintable() else " "
    if character in _LETTERS:
        return _LETTERS[character]
    parts = unicodedata.normalize("NFD", character)
    if len(parts) == 2 and parts[0].isascii() and parts[0].isalpha() and parts[1] in _ACCENTS:
        return f"\\{_ACCENTS[parts[1]]}{{{parts[0]}}}"
    if character.isspace():
        return " "
    # The letter stays in the source. The preamble says what pdflatex sets for it.
    return character


def escape(text: str) -> str:
    """The text for LaTeX. A long word can break between characters, as it does in the PDF."""
    out = []
    text = "".join(
        c for c in unicodedata.normalize("NFC", str(text)) if unicodedata.category(c) not in ("Cc", "Cf", "Cs", "Mn")
    )
    for word in re.split(r"( +)", text):
        letters = [_character(c) for c in word]
        if len(word) > _LONG_WORD:
            letters = ["".join(letters[i : i + 6]) for i in range(0, len(letters), 6)]
            letters = [r"\allowbreak{}".join(letters)]
        out.append("".join(letters))
    return "".join(out)


def _table(table: Table) -> str:
    sizes = {10.0: "", 9.0: r"\small", 8.0: r"\footnotesize", 7.0: r"\scriptsize"}
    size = next((size for size in sizes if column_widths(table, size)), 7.0)
    widths = column_widths(table, size) or [468 / len(table.rows[0]) - 12] * len(table.rows[0])
    name = sizes[size]
    if not table.head:
        columns = [r"p{0.98\linewidth}"] if len(widths) == 1 else [r"p{0.3\linewidth}", r"p{0.65\linewidth}"]
    else:
        # A little more room than in the PDF, because the typeface of LaTeX can differ.
        columns = [
            "r" if align == "r" else (f"p{{{width:.1f}pt}}" if sum(widths) > 420 else "l")
            for width, align in zip(widths, table.align, strict=True)
        ]
    columns = [rf">{{\raggedright\arraybackslash}}{c}" if c.startswith("p") else c for c in columns]
    height = min(len(table.rows), 14) * 16 + 50
    lines = [rf"\need{{{height}pt}}"]
    if table.title:
        lines.append(rf"\textbf{{{escape(table.title)}}}\par\nopagebreak")
    lines += [f"{{{name}", rf"\begin{{longtable}}{{@{{}}{''.join(columns)}@{{}}}}", r"\toprule"]
    if table.head:
        lines += [" & ".join(rf"\textbf{{{escape(h)}}}" for h in table.head) + r" \\", r"\midrule"]
    lines += [r"\endhead", r"\bottomrule", r"\endfoot"]
    rows = [" & ".join(escape(cell) for cell in row) + r" \\" for row in table.rows]
    lines.append("\n\\rowline\n".join(rows))
    return "\n".join([*lines, r"\end{longtable}}", ""])


def _plots(plots: list[tuple[str, Plot]]) -> str:
    out = []
    for i in range(0, len(plots), 2):
        pair = plots[i : i + 2]
        width = 0.48 if len(pair) == 2 else 0.7
        boxes = [
            rf"\begin{{minipage}}[b]{{{width}\linewidth}}\centering"
            "\n"
            rf"\includegraphics[width=\linewidth,height=0.42\textheight,keepaspectratio]{{{name}}}"
            "\n"
            rf"\plotcaption{{{escape(plot.caption)}}}"
            "\n"
            r"\end{minipage}"
            for name, plot in pair
        ]
        out.append("\\begin{center}\n" + "\\hfill\n".join(boxes) + "\n\\end{center}\n")
    return "\n".join(out)


def plot_files(report: Report) -> list[tuple[str, Plot]]:
    """The plots of the report with the file names that the LaTeX source uses."""
    out = []
    for section in report.sections:
        for plot in section.plots:
            words = re.sub(r"[^a-z0-9]+", "_", plot.caption.lower()).strip("_")[:50].strip("_")
            out.append((f"graphics/figure_{len(out) + 1:02d}_{words or 'plot'}.png", plot))
    return out


def write_tex(report: Report) -> str:
    """The LaTeX source of the report. The plots are read from the folder `graphics`."""
    names = plot_files(report)
    body = [
        rf"\begin{{center}}{{\LARGE {TITLE}\par}}\vspace{{6pt}}{{\large {escape(report.stamp)}\par}}"
        rf"\vspace{{4pt}}{{\small {escape(NOTE)}\par}}\end{{center}}",
        "",
    ]
    for section in report.sections:
        rows = min(len(section.tables[0].rows), 14) if section.tables else 0
        body.append(rf"\need{{{rows * 16 + 90}pt}}")
        body.append(rf"\section{{{escape(section.title)}}}")
        if not section.used:
            body += [escape(report.not_applicable), ""]
        body += [_table(table) for table in section.tables if table.rows]
        own = [(name, plot) for name, plot in names if any(plot is p for p in section.plots)]
        if own:
            body.append(_plots(own))
    body += [
        r"\need{80pt}",
        r"\vfill",
        r"\rule{0.4\linewidth}{0.4pt}\par",
        rf"{{\footnotesize {escape(report.citation)}\par}}",
    ]
    if report.disclaimer:
        body.append(rf"\vspace{{2pt}}{{\footnotesize {escape(report.disclaimer)}\par}}")
    text = "\n".join(body)
    # pdflatex stops at a letter that its typeface does not have, for example a Chinese one.
    unknown = sorted({c for c in text if not c.isascii()})
    declared = "".join(f"\\DeclareUnicodeCharacter{{{ord(c):04X}}}{{?}}\n" for c in unknown)
    return f"{PREAMBLE}{declared}\\begin{{document}}\n{text}\n\\end{{document}}\n"
