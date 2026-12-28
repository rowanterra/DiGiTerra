"""The zip with every result of a session: the report, its LaTeX source, the plots, the workbooks and the tables."""

import datetime
import io
import logging
import zipfile
from pathlib import Path

import pandas as pd

from core.model_change import file_mark
from python_scripts.helpers import excel_table
from python_scripts.preprocessing.model_comparison import label as model_label
from python_scripts.reporting.report import Report
from python_scripts.reporting.report_pdf import write_pdf
from python_scripts.reporting.report_tex import plot_files, write_tex
from python_scripts.reporting.workbook_style import about_facts, add_about_sheet, style_workbook

logger = logging.getLogger(__name__)


def predictions_workbook(csv_path: Path, source: dict | None = None) -> bytes:
    """The rows of a predictions file as an Excel workbook. `source` has the file and model of the prediction."""
    source = source or {}
    model = model_label(source["model"]) if source.get("model") else None
    written = datetime.datetime.fromtimestamp(csv_path.stat().st_mtime, datetime.UTC)
    buffer = io.BytesIO()
    frame = pd.read_csv(csv_path)
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        excel_table(frame).to_excel(writer, sheet_name="Predictions", index=False)
        add_about_sheet(writer.book, about_facts(source.get("file"), model=model, created=written))
        style_workbook(writer.book)
    return buffer.getvalue()


def write_results_zip(report: Report, code: str | None = None, prediction_sources: dict | None = None) -> bytes:
    """The zip as bytes. A file that a later request wrote again is left out, as its plot is in the report."""
    sources = prediction_sources or {}
    newest = next(reversed(sources.values()), None)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("report.pdf", write_pdf(report))
        archive.writestr("report.tex", write_tex(report))
        for name, plot in plot_files(report):
            archive.writestr(name, plot.data, zipfile.ZIP_STORED)
        for name, path, mark in report.files:
            try:
                if mark is not None and file_mark(path) != mark:
                    continue
                archive.write(path, name)
            except OSError as error:
                logger.warning("The file %s is not in the zip: %s", name, error)
                continue
            if name == "predictions.csv":
                try:
                    archive.writestr("predictions.xlsx", predictions_workbook(path, sources.get(path.name, newest)))
                except Exception as error:  # a file with more rows than Excel takes stays a CSV
                    logger.warning("The workbook of the predictions is not in the zip: %s", error)
        if code:
            archive.writestr("run_code.py", code)
    return out.getvalue()
