"""Report generation: an analysis report as PDF, plus data exports.

The PDF is drawn with ReportLab so the app needs no browser and no extra
service. It uses the same dark palette as the interface.
"""
from __future__ import annotations

import io
import zipfile
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .config import (
    DARK_ACCENT,
    DARK_BAD,
    DARK_BG,
    DARK_GOOD,
    DARK_MUTED,
    DARK_PANEL,
    DARK_TEXT,
    DARK_WARN,
    PALETTE,
)

# --------------------------------------------------------------------------- #
# Static charts (matplotlib) used inside the PDF
# --------------------------------------------------------------------------- #


def _dark_axes(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(DARK_PANEL)
    ax.set_title(title, color=DARK_TEXT, fontsize=11, pad=8)
    ax.set_xlabel(xlabel, color=DARK_MUTED, fontsize=8)
    ax.set_ylabel(ylabel, color=DARK_MUTED, fontsize=8)
    ax.tick_params(colors=DARK_MUTED, labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#2A2F3A")


def _figure_to_image(fig, width_mm: float = 165) -> Image:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight",
                facecolor=DARK_BG)
    plt.close(fig)
    buffer.seek(0)
    img = Image(buffer)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width_mm * mm
    img.drawHeight = width_mm * mm * ratio
    return img


def static_missing_chart(missing_table: pd.DataFrame, top_n: int = 15):
    table = missing_table[missing_table["Missing"] > 0].head(top_n)
    if table.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(table) + 1.2), facecolor=DARK_BG)
    ax.barh(table["Column"][::-1], table["Missing %"][::-1], color=PALETTE[1])
    _dark_axes(ax, "Missing values by column (%)", "Missing %")
    return _figure_to_image(fig)


def static_top_values(series: pd.Series, title: str, top_n: int = 12):
    counts = series.dropna().astype(str).value_counts().head(top_n)
    if counts.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(counts) + 1.2), facecolor=DARK_BG)
    labels = [str(v)[:38] for v in counts.index][::-1]
    ax.barh(labels, counts.values[::-1], color=PALETTE[0])
    _dark_axes(ax, title, "Rows")
    return _figure_to_image(fig)


def static_histogram(series: pd.Series, title: str):
    values = series.dropna()
    if values.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 3), facecolor=DARK_BG)
    ax.hist(values, bins=30, color=PALETTE[4], edgecolor=DARK_BG)
    _dark_axes(ax, title, "", "Rows")
    return _figure_to_image(fig)


def static_heatmap(corr: pd.DataFrame):
    if corr.empty or len(corr.columns) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7, 6), facecolor=DARK_BG)
    image = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels([c[:16] for c in corr.columns], rotation=90, fontsize=6)
    ax.set_yticklabels([c[:16] for c in corr.index], fontsize=6)
    ax.set_title("Correlation heatmap", color=DARK_TEXT, fontsize=11)
    ax.tick_params(colors=DARK_MUTED)
    colour_bar = fig.colorbar(image, ax=ax, fraction=0.04)
    colour_bar.ax.tick_params(colors=DARK_MUTED, labelsize=6)
    return _figure_to_image(fig)


# --------------------------------------------------------------------------- #
# PDF document
# --------------------------------------------------------------------------- #


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=20,
            textColor=colors.HexColor(DARK_TEXT), alignment=TA_LEFT, spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=13,
            textColor=colors.HexColor(DARK_ACCENT), spaceBefore=14, spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "body", parent=base["BodyText"], fontName="Helvetica", fontSize=9,
            textColor=colors.HexColor(DARK_TEXT), leading=13,
        ),
        "small": ParagraphStyle(
            "small", parent=base["BodyText"], fontName="Helvetica", fontSize=7.5,
            textColor=colors.HexColor(DARK_MUTED), leading=10,
        ),
    }


def _table_style(header_bg: str = DARK_PANEL) -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(DARK_ACCENT)),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor(DARK_TEXT)),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor(DARK_BG)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.HexColor(DARK_BG), colors.HexColor("#12161E")]),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#2A2F3A")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
    )


def _dataframe_table(df: pd.DataFrame, max_rows: int = 20) -> Table:
    frame = df.head(max_rows).copy()
    data = [list(frame.columns)] + frame.astype(str).values.tolist()
    table = Table(data, repeatRows=1)
    table.setStyle(_table_style())
    return table


def _page_background(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFillColor(colors.HexColor(DARK_BG))
    canvas.rect(0, 0, A4[0], A4[1], stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor(DARK_MUTED))
    canvas.setFont("Helvetica", 7)
    canvas.drawString(18 * mm, 10 * mm, "Automated Data Analysis Platform")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf_report(
    dataset_name: str,
    overview: dict,
    quality: dict,
    numeric_summary: pd.DataFrame,
    missing_table: pd.DataFrame,
    dtypes: pd.DataFrame,
    top_categories: dict[str, pd.Series],
    cleaning_log: list[dict] | None = None,
    correlation: pd.DataFrame | None = None,
    answers: list[tuple[str, str]] | None = None,
) -> bytes:
    """Assemble the analysis report and return the PDF bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
        title=f"Analysis report - {dataset_name}",
    )
    style = _styles()
    story: list = []

    story.append(Paragraph("Data Analysis Report", style["title"]))
    story.append(
        Paragraph(
            f"{dataset_name} &nbsp;|&nbsp; generated {datetime.now():%Y-%m-%d %H:%M}",
            style["small"],
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Dataset overview", style["h2"]))
    overview_rows = [
        ["Rows", f"{overview['rows']:,}"],
        ["Columns", f"{overview['columns']}"],
        ["Numeric columns", f"{overview['numeric_columns']}"],
        ["Categorical columns", f"{overview['categorical_columns']}"],
        ["Multi-select columns", f"{overview['multi_select_columns']}"],
        ["Missing cells", f"{overview['missing_cells']:,} ({overview['missing_pct']}%)"],
        ["Duplicate rows", f"{overview['duplicate_rows']:,}"],
        ["Memory", f"{overview['memory_mb']} MB"],
    ]
    overview_table = Table([["Measure", "Value"]] + overview_rows)
    overview_table.setStyle(_table_style())
    story.append(overview_table)

    story.append(Paragraph("2. Data quality", style["h2"]))
    story.append(
        Paragraph(
            f"Quality score: <b>{quality['score']}/100</b> (grade {quality['grade']}). "
            + " ".join(quality["findings"][:4]),
            style["body"],
        )
    )
    story.append(Spacer(1, 6))
    story.append(_dataframe_table(quality["missing"], max_rows=15))

    chart = static_missing_chart(quality["missing"])
    if chart is not None:
        story.append(Spacer(1, 8))
        story.append(chart)

    if not quality["anomalies"].empty:
        story.append(Paragraph("Impossible or sentinel values", style["h2"]))
        story.append(_dataframe_table(quality["anomalies"], max_rows=15))

    story.append(PageBreak())
    story.append(Paragraph("3. Column types", style["h2"]))
    story.append(_dataframe_table(dtypes, max_rows=40))

    if not numeric_summary.empty:
        story.append(Paragraph("4. Descriptive statistics", style["h2"]))
        story.append(_dataframe_table(numeric_summary, max_rows=20))

    if top_categories:
        story.append(PageBreak())
        story.append(Paragraph("5. Most frequent values", style["h2"]))
        for column, series in list(top_categories.items())[:4]:
            chart = static_top_values(series, f"Top values of {column}")
            if chart is not None:
                story.append(KeepTogether([chart, Spacer(1, 6)]))

    if correlation is not None and not correlation.empty:
        story.append(PageBreak())
        story.append(Paragraph("6. Correlation", style["h2"]))
        heat = static_heatmap(correlation)
        if heat is not None:
            story.append(heat)

    if cleaning_log:
        story.append(PageBreak())
        story.append(Paragraph("7. Cleaning log", style["h2"]))
        log_table = pd.DataFrame(cleaning_log)[
            [c for c in ["step", "detail"] if c in pd.DataFrame(cleaning_log).columns]
        ]
        story.append(_dataframe_table(log_table, max_rows=40))

    if answers:
        story.append(PageBreak())
        story.append(Paragraph("8. Analysis answers", style["h2"]))
        for question, answer in answers:
            story.append(Paragraph(f"<b>{question}</b>", style["body"]))
            story.append(Paragraph(answer, style["small"]))
            story.append(Spacer(1, 6))

    doc.build(story, onFirstPage=_page_background, onLaterPages=_page_background)
    return buffer.getvalue()


def build_figures_zip(figures: dict[str, str]) -> bytes:
    """Zip of chart HTML files, one per generated chart."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, html in figures.items():
            safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in name)[:80]
            archive.writestr(f"{safe or 'chart'}.html", html)
    return buffer.getvalue()
