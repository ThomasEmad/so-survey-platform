"""Loading CSV and Excel files safely.

The loader is deliberately defensive: real files arrive with a byte-order mark,
Windows encodings, comma or semicolon separators, empty trailing columns and
several sheets. Every one of those cases is handled here so the rest of the app
can assume a clean DataFrame.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

import pandas as pd

CSV_EXTENSIONS = {".csv", ".txt", ".tsv"}
EXCEL_EXTENSIONS = {".xlsx", ".xlsm", ".xls"}

ENCODINGS = ["utf-8-sig", "utf-8", "cp1256", "cp1252", "latin-1"]


@dataclass
class LoadResult:
    """What the loader hands back to the app."""

    df: pd.DataFrame
    filename: str
    sheet: str | None = None
    warnings: list[str] = field(default_factory=list)


class LoadError(Exception):
    """Raised when a file cannot be read at all, with a message for the user."""


def _extension(filename: str) -> str:
    name = filename.lower()
    dot = name.rfind(".")
    return name[dot:] if dot != -1 else ""


def is_excel(filename: str) -> bool:
    return _extension(filename) in EXCEL_EXTENSIONS


def list_sheets(file_bytes: bytes, filename: str) -> list[str]:
    """Return the sheet names of an Excel file (empty list for CSV)."""
    if not is_excel(filename):
        return []
    try:
        with pd.ExcelFile(io.BytesIO(file_bytes)) as book:
            return list(book.sheet_names)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user as text
        raise LoadError(f"Could not open the Excel file: {exc}") from exc


def _sniff_separator(text: str) -> str:
    """Guess the delimiter of a CSV file from its first few lines."""
    sample = text[:8000]
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        # Fall back to the character that splits the header most evenly.
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        counts = {sep: first_line.count(sep) for sep in [",", ";", "\t", "|"]}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _read_csv(file_bytes: bytes, filename: str, warnings: list[str]) -> pd.DataFrame:
    """Read a delimited text file, trying several encodings."""
    last_error: Exception | None = None
    for encoding in ENCODINGS:
        try:
            text = file_bytes.decode(encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        separator = _sniff_separator(text)
        if encoding not in ("utf-8-sig", "utf-8"):
            warnings.append(f"File was decoded as {encoding}.")
        return pd.read_csv(
            io.StringIO(text),
            sep=separator,
            keep_default_na=True,
            na_values=["", "NA", "N/A", "null", "NULL", "None", "none"],
            low_memory=False,
        )
    raise LoadError(f"Could not decode the file with any known encoding ({last_error}).")


def _read_excel(
    file_bytes: bytes, filename: str, sheet: str | None, warnings: list[str]
) -> tuple[pd.DataFrame, str | None]:
    try:
        book = pd.ExcelFile(io.BytesIO(file_bytes))
    except Exception as exc:  # noqa: BLE001
        raise LoadError(f"Could not open the Excel file: {exc}") from exc

    chosen = sheet or book.sheet_names[0]
    if chosen not in book.sheet_names:
        raise LoadError(f"Sheet '{chosen}' is not in the file. Found: {book.sheet_names}")
    if sheet is None and len(book.sheet_names) > 1:
        warnings.append(
            f"The file has {len(book.sheet_names)} sheets; "
            f"'{chosen}' was loaded because it is the first one."
        )
    df = book.parse(chosen)
    return df, chosen


def load_dataframe(
    file_bytes: bytes, filename: str, sheet: str | None = None
) -> LoadResult:
    """Load an uploaded file into a DataFrame.

    The returned frame keeps the original column names and order. Cleaning of
    names, types and duplicates is a separate, logged step so the user can see
    what changed.
    """
    warnings: list[str] = []
    if not file_bytes:
        raise LoadError("The uploaded file is empty.")

    if is_excel(filename):
        df, used_sheet = _read_excel(file_bytes, filename, sheet, warnings)
    else:
        df = _read_csv(file_bytes, filename, warnings)
        used_sheet = None

    if df.empty:
        raise LoadError("The file was read but contains no rows.")

    # Drop columns and rows that are completely empty (common in Excel exports).
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        warnings.append(f"{len(empty_cols)} empty column(s) were removed.")

    df = df.dropna(how="all")

    # Duplicate header names break selection widgets, so make them unique.
    if df.columns.duplicated().any():
        df.columns = pd.io.common.dedup_names(df.columns, is_potential_duplicate=True)
        warnings.append("Duplicate column names were made unique.")

    df.columns = [str(c).strip() for c in df.columns]
    return LoadResult(df=df, filename=filename, sheet=used_sheet, warnings=warnings)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a DataFrame to UTF-8 CSV (BOM included so Excel opens Arabic)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    """Serialise a DataFrame to a single-sheet .xlsx file."""
    buffer = io.BytesIO()
    safe_sheet = str(sheet_name)[:31] or "Data"
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name=safe_sheet)
    return buffer.getvalue()
