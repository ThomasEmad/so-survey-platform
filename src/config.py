"""Central settings for the Automated Data Analysis & Visualization Platform.

Every module reads its defaults from here, so behaviour is changed in one place.
Nothing in this file knows about a particular dataset: that is what makes the app
work on any uploaded file.
"""
from __future__ import annotations

APP_NAME = "Automated Data Analysis & Visualization Platform"
APP_SUBTITLE = "Upload any CSV or Excel file and analyse it end to end"

# Text values that mean "no answer" in survey exports. Kept conservative on
# purpose: real survey options such as "Prefer not to say" or "Not sure" are
# genuine answers and must NOT be turned into missing values.
DEFAULT_UNKNOWN_MARKERS = [
    "unknown",
    "n/a",
    "na",
    "not specified",
    "not available",
    "null",
    "nan",
    "none",
    "?",
]

# A column with more distinct values than this is treated as free text or an id
# rather than as a category we can chart.
MAX_CATEGORICAL_CARDINALITY = 50

# Separator used by survey exports to pack multiple choices into one cell.
MULTI_SELECT_SEPARATOR = ";"

# A column counts as multi-select when at least this share of its values
# contain the separator.
MULTI_SELECT_MIN_SHARE = 0.15

# An object column is converted to numeric automatically when at least this
# share of its non-missing values parse as numbers.
AUTO_NUMERIC_MIN_SHARE = 0.95

# An object column is converted to datetime when at least this share parses.
AUTO_DATETIME_MIN_SHARE = 0.90

# A column whose values are unique for at least this share of rows is treated as
# an identifier (ResponseId, user_id, ...). Identifiers are excluded from
# statistics and from duplicate detection on purpose.
ID_UNIQUE_RATIO = 0.98

# Values that survey exports use as "I don't know" sentinels in numeric fields.
SENTINEL_VALUES = [
    999,
    -999,
    9999,
    99999,
    999999,
    9999999,
    99999999,
    888888888,
    999999999,
    99999999999999,
]

PLOTLY_TEMPLATE = "plotly_dark"

PALETTE = [
    "#4CC9F0", "#F72585", "#B5179E", "#7209B7", "#3A0CA3",
    "#4361EE", "#4895EF", "#4CC9F0", "#56CFE1", "#72EFDD",
    "#80FFDB", "#FDE74C", "#FFB703", "#FB8500",
]

# Dark theme shared by the PDF report and the static figures.
DARK_BG = "#0E1117"
DARK_PANEL = "#161B22"
DARK_TEXT = "#E6EDF3"
DARK_MUTED = "#8B949E"
DARK_ACCENT = "#4CC9F0"
DARK_GOOD = "#2ECC71"
DARK_WARN = "#F1C40F"
DARK_BAD = "#E74C3C"

SECTIONS = [
    "Dashboard",
    "Data Explorer",
    "Data Cleaning",
    "Exploratory Analysis",
    "Visualization",
    "Preprocessing",
    "Modelling (extra)",
    "Export & Download",
]
