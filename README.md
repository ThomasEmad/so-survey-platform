# Automated Data Analysis & Visualization Platform

A Streamlit application that takes **any** CSV or Excel file and analyses it end to end:
dataset overview, data cleaning, exploratory analysis, interactive charts, preprocessing
and export. Built for the Data Mining final project on the Stack Overflow Developer
Survey 2026 dataset, but nothing in the code knows about that dataset.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens on a welcome screen. Press **Load the bundled Stack Overflow dataset** to
start with the project data, or upload your own file from the sidebar.

## What is inside

| Section | What it does | Brief requirement |
|---|---|---|
| Dashboard | dimensions, quality score, missing-value chart, detected types | 1, bonus: quality report |
| Data Explorer | shape, column types, first/last rows, descriptive statistics, row filters | 1, bonus: filtering |
| Data Cleaning | missing values (8 strategies), duplicates, type conversion, IQR outliers, log of every step | 2 |
| Exploratory Analysis | mean/median/mode/std/min/max, frequencies, group-by, correlation, relationship tests | 3 |
| Visualization | histogram, bar, pie, box, scatter, line, correlation heatmap | 4 |
| Preprocessing | label encoding, one-hot encoding, StandardScaler, MinMaxScaler, feature table | 5 |
| Export & Download | CSV, Excel, PDF report, ZIP of charts, quality tables | 7 |

## How it survives a new dataset

`src/schema.py` detects each column's role from its values, not its name: numeric,
categorical, datetime, identifier, multi-select (`a;b;c`), or range label (`25-34`).
Every other module works from those roles. `tests/test_pipeline.py` runs the whole
pipeline on seven datasets (the survey, tips, titanic, flights, penguins, iris and a
synthetic messy file) and `tests/test_app_pages.py` renders all seven pages headlessly
on two of them.

```bash
python tests/test_pipeline.py
python tests/test_app_pages.py
```

## Project layout

```
app.py                  entry point: sidebar, navigation, error handling
src/config.py           settings and palette
src/data_loader.py      CSV/Excel reading, encodings, sheets
src/schema.py           automatic column-type detection
src/profiling.py        overview and descriptive statistics
src/quality.py          missing values, duplicates, formatting, anomalies, score
src/cleaning.py         the cleaning operations and the plan that runs them
src/eda.py              frequencies, grouping, correlation, relationship tests
src/viz.py              the seven interactive charts
src/preprocessing.py    encoding and scaling
src/report.py           PDF report and chart exports
src/views/              one module per section of the interface
scripts/answers.py      computes the 22 analysis answers
scripts/build_answers_doc.py  builds the Arabic answers document
docs/                   answers (PDF + JSON), figures, documentation
data/                   the dataset (CSV and the original Excel)
tests/                  pipeline and interface tests
```

## Documentation

- `docs/answers_ar.pdf` - answers to the 22 analysis questions, with the method for each.
- `docs/documentation_ar.pdf` - project documentation (Arabic, English technical terms).
- `docs/slides_ar.pdf` - presentation slides.

## Notes

- Free tooling only: Streamlit, pandas, numpy, plotly, matplotlib, scipy, reportlab.
- The interface is in English (it matches the brief and the technical terms); the
  documentation and slides are in Arabic.
