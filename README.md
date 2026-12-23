# Automated Data Analysis & Visualization Platform

A Streamlit application that takes **any** CSV or Excel file and analyses it end to end:
dataset overview, data cleaning, missing-value imputation with a reason per column,
exploratory analysis, interactive charts, preprocessing and export. Built for the Data
Mining final project on the Stack Overflow Developer Survey 2026 dataset, but nothing in
the code knows about that dataset.

One button at the top runs the whole pass (detect, clean, impute, analyse, chart) and
prints a report of what it did. The pass ends with **no blank cells**: every column gets a
method chosen from its own statistics — an estimate (mean, median, most common value) or an
explicit "Not stated" label where a number would invent data — and the plan is shown, editable
and applied by default, so doing nothing is a valid path.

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
| Modelling (extra) | feature matrix, train/test split, model comparison, metrics, predict one case | extra, not required by the brief |
| Export & Download | CSV, Excel, PDF report, ZIP of charts, quality tables | 7 |

## How it survives a new dataset

`src/schema.py` detects each column's role from its values, not its name: numeric,
categorical, datetime, identifier, multi-select (`a;b;c`), or range label (`25-34`).
Every other module works from those roles. `tests/test_pipeline.py` runs the whole
pipeline on seven datasets (the survey, tips, titanic, flights, penguins, iris and a
synthetic messy file) and `tests/test_app_pages.py` renders all eight pages headlessly
on two of them. Three small demo files ship in `data/demo/` (tips, penguins, flights) so
the "works on a different dataset" claim can be shown without hunting for a CSV.

```bash
python tests/test_pipeline.py
python tests/test_app_pages.py
python tests/test_zero_blanks.py         # counts blank cells in the cleaned data on three datasets
python tests/test_imputation_plan_ui.py  # changes two methods in the plan and proves Apply used them
python tests/test_export_fresh.py        # parses the downloaded CSV, Excel and PDF back from the buttons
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
src/imputation.py       imputation plan: one method and one reason per column, editable
src/auto_pipeline.py    the one-button pass: clean, impute, analyse, chart, summarise
src/eda.py              frequencies, grouping, correlation, relationship tests
src/viz.py              the seven interactive charts
src/preprocessing.py    encoding and scaling
src/report.py           PDF report and chart exports
src/views/              one module per section of the interface
notebooks/              the deliverable notebook, same steps with outputs saved
scripts/answers.py      computes the 22 analysis answers
scripts/build_answers_doc.py  builds the Arabic answers document
docs/                   answers (PDF + JSON), figures, documentation
data/                   the dataset (CSV and the original Excel)
tests/                  pipeline and interface tests
```

## Documentation

- `docs/answers_ar.pdf` - answers to the 22 analysis questions, with the method for each.
- `docs/imputation_ar.pdf` - the imputation plan: every column, its method and why.
- `docs/documentation_ar.pdf` - project documentation (Arabic, English technical terms).
- `docs/slides_ar.pdf` and `docs/slides_ar.pptx` - presentation slides.
- `notebooks/Stack_Overflow_Analysis.ipynb` - the whole project as an English notebook, run top to
  bottom with outputs saved: load, quality, cleaning, the imputation plan, EDA, charts,
  preprocessing, then Q1 to Q22 each in its own cell, ending with a cell that checks every
  answer against `docs/answers_data.json` (the file the answers PDF is built from).
  `python scripts/build_notebook.py` rebuilds and re-runs it; open it with Jupyter
  (`pip install notebook`) if you want to run it yourself.

## Notes

- Free tooling only: Streamlit, pandas, numpy, plotly, matplotlib, scipy, scikit-learn,
  reportlab, openpyxl, joblib.
- The interface is in English (it matches the brief and the technical terms); the
  documentation and slides are in Arabic.
