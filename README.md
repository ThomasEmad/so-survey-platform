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

**Tested on Python 3.10 with the exact versions pinned in `requirements.txt`** (pandas 2.3.3,
numpy 2.2.6, matplotlib 3.10.9, scikit-learn 1.7.2, streamlit 1.65.0). The same pins publish
wheels for Python 3.13, so installing them there gives the same stack; a different pandas or
numpy than the pinned one is the most likely reason something behaves differently.

**Notebook:** use **Kernel > Restart & Run All**, not cell by cell. The cells build on each
other, and running one alone gives a one-line "run the cells above first" message.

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

The schema section of `app.py` detects each column's role from its values, not its name: numeric,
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
app.py                  the whole application, in numbered sections (see the banner list at the top)
notebooks/              the English notebook: the same steps with the outputs saved
scripts/                the answer computation and the document builders
data/                   the dataset (CSV and the original Excel) plus three demo files
docs/                   answers, imputation plan, documentation, slides, figures
tests/                  five tests: pipeline, pages, zero blanks, plan editing, downloads
requirements.txt        everything needed to run it
```

`app.py` is one file on purpose: it is the thing he opens, runs and explains. Each section
starts with a banner (`# 6. CLEANING: the operations, the plan and the log`) and the sections
follow the path the data takes, so any part can be found by scrolling or searching for its
banner.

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
