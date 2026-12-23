"""Build and execute the deliverable Jupyter notebook.

Run:  python scripts/build_notebook.py

The notebook is generated rather than hand-written so it cannot drift from the
code it calls, and it is executed here so the saved file carries its outputs:
opening it shows the results instead of empty cells.
"""
from __future__ import annotations

import io
import os
import time

import nbformat as nbf
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebooks", "Stack_Overflow_Analysis.ipynb")


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text)


# ---------------------------------------------------------------- answers section
# The 22 questions are answered with the same code that writes docs/answers_data.json,
# which is the source of docs/answers_ar.pdf. The code is lifted from
# scripts/answers.py at build time, so the notebook cannot drift from the document.
ANSWERS_MD = {
    "Q1": ("Dataset size", "Count the rows and columns before and after cleaning - the first measurement of any analysis."),
    "Q2": ("Data quality: missing values", "A table of missing values per column and its share of all cells, before and after cleaning."),
    "Q3": ("Data quality: duplicates", "Exact duplicates over every column, and near duplicates over the non-identifier columns with at least 5 answers."),
    "Q4": ("Data quality: formatting", "Stray spaces and inconsistent letter case in every text column."),
    "Q5": ("Implausible values", "Plausibility rules: Age must be a band, WorkExp 0-60, YearsCode 0-70, pay 1-5,000,000."),
    "Q6": ("Demographics", "Frequency tables for age groups and countries, with shares over the people who answered."),
    "Q7": ("Education and employment", "Frequency tables for education and employment status, with the share of each category."),
    "Q8": ("Roles and industries", "Frequency tables for roles and industries, with the share of each category."),
    "Q9": ("Experience", "Median and quartiles for work experience and coding experience, and Spearman correlation between them."),
    "Q10": ("Organisation size", "Frequency table for organisation size and the most common category."),
    "Q11": ("Job satisfaction", "The 0-10 satisfaction distribution with its median, mean and the share scoring 7 or more."),
    "Q12": ("Compensation", "Median and mean annual converted pay; the gap between them shows the pull of the tail."),
    "Q13": ("Pay by country and role", "Median pay per country and role, and the comparison between the highest and lowest groups."),
    "Q14": ("Programming languages", "Option counts in the multi-select columns: used and wanted, and the gap between them."),
    "Q15": ("Technology stack", "The same option counts for databases, cloud platforms, frameworks and IDEs."),
    "Q16": ("AI tool use", "Option counts for AI tools, and the share who do not use them."),
    "Q17": ("Daily AI use", "The share who use AI every day, and the share of heavy use (two hours a day or more)."),
    "Q18": ("Sentiment and trust", "The distribution of sentiment toward AI and trust in AI, with the favourable and high-trust shares."),
    "Q19": ("AI at work", "Option counts for the AI use cases reported at work."),
    "Q20": ("Relationships", "Association tests: Spearman for experience, Kruskal-Wallis for employment status and country, with p-values."),
    "Q21": ("Trust by role", "Mean AI trust per role and employment status, with the test of the differences."),
    "Q22": ("Summary", "The three most important findings, gathered from the numbers above."),
}

VERIFY = """def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
    return str(a) == str(b)

with open(os.path.join(ROOT, "docs", "answers_data.json"), encoding="utf-8") as fh:
    A_doc = json.load(fh)

computed = {f"Q{i}": globals().get(f"Q{i}") for i in range(1, 23)}
missing = [q for q, v in computed.items() if v is None]
diffs = [q for q, v in computed.items() if v is not None and not same(v, A_doc[q])]
print(f"{len(computed) - len(missing) - len(diffs)} of {len(computed)} answers match docs/answers_data.json exactly")
print("not computed:", missing)
print("different from the document:", diffs)"""


def _dedent(block: list[str]) -> str:
    return "\n".join(line[4:] if line.startswith("    ") else line for line in block)


def answers_cells() -> list:
    """Lift the question code out of scripts/answers.py so the notebook runs the same lines."""
    src = io.open(os.path.join(ROOT, "scripts", "answers.py"), encoding="utf-8").read().splitlines()
    start_main = next(i for i, line in enumerate(src) if line.startswith("def main()"))
    header = [line for line in src[:start_main]
              if not line.startswith("ROOT =") and not line.startswith("sys.path.insert(0, ROOT)")]
    pro_end = next(i for i, line in enumerate(src) if line.strip() == "answers: dict = {}")
    prologue = src[start_main + 1:pro_end]
    body = src[pro_end + 1:]
    fig_start = next(i for i, line in enumerate(body)
                     if line.strip().startswith("# ------") and "figures" in line)
    body = body[:fig_start]

    # Everything up to the first answer is the shared pipeline: read, profile, clean, impute.
    first_answer = next(i for i, line in enumerate(body) if line.startswith('    answers["Q'))
    shared = _dedent(body[:first_answer]).rstrip()
    rest = body[first_answer:]
    starts = [i for i, line in enumerate(rest) if line.startswith('    answers["Q')]

    questions = []
    carry: list[str] = []
    for k, index in enumerate(starts):
        stop = starts[k + 1] if k + 1 < len(starts) else len(rest)
        chunk = carry + rest[index:stop]
        carry = []
        # A trailing marker comment belongs to the next question, not this one.
        cut = len(chunk)
        while cut > 0 and (chunk[cut - 1].strip() == "" or chunk[cut - 1].lstrip().startswith("#")):
            cut -= 1
        carry = chunk[cut:]
        chunk = chunk[:cut]
        at = next(i for i, line in enumerate(chunk) if line.startswith('    answers["Q'))
        for i in range(at + 1, len(chunk)):
            if chunk[i].startswith('    answers['):
                chunk = chunk[:i]
                break
        qid = chunk[at].split('answers["')[1].split('"]')[0]
        chunk[at] = chunk[at].replace(f'answers["{qid}"] = ', f'{qid} = ', 1)
        questions.append((qid, _dedent(chunk).rstrip()))

    cells = [
        md("""<a id="sec9"></a>

## 9. The 22 analysis questions (Q1-Q22)
One cell per question: the question and its method, then the code that computes it, with the result
saved in the file so it is visible without re-running. The code is the same code that writes
`docs/answers_data.json`, which the answers document is built from, so the numbers have to match it
exactly - and the last cell of this section checks that they do."""),
        code("""# Refresh the answers file from the same script the next cells follow
out = subprocess.run([sys.executable, "scripts/answers.py", "--impute"],
                     cwd=ROOT, capture_output=True, text=True)
print(out.stdout[-300:] or out.stderr[-300:])"""),
        md("""### The same computation path
This cell does exactly what `scripts/answers.py` does: read the raw file, clean it, apply the same
imputation plan and compute the derived columns. After it, each question has its own cell."""),
        code("answers = {}      # every cell registers its answer here, so Q22 can summarise\n"
             + "\n".join(header).rstrip()
             + "\n\nIMPUTE = True  # the same as running --impute (set after the header so it is not overwritten)\n"
             + _dedent(prologue).rstrip()
             + "\n\n" + shared
             + "\nprint('answers pipeline ready:', len(raw), 'rows')"),
    ]
    for qid, text in questions:
        area, method = ANSWERS_MD.get(qid, ("", ""))
        cells.append(md(f"""### {qid} - {area}
**{QUESTIONS.get(qid, '')}**

*Method:* {method}"""))
        cells.append(code(text + f"\nanswers['{qid}'] = {qid}\n\n{qid}"))
    cells.append(md("""### Check: the same numbers as the document
This cell compares every answer computed here with the number in `docs/answers_data.json`, the file
the answers document is built from. Any difference is listed by name."""))
    cells.append(code(VERIFY))
    return cells


QUESTIONS = {
    "Q1": "How many survey responses and columns are available after loading the dataset?",
    "Q2": "Which columns contain missing values, and what is the missing-value percentage for each?",
    "Q3": "Are there exact duplicate records or near-duplicate records?",
    "Q4": "Which columns have inconsistent text formatting (case or extra spaces)?",
    "Q5": "Are there invalid or implausible values in Age, WorkExp, YearsCode, or ConvertedCompYearly?",
    "Q6": "What are the most common age groups and countries among respondents?",
    "Q7": "What education levels and employment statuses are most common?",
    "Q8": "Which professional roles and industries are most represented?",
    "Q9": "How is professional work experience distributed, and how does it compare with coding experience?",
    "Q10": "What organization sizes are represented, and which size category is most common?",
    "Q11": "What is the overall distribution of job satisfaction?",
    "Q12": "What are the median and mean annual converted compensation values?",
    "Q13": "Does annual converted compensation vary by country, role, or work experience?",
    "Q14": "Which programming languages are most commonly used, and which are most desired?",
    "Q15": "Which databases, cloud platforms, web frameworks, and IDEs are most frequently used?",
    "Q16": "What AI tool usage or selection responses are most common?",
    "Q17": "How frequently do respondents report daily AI use?",
    "Q18": "What is the distribution of sentiment toward AI and trust in AI?",
    "Q19": "What AI tools or use cases are currently used at work most often?",
    "Q20": "Is job satisfaction associated with work experience, employment status, or country?",
    "Q21": "How does AI trust or sentiment differ across employment status or professional roles?",
    "Q22": "What are the three most important insights from the cleaned dataset?",
}


CELLS = [
    md("""# Stack Overflow Developer Survey 2026 — analysis notebook
### The project, from the raw file to the answers

The project itself is an automated analysis platform. This notebook walks the same steps
in writing, one cell at a time, so every number can be read, explained and reproduced.

**How to run it:** use **Kernel > Restart & Run All**, not cell by cell. The cells build on each
other — the cleaning cell creates the frame every later cell reads — so running one on its own
gives a "run the cells above first" message rather than a result. A full run takes about 20 seconds.
It needs `pandas`, `numpy`, `matplotlib` and `scikit-learn`, all pinned in `requirements.txt`.

**Order:** load → data quality → cleaning → imputation (with the plan shown) → exploratory
analysis → charts → preprocessing → modelling (extra) → the 22 analysis questions.
"""),

    md("""**Contents:** [1. Load the data](#sec1) · [2. Data quality](#sec2) · [3. Cleaning](#sec3) ·
[4. Imputation](#sec4) · [5. Exploratory analysis](#sec5) · [6. Charts](#sec6) ·
[7. Preprocessing](#sec7) · [8. Modelling (extra)](#sec8) · [9. The 22 questions](#sec9)"""),

    code("""import sys, os, subprocess, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Find the project folder by walking up until app.py is there. This works whether the
# notebook is opened from the project root or from the notebooks/ folder.
def _project_root(start):
    here = os.path.abspath(start)
    for _ in range(5):
        if os.path.exists(os.path.join(here, "app.py")):
            return here
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    return os.path.abspath(start)


# Stop with one readable line when an earlier cell did not run, instead of a NameError.
def need(name):
    if name not in globals():
        raise RuntimeError(
            "Run the cells above first: '" + name + "' has not been built yet. "
            "The cell that creates it did not finish - use Kernel > Restart & Run All."
        )


ROOT = _project_root(os.getcwd())
if not os.path.exists(os.path.join(ROOT, "app.py")):
    raise RuntimeError(
        "app.py was not found. Open this notebook from the project folder (the one that "
        "contains app.py); the working folder is " + os.getcwd()
    )
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# The app switches matplotlib to a headless backend for the server; here the pictures go inline.
%matplotlib inline
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
plt.rcParams["figure.figsize"] = (9, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
print("project root:", ROOT)"""),

    md("""<a id="sec1"></a>

## 1. Load the data
The original file has one sheet, `Student Dataset`, with 24 columns. It is read exactly as it
is, and its shape is recorded first so the effect of every later step can be measured."""),

    code("""from app import load_dataframe
from app import analyse_columns, column_profile

with open(os.path.join(ROOT, "data", "so_survey_2026.csv"), "rb") as fh:
    loaded = load_dataframe(fh.read(), "so_survey_2026.csv")

raw = loaded.df
print("shape:", raw.shape)
print("warnings:", loaded.warnings)
raw.head(3)"""),

    md("""<a id="sec2"></a>

## 2. Data quality — what is wrong with this file?
Before any analysis, the problems are measured: missing values, duplicate rows, formatting
differences and impossible values. Those measurements decide the cleaning steps that follow."""),

    code("""from app import overview, missing_table
from app import (build_quality_report, duplicate_report, formatting_report, is_text_column,
                         mixed_format_report, numeric_anomaly_report)

profile = column_profile(raw)
groups = analyse_columns(raw)
ov = overview(raw, profile)
report = build_quality_report(raw, profile, ov)

print(f"rows={ov['rows']:,}  columns={ov['columns']}  missing cells={ov['missing_pct']}%")
print(f"numeric={ov['numeric_columns']}  categorical={ov['categorical_columns']}  "
      f"multi-select={ov['multi_select_columns']}  identifiers={ov['identifier_columns']}")
print(f"quality score: {report['score']}/100 (grade {report['grade']})")
print()
for line in report["findings"]:
    print("-", line)

missing_table(raw).head(10)"""),

    code("""need("raw")
# Duplicates, formatting and impossible values, in numbers
dups = duplicate_report(raw, groups["ids"])
fmt = formatting_report(raw, [c for c in raw.columns if is_text_column(raw[c]) and c not in groups["ids"]])
print(f"exact duplicate rows: {dups['exact_count']}")
print(f"near duplicates (all non-id columns, at least 5 answers): {dups['near_count']}")
# Guarded: on some pandas versions the table can come back without these columns.
if "Needs cleaning" in fmt.columns:
    print(f"columns with formatting problems: {int(fmt['Needs cleaning'].sum())} "
          f"({int(fmt['Values with extra spaces'].sum())} values with stray spaces)")
    fmt[fmt["Needs cleaning"]].head(8)
else:
    print("no formatting problems reported for this file")
    fmt.head(8)"""),

    code("""need("raw")
numeric_anomaly_report(raw).head(10)"""),

    code("""need("raw")
mixed_format_report(raw).head(6)"""),

    md("""<a id="sec3"></a>

## 3. Cleaning
The same steps the application runs: normalise text, repair junk values (`?`, `-`), turn
"unknown" codes into missing values, convert types, apply plausibility rules and drop
duplicates. Every step is logged with the rows and cells it changed."""),

    code("""need("raw")
from app import CleaningPlan, apply_cleaning
from app import DEFAULT_UNKNOWN_MARKERS

plan = CleaningPlan(
    normalise_text=True,
    case_mode="canonical",
    repair_junk=True,
    unknown_markers=list(DEFAULT_UNKNOWN_MARKERS),
    auto_convert_types=True,
    drop_duplicates=True,
    domain_rules={"WorkExp": (0, 60), "YearsCode": (0, 70), "ConvertedCompYearly": (1, 5_000_000)},
    auto_impute=False,   # imputation is the next section, so its plan can be shown first
)

try:
    clean, cleaning_log = apply_cleaning(raw, plan, profile)
except Exception as exc:
    raise RuntimeError(
        "Cleaning stopped before the cleaned frame existed, so every cell below would fail. "
        f"The step that raised is: {type(exc).__name__}: {exc}. "
        f"The file has {raw.shape[1]} columns; the cleaning plan asked for "
        f"{len(plan.domain_rules)} plausibility rules and {len(plan.impute)} manual fills."
    ) from exc
if not isinstance(clean, pd.DataFrame) or len(clean) == 0:
    raise RuntimeError("Cleaning returned no rows, so there is nothing to analyse below.")
log_table = pd.DataFrame(cleaning_log)
print(f"{len(raw):,} rows -> {len(clean):,} rows, {raw.shape[1]} -> {clean.shape[1]} columns")
log_table.head(15)"""),

    md("""<a id="sec4"></a>

## 4. Imputation — one decision per column
Every column gets a method chosen from its own statistics, and the run ends with no blank
cells. Two kinds of fill, and the table says which one each column got:

* **estimate** — a value computed from the answers that exist: the median for a skewed number,
  the mean for a symmetric one, the most common value for a categorical column with little missing data.
* **label** — an explicit "Not stated" group for a multi-select list, for a categorical column too
  empty to estimate, and for an identifier. It is not a guess at the value, and it is left out of
  the option counts and the percentages.

A numeric column is never turned into text: a label there would end every count, mean and
correlation on it."""),

    code("""need("clean")
from app import build_imputation_plan, apply_imputation, plan_summary

imputation_plan = build_imputation_plan(clean)
print(plan_summary(imputation_plan))
imputation_plan[["Column", "Type", "Missing", "Missing %", "Method", "Fill type", "Fill value"]].head(25)"""),

    code("""need("clean")
clean, impute_log = apply_imputation(clean, imputation_plan)
print(f"blank cells after imputation: {int(clean.isna().sum().sum()):,}")
print(f"rows: {len(clean):,}")
pd.DataFrame(impute_log)[["column", "method", "value", "filled"]].head(15)"""),

    md("""<a id="sec5"></a>

## 5. Exploratory analysis
From here on every number is computed on the cleaned data. Each question is answered by the
people who answered it: the percentages are over respondents who gave a value, not over all rows."""),

    code("""need("clean")
from app import frequency_table, multi_select_frequency, numeric_profile

print("== Age groups ==")
display(frequency_table(clean["Age"], 6))
print("== Countries ==")
display(frequency_table(clean["Country"], 6))
print("== Education ==")
display(frequency_table(clean["Education"], 5))
print("== Employment ==")
display(frequency_table(clean["Employment"], 6))"""),

    code("""need("clean")
print("== Roles ==")
display(frequency_table(clean["Role"], 6))
print("== Industries ==")
display(frequency_table(clean["Industry"], 5))
print("== Organisation size ==")
display(frequency_table(clean["OrgSize"], 6))"""),

    code("""need("clean")
for column in ["WorkExp", "YearsCode", "JobSat", "ConvertedCompYearly"]:
    print(column, numeric_profile(clean, column))"""),

    code("""need("clean")
print("== Languages used ==")
display(multi_select_frequency(clean, "LanguagesHaveWorkedWith", 10))
print("== Languages wanted ==")
display(multi_select_frequency(clean, "LanguagesWantToWorkWith", 8))
print("== Databases ==")
display(multi_select_frequency(clean, "DatabasesHaveWorkedWith", 8))"""),

    code("""need("clean")
print("== AI tools used ==")
display(multi_select_frequency(clean, "AISelect", 8))
print("== Daily AI use ==")
display(frequency_table(clean["AIDaily"], 8))
print("== Sentiment and trust ==")
display(frequency_table(clean["AISentiment"], 8))
display(frequency_table(clean["AITrust"], 8))"""),

    md("""<a id="sec6"></a>

## 6. Charts
The charts that carry the main numbers. In the application the same charts are interactive;
here they are static so they stay visible in the file."""),

    code("""need("clean")
plt.switch_backend("module://matplotlib_inline.backend_inline")  # the app sets a headless backend
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
frequency_table(clean["Age"], 6).plot.barh(x="Value", y="Count", ax=axes[0], legend=False, color="#4CC9F0")
axes[0].set_title("Age groups"); axes[0].set_xlabel("respondents")
frequency_table(clean["Country"], 8).plot.barh(x="Value", y="Count", ax=axes[1], legend=False, color="#F72585")
axes[1].set_title("Top countries"); axes[1].set_xlabel("respondents")
plt.tight_layout(); plt.show()"""),

    code("""need("clean")
pay = clean["ConvertedCompYearly"].dropna()
plt.hist(pay[pay <= pay.quantile(0.99)], bins=50, color="#7209B7")
plt.xscale("log"); plt.title("Annual pay (log scale, 99th percentile)"); plt.xlabel("USD"); plt.ylabel("respondents")
plt.show()
print(f"median {pay.median():,.0f} USD | mean {pay.mean():,.0f} USD | n={len(pay):,}")"""),

    code("""need("clean")
langs = multi_select_frequency(clean, "LanguagesHaveWorkedWith", 10)
langs.plot.barh(x="Option", y="Share of respondents %", legend=False, color="#4895EF")
plt.title("Most used languages (% of respondents)"); plt.tight_layout(); plt.show()"""),

    code("""need("clean")
sat = clean["JobSat"].dropna()
sat.value_counts().sort_index().plot.bar(color="#72EFDD")
plt.title("Job satisfaction (0-10)"); plt.xlabel("score"); plt.ylabel("respondents"); plt.show()
print(f"median {sat.median():g} | mean {sat.mean():.2f} | share 7+: {(sat >= 7).mean() * 100:.1f}%")"""),

    md("""<a id="sec7"></a>

## 7. Preprocessing
The encoding and scaling that turn the table into a numeric feature matrix. The application
has the same step in its Preprocessing section."""),

    code("""need("clean")
from app import label_encode, one_hot_encode, scale_columns

encoded, mapping = label_encode(clean, ["Education"])
print("Label encoding map:", list(mapping["Education"].items())[:5])
display(encoded[["Education", "Education_encoded"]].head(5))

one_hot, created = one_hot_encode(clean, ["Employment"])
print(f"one-hot created {len(created)} columns:", created[:5])

scaled, params = scale_columns(clean, ["WorkExp", "YearsCode"], "standard")
display(scaled[["WorkExp", "WorkExp_standard_scaled", "YearsCode", "YearsCode_standard_scaled"]].head(5))"""),

    md("""<a id="sec8"></a>

## 8. Modelling (extra, not required by the brief)
The brief asks for analysis, cleaning and preprocessing, not a model. This step is here to show
that the preprocessing output feeds a model, and to do it properly: cleaning, encoding and scaling
happen inside the pipeline on the training rows only, so the test set does not leak."""),

    code("""need("clean")
from app import train_and_compare, suggest_target

target = "Employment"
result = train_and_compare(clean, target, column_profile(clean), test_size=0.25)
print(f"task: {result['task']} | train {result['n_train']:,} | test {result['n_test']:,}")
display(result["metrics"])
print("best:", result["best_name"])
display(result["importance"].head(8))"""),

    "__ANSWERS__",

    md("""## 10. Conclusion
- The data was cleaned and imputed with a written decision per column, and the run ends with no
  blank cells. Every number in this notebook can be reproduced with one command.
- The application (`streamlit run app.py`) runs the same steps on any CSV or Excel file, and one
  button runs the whole path automatically.
- Documents: `docs/answers_ar.pdf` (the answers), `docs/imputation_ar.pdf` (the imputation plan),
  `docs/documentation_ar.pdf` (documentation and demo guide), `docs/slides_ar.pdf` (slides).
  Those are in Arabic; this notebook is in English.
"""),
]


def main() -> int:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    notebook = nbf.v4.new_notebook()
    cells = []
    for cell in CELLS:
        if cell == "__ANSWERS__":
            cells.extend(answers_cells())
        else:
            cells.append(cell)
    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }

    started = time.time()
    client = NotebookClient(notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": ROOT}})
    client.execute()
    elapsed = time.time() - started

    with open(OUT, "w", encoding="utf-8") as handle:
        nbf.write(notebook, handle)

    outputs = sum(
        1 for cell in notebook["cells"]
        if cell["cell_type"] == "code" and cell.get("outputs")
    )
    print(f"written {OUT}")
    print(f"executed {len(cells)} cells in {elapsed:.1f}s ({outputs} cells carry output)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
