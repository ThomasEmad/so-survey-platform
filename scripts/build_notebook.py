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
    "Q1": ("حجم الداتا", "عدّ الصفوف والأعمدة قبل التنظيف وبعده — القياس الأول لأي تحليل."),
    "Q2": ("جودة البيانات: النقص", "جدول نقص لكل عمود ونسبته من إجمالي الخلايا، قبل التنظيف وبعده."),
    "Q3": ("جودة البيانات: التكرار", "تكرار بالحرف على كل الأعمدة، وشبه تكرار على الأعمدة غير المعرّفة بشرط 5 إجابات على الأقل."),
    "Q4": ("جودة البيانات: التنسيق", "مسافات زائدة واختلاف حالة الحروف في كل عمود نصي."),
    "Q5": ("القيم غير المنطقية", "قواعد معقولية: Age لازم يكون فئة، WorkExp 0-60، YearsCode 0-70، والمرتب 1-5,000,000."),
    "Q6": ("الديموغرافيا", "جدول تكرار للفئة العمرية والدول، والنسبة على اللي جاوبوا مش على كل الصفوف."),
    "Q7": ("التعليم وحالة العمل", "جدول تكرار للتعليم وحالة العمل، ونسبة كل فئة من اللي جاوبوا."),
    "Q8": ("الدور والمجال", "جدول تكرار للأدوار والمجالات، ونسبة كل فئة."),
    "Q9": ("الخبرة", "الوسيط والربعيات لسنين الخبرة وسنين الكود، وارتباط سبيرمان بينهم."),
    "Q10": ("حجم الشركة", "جدول تكرار لحجم الشركة وأكثر فئة شيوعًا."),
    "Q11": ("الرضا الوظيفي", "توزيع الرضا من 0 لـ10، مع الوسيط والمتوسط ونسبة الراضين 7+."),
    "Q12": ("المرتبات", "وسيط ومتوسط المرتب السنوي المحوّل، والفرق بينهم بيوضح أثر القيم المتطرفة."),
    "Q13": ("المرتب حسب الدولة والدور", "وسيط المرتب لكل دولة ودور وسنين خبرة، والمقارنة بين أعلى وأقل فئة."),
    "Q14": ("اللغات", "عدّ الاختيارات في الأعمدة متعددة الاختيار: المستخدمة والمطلوبة، والفجوة بينهم."),
    "Q15": ("التكنولوجي ستاك", "نفس العدّ لقواعد البيانات والسحابة والفريمورك والـ IDE."),
    "Q16": ("استخدام أدوات AI", "عدّ اختيارات أدوات الـ AI ونسبة اللي مش بيستخدموها."),
    "Q17": ("الاستخدام اليومي", "نسبة اللي بيستخدموا AI كل يوم، ونسبة الاستخدام الثقيل (ساعتين أو أكتر)."),
    "Q18": ("الاتجاه والثقة", "توزيع الاتجاه نحو AI والثقة فيه، ونسبة الإيجابي وثقة عالية."),
    "Q19": ("AI في الشغل", "عدّ حالات استخدام AI في الشغل."),
    "Q20": ("العلاقات", "اختبارات علاقة: سبيرمان للخبرة، وKruskal-Wallis لحالة العمل والدولة، مع p-value."),
    "Q21": ("الثقة حسب الدور", "متوسط الثقة في AI لكل دور وحالة عمل، مع اختبار الفروق."),
    "Q22": ("الخلاصة", "تجميع أهم النتائج من الأرقام اللي فوق في ثلاث نقاط."),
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

## 9. الإجابات على أسئلة التحليل (Q1-Q22)
كل سؤال في خلية لوحده: السؤال وطريقة الحساب، وبعده الكود اللي بيحسبه، والنتيجة محفوظة في الملف
عشان تبان من غير ما تعيد التشغيل. الكود نفسه هو اللي بيولّد `docs/answers_data.json`، ومنه
بيتبني `docs/answers_ar.pdf`، فالأرقام لازم تطلع زي المستند بالظبط — وفيه خلية تحقق في الآخر بتقارن."""),
        code("""# تحديث أرقام المستند من نفس السكريبت (نفس الحساب اللي في الخلايا اللي جاية)
out = subprocess.run([sys.executable, "scripts/answers.py", "--impute"],
                     cwd=ROOT, capture_output=True, text=True)
print(out.stdout[-300:] or out.stderr[-300:])"""),
        md("""### نفس مسار الحساب
الخلية دي بتحضّر نفس اللي `scripts/answers.py` بيعمله بالظبط: تقرا الملف الخام، بتنضّفه،
بتعوّض بنفس خطة التعويض، وبتحسب الأعمدة المشتقة. بعدها كل سؤال في خلية لوحده."""),
        code("answers = {}      # كل خلية بتسجّل إجابتها هنا، عشان Q22 تجمع من اللي قبلها\n"
             + "\n".join(header).rstrip()
             + "\n\nIMPUTE = True  # نفس تشغيل --impute اللي بيعمل مستند الإجابات (بعد الهيدر عشان ميغطيهاش)\n"
             + _dedent(prologue).rstrip()
             + "\n\n" + shared
             + "\nprint('answers pipeline ready:', len(raw), 'rows')"),
    ]
    for qid, text in questions:
        area, method = ANSWERS_MD.get(qid, ("", ""))
        cells.append(md(f"""### {qid} — {area}
**{QUESTIONS.get(qid, '')}**

*الطريقة:* {method}"""))
        cells.append(code(text + f"\nanswers['{qid}'] = {qid}\n\n{qid}"))
    cells.append(md("""### التحقق: نفس أرقام المستند
الخلية دي بتقارن كل إجابة اتحسبت هنا بالرقم اللي في `docs/answers_data.json`، اللي منه
بيتبني `docs/answers_ar.pdf`. لو فيه أي فرق بيطلع بالاسم."""))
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
    md("""# تحليل بيانات Stack Overflow Developer Survey 2026
### نوتبوك المشروع — من الملف الخام إلى الإجابات

البروجكت بتاعنا منصّة تحليل أوتوماتيكي، والنوتبوك ده بيعمل نفس الخطوات اللي التطبيق بيعملها،
بس بشكل مكتوب خطوة خطوة عشان كل رقم يبقى واضح ومتكرر.

**إزاي تشغّله:** من فولدر المشروع، افتح النوتبوك وشغّل الخلايا من الأول للآخر (Run All).
محتاج بس `pandas` و`numpy` و`matplotlib` و`scikit-learn`، وكلهم في `requirements.txt`.

**ترتيب الخطوات:** تحميل الداتا ← جودة البيانات ← التنظيف ← تعويض القيم الناقصة ←
تحليل استكشافي ← رسومات ← معالجة مسبقة ← نمذجة (إضافة) ← الإجابات.
"""),

    md("""**المحتويات:** [1. تحميل الداتا](#sec1) · [2. جودة البيانات](#sec2) · [3. التنظيف](#sec3) ·
[4. تعويض القيم الناقصة](#sec4) · [5. تحليل استكشافي](#sec5) · [6. الرسومات](#sec6) ·
[7. معالجة مسبقة](#sec7) · [8. النمذجة (إضافة)](#sec8) · [9. الإجابات Q1-Q22](#sec9)"""),

    code("""import sys, os, subprocess, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# عشان النوتبوك يلاقي الباكدج بتاعت المشروع لو اشتغل من جوه فولدر notebooks
ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.path.abspath(".")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
plt.rcParams["figure.figsize"] = (9, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
print("project root:", ROOT)"""),

    md("""<a id="sec1"></a>\n\n## 1. تحميل الداتا
الملف الأصلي فيه ورقة واحدة اسمها `Student Dataset`، و24 عمود. بنقراه زي ما هو
من غير أي تعديل، وبنسجّل شكله الأول عشان نقدر نقارن بعده."""),

    code("""from src.data_loader import load_dataframe
from src.schema import analyse_columns, column_profile

with open(os.path.join(ROOT, "data", "so_survey_2026.csv"), "rb") as fh:
    loaded = load_dataframe(fh.read(), "so_survey_2026.csv")

raw = loaded.df
print("shape:", raw.shape)
print("warnings:", loaded.warnings)
raw.head(3)"""),

    md("""<a id="sec2"></a>\n\n## 2. جودة البيانات — إيه المشاكل اللي في الملف؟
قبل أي تحليل بنقيس المشاكل: القيم الناقصة، الصفوف المكررة، اختلاف التنسيق، والقيم المستحيلة.
القياس ده هو اللي بيحدد خطوات التنظيف اللي بعد كده."""),

    code("""from src.profiling import overview, missing_table
from src.quality import (build_quality_report, duplicate_report, formatting_report,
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

    code("""# التكرار والتنسيق والقيم المستحيلة — بالأرقام
dups = duplicate_report(raw, groups["ids"])
fmt = formatting_report(raw, [c for c in raw.columns if raw[c].dtype == object and c not in groups["ids"]])
print(f"exact duplicate rows: {dups['exact_count']}")
print(f"near duplicates (all non-id columns, at least 5 answers): {dups['near_count']}")
print(f"columns with formatting problems: {int(fmt['Needs cleaning'].sum())} "
      f"({int(fmt['Values with extra spaces'].sum())} values with stray spaces)")
fmt[fmt["Needs cleaning"]].head(8)"""),

    code("""numeric_anomaly_report(raw).head(10)"""),

    code("""mixed_format_report(raw).head(6)"""),

    md("""<a id="sec3"></a>\n\n## 3. التنظيف
بنستخدم نفس خطوات التطبيق بالظبط: توحيد النصوص، إصلاح القيم الرمزية (`?` و`-`)،
تحويل أكواد «مش عارف» لقيم ناقصة، تحويل الأنواع، وقواعد المعقولية.
وكل خطوة بتتسجّل في لوج فيه عدد الصفوف والخلايا اللي اتغيرت."""),

    code("""from src.cleaning import CleaningPlan, apply_cleaning
from src.config import DEFAULT_UNKNOWN_MARKERS

plan = CleaningPlan(
    normalise_text=True,
    case_mode="canonical",
    repair_junk=True,
    unknown_markers=list(DEFAULT_UNKNOWN_MARKERS),
    auto_convert_types=True,
    drop_duplicates=True,
    domain_rules={"WorkExp": (0, 60), "YearsCode": (0, 70), "ConvertedCompYearly": (1, 5_000_000)},
    auto_impute=False,   # التعويض في الخطوة اللي بعدها عشان نشوف خطته الأول
)

clean, cleaning_log = apply_cleaning(raw, plan, profile)
log_table = pd.DataFrame(cleaning_log)
print(f"{len(raw):,} rows -> {len(clean):,} rows, {raw.shape[1]} -> {clean.shape[1]} columns")
log_table.head(15)"""),

    md("""<a id="sec4"></a>\n\n## 4. تعويض القيم الناقصة — قرار لكل عمود
التعويض مش طريقة واحدة للكل. كل عمود واخد طريقة على قد حالته، والسبب مكتوب:
الوسيط للأرقام المنحرفة، والقيمة الأكثر تكرارًا للفئوي اللي ناقصه قليل،
ومجموعة «Not stated» مستقلة للفئوي اللي ناقصه كبير، والأعمدة متعددة الاختيار بتفضل ناقصة."""),

    code("""from src.imputation import build_imputation_plan, apply_imputation, plan_summary

imputation_plan = build_imputation_plan(clean)
print(plan_summary(imputation_plan))
imputation_plan[["Column", "Type", "Missing", "Missing %", "Method", "Fill value"]].head(25)"""),

    code("""clean, impute_log = apply_imputation(clean, imputation_plan)
print(f"missing cells after imputation: {int(clean.isna().sum().sum()):,}")
print(f"rows: {len(clean):,}")
pd.DataFrame(impute_log)[["column", "method", "value", "filled"]].head(15)"""),

    md("""<a id="sec5"></a>\n\n## 5. التحليل الاستكشافي
من هنا كل الأرقام على الداتا بعد التنظيف والتعويض. كل سؤال بيتحسب على اللي عنده قيمة،
والنسبة على عدد اللي جاوبوا مش على كل الصفوف."""),

    code("""from src.eda import frequency_table, multi_select_frequency, numeric_profile

print("== الفئة العمرية ==")
display(frequency_table(clean["Age"], 6))
print("== الدول ==")
display(frequency_table(clean["Country"], 6))
print("== التعليم ==")
display(frequency_table(clean["Education"], 5))
print("== حالة العمل ==")
display(frequency_table(clean["Employment"], 6))"""),

    code("""print("== الأدوار الوظيفية ==")
display(frequency_table(clean["Role"], 6))
print("== المجالات ==")
display(frequency_table(clean["Industry"], 5))
print("== حجم الشركة ==")
display(frequency_table(clean["OrgSize"], 6))"""),

    code("""for column in ["WorkExp", "YearsCode", "JobSat", "ConvertedCompYearly"]:
    print(column, numeric_profile(clean, column))"""),

    code("""print("== اللغات المستخدمة ==")
display(multi_select_frequency(clean, "LanguagesHaveWorkedWith", 10))
print("== اللغات المطلوبة ==")
display(multi_select_frequency(clean, "LanguagesWantToWorkWith", 8))
print("== قواعد البيانات ==")
display(multi_select_frequency(clean, "DatabasesHaveWorkedWith", 8))"""),

    code("""print("== استخدام الـ AI ==")
display(multi_select_frequency(clean, "AISelect", 8))
print("== معدل الاستخدام اليومي ==")
display(frequency_table(clean["AIDaily"], 8))
print("== الاتجاه والثقة ==")
display(frequency_table(clean["AISentiment"], 8))
display(frequency_table(clean["AITrust"], 8))"""),

    md("""<a id="sec6"></a>\n\n## 6. الرسومات
الرسومات اللي بتوضح أهم الأرقام. في التطبيق نفس الرسومات تفاعلية، وهنا نسخة ثابتة
عشان تفضل ظاهرة في النوتبوك."""),

    code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))
frequency_table(clean["Age"], 6).plot.barh(x="Value", y="Count", ax=axes[0], legend=False, color="#4CC9F0")
axes[0].set_title("Age groups"); axes[0].set_xlabel("respondents")
frequency_table(clean["Country"], 8).plot.barh(x="Value", y="Count", ax=axes[1], legend=False, color="#F72585")
axes[1].set_title("Top countries"); axes[1].set_xlabel("respondents")
plt.tight_layout(); plt.show()"""),

    code("""pay = clean["ConvertedCompYearly"].dropna()
plt.hist(pay[pay <= pay.quantile(0.99)], bins=50, color="#7209B7")
plt.xscale("log"); plt.title("Annual pay (log scale, 99th percentile)"); plt.xlabel("USD"); plt.ylabel("respondents")
plt.show()
print(f"median {pay.median():,.0f} USD | mean {pay.mean():,.0f} USD | n={len(pay):,}")"""),

    code("""langs = multi_select_frequency(clean, "LanguagesHaveWorkedWith", 10)
langs.plot.barh(x="Option", y="Share of respondents %", legend=False, color="#4895EF")
plt.title("Most used languages (% of respondents)"); plt.tight_layout(); plt.show()"""),

    code("""sat = clean["JobSat"].dropna()
sat.value_counts().sort_index().plot.bar(color="#72EFDD")
plt.title("Job satisfaction (0-10)"); plt.xlabel("score"); plt.ylabel("respondents"); plt.show()
print(f"median {sat.median():g} | mean {sat.mean():.2f} | share 7+: {(sat >= 7).mean() * 100:.1f}%")"""),

    md("""<a id="sec7"></a>\n\n## 7. المعالجة المسبقة
الترميز والقياس اللي بيحوّل الجدول لجدول ميزات رقمي. في التطبيق نفس الحاجة موجودة
في قسم Preprocessing."""),

    code("""from src.preprocessing import label_encode, one_hot_encode, scale_columns

encoded, mapping = label_encode(clean, ["Education"])
print("Label encoding map:", list(mapping["Education"].items())[:5])
display(encoded[["Education", "Education_encoded"]].head(5))

one_hot, created = one_hot_encode(clean, ["Employment"])
print(f"one-hot created {len(created)} columns:", created[:5])

scaled, params = scale_columns(clean, ["WorkExp", "YearsCode"], "standard")
display(scaled[["WorkExp", "WorkExp_standard_scaled", "YearsCode", "YearsCode_standard_scaled"]].head(5))"""),

    md("""<a id="sec8"></a>\n\n## 8. النمذجة (إضافة، مش مطلوب في البرّيف)
البرّيف بيطلب تحليل وتنظيف ومعالجة، مش موديل. الخطوة دي موجودة بس عشان نورّي إن
جدول المعالجة بيدي موديل يقدر يتعلم منه، وبطريقة سليمة: التنظيف والترميز والقياس
جوّه الـ Pipeline على صفوف التدريب بس، فالاختبار مش بيتسرّب منه حاجة."""),

    code("""from src.modeling import train_and_compare, suggest_target

target = "Employment"
result = train_and_compare(clean, target, column_profile(clean), test_size=0.25)
print(f"task: {result['task']} | train {result['n_train']:,} | test {result['n_test']:,}")
display(result["metrics"])
print("best:", result["best_name"])
display(result["importance"].head(8))"""),

    "__ANSWERS__",

    md("""## 10. الخلاصة
- الداتا اتنضفت واتعوّضت بقرار مكتوب لكل عمود، وكل رقم في النوتبوك ده ممكن يتكرر بأمر واحد.
- التطبيق (`streamlit run app.py`) بيعمل نفس الخطوات على أي ملف CSV أو Excel، وفيه زر واحد
  بيشغّل المسار كله أوتوماتيك.
- المستندات: `docs/answers_ar.pdf` (الإجابات)، `docs/imputation_ar.pdf` (خطة التعويض)،
  `docs/documentation_ar.pdf` (التوثيق ودليل العرض)، و`docs/slides_ar.pdf` (الشرائح).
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
