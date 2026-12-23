"""Build and execute the deliverable Jupyter notebook.

Run:  python scripts/build_notebook.py

The notebook is generated rather than hand-written so it cannot drift from the
code it calls, and it is executed here so the saved file carries its outputs:
opening it shows the results instead of empty cells.
"""
from __future__ import annotations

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

    md("""## 1. تحميل الداتا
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

    md("""## 2. جودة البيانات — إيه المشاكل اللي في الملف؟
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

    md("""## 3. التنظيف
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

    md("""## 4. تعويض القيم الناقصة — قرار لكل عمود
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

    md("""## 5. التحليل الاستكشافي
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

    md("""## 6. الرسومات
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

    md("""## 7. المعالجة المسبقة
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

    md("""## 8. النمذجة (إضافة، مش مطلوب في البرّيف)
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

    md("""## 9. الإجابات على أسئلة التحليل
بنشغّل نفس السكريبت اللي بيولّد مستند الإجابات، وبنقرا النتيجة من الـ JSON،
عشان الأرقام في النوتبوك والمستند يبقوا نفس الأرقام بالظبط."""),

    code("""out = subprocess.run([sys.executable, "scripts/answers.py", "--impute"],
                     cwd=ROOT, capture_output=True, text=True)
print(out.stdout[-400:] or out.stderr[-400:])

with open(os.path.join(ROOT, "docs", "answers_data.json"), encoding="utf-8") as fh:
    A = json.load(fh)

rows = [
 ("Q1", "حجم الداتا", f"{A['Q1']['rows_raw']:,} صف x {A['Q1']['columns_raw']} عمود، وبعد التنظيف {A['Q1']['rows_clean']:,}"),
 ("Q2", "القيم الناقصة", f"{A['Q2']['overall_cells_missing_pct']}% من الخلايا، {A['Q2']['columns_with_missing']} عمود فيه نقص"),
 ("Q3", "التكرار", f"{A['Q3']['exact']} مكرر بالحرف + {A['Q3']['near']} شبه مكرر"),
 ("Q4", "التنسيق", f"{A['Q4']['columns_affected']} عمود فيه اختلاف تنسيق"),
 ("Q5", "قيم غير منطقية", f"Age {A['Q5']['age']['invalid_count']}، WorkExp {A['Q5']['workexp']['invalid_count']}، YearsCode {A['Q5']['yearscode']['invalid_count']}، المرتب {A['Q5']['converted_comp']['invalid_count']}"),
 ("Q6", "الديموغرافيا", f"{A['Q6']['age'][0]['Value']} = {A['Q6']['age'][0]['Share %']}%، {A['Q6']['country'][0]['Value']} = {A['Q6']['country'][0]['Share %']}%"),
 ("Q7", "التعليم والعمل", f"{A['Q7']['education'][0]['Value'][:28]} = {A['Q7']['education'][0]['Share %']}%، Employed = {A['Q7']['employment'][0]['Share %']}%"),
 ("Q8", "الدور والمجال", f"{A['Q8']['role'][0]['Value']} = {A['Q8']['role'][0]['Share %']}%، {A['Q8']['industry'][0]['Value']} = {A['Q8']['industry'][0]['Share %']}%"),
 ("Q9", "الخبرة", f"وسيط الخبرة {A['Q9']['workexp']['median']:g} سنة، وسيط الكود {A['Q9']['yearscode']['median']:g}، ارتباط {A['Q9']['correlation']['rho']}"),
 ("Q10", "حجم الشركة", f"{A['Q10']['table'][0]['Value']} = {A['Q10']['table'][0]['Share %']}%"),
 ("Q11", "الرضا الوظيفي", f"وسيط {A['Q11']['median']:g}، متوسط {A['Q11']['mean']:.2f}، راضين 7+ = {A['Q11']['share_7_plus']}%"),
 ("Q12", "المرتبات", f"وسيط {A['Q12']['median']:,}$، متوسط {A['Q12']['mean']:,}$"),
 ("Q13", "المرتب حسب الدولة والدور", f"{A['Q13']['by_country'][0]['group']} {A['Q13']['by_country'][0]['median']:,}$ مقابل {A['Q13']['by_country_low'][0]['group']} {A['Q13']['by_country_low'][0]['median']:,}$"),
 ("Q14", "اللغات", f"{A['Q14']['used'][0]['Option']} = {A['Q14']['used'][0]['Share of respondents %']}%، وأكبر فجوة {A['Q14']['gaps'][0]['language']} +{A['Q14']['gaps'][0]['gap']:g}"),
 ("Q15", "التكنولوجي ستاك", f"{A['Q15']['databases'][0]['Option']} = {A['Q15']['databases'][0]['Share of respondents %']}%، {A['Q15']['ides'][0]['Option']} = {A['Q15']['ides'][0]['Share of respondents %']}%"),
 ("Q16", "استخدام AI", f"{A['Q16']['table'][0]['Option'][:30]} = {A['Q16']['table'][0]['Share of respondents %']}%، مش بيستخدموه {A['Q16']['dont_use_share']}%"),
 ("Q17", "الاستخدام اليومي", f"{A['Q17']['daily_share']}% كل يوم، و{A['Q17']['heavy_share']}% ساعتين أو أكتر"),
 ("Q18", "الاتجاه والثقة", f"إيجابي {A['Q18']['favorable_share']}%، ثقة عالية {A['Q18']['trust_high_share']}%"),
 ("Q19", "AI في الشغل", f"{A['Q19']['table'][0]['Option']} = {A['Q19']['table'][0]['Share of respondents %']}%"),
 ("Q20", "الرضا والعلاقات", f"ارتباط الخبرة {A['Q20']['workexp']['rho']}، حالة العمل p={A['Q20']['employment']['p']}"),
 ("Q21", "الثقة حسب الدور", f"أعلى {A['Q21']['trust_by_role'][0]['group']} = {A['Q21']['trust_by_role'][0]['mean']}"),
 ("Q22", "الخلاصة", "سوق شاب، AI يومي بثقة حذرة، ومرتبات متطرفة بين الدول والسنين"),
]
answers = pd.DataFrame(rows, columns=["السؤال", "المحور", "أهم رقم"])
answers"""),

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
    notebook["cells"] = CELLS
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
    print(f"executed {len(CELLS)} cells in {elapsed:.1f}s ({outputs} cells carry output)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
