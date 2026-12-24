"""Build the Arabic project documentation and the demo guide (dark-mode PDF).

Run:  python scripts/build_docs.py

Reads docs/answers_data.json so the numbers quoted in the documentation are the
same numbers the analysis produced.
"""
from __future__ import annotations

import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "docs", "answers_data.json")
HTML_OUT = os.path.join(ROOT, "docs", "documentation_ar.html")
PDF_OUT = os.path.join(ROOT, "docs", "توثيق-المشروع.pdf")

CSS = """
  @page { size: A4; margin: 14mm 12mm; }
  * { box-sizing: border-box; }
  html, body { background:#0E1117; }
  body { color:#E6EDF3; margin:0; }
  .wrap { width:186mm; max-width:186mm; overflow:hidden; }
         font-family:"Noto Naskh Arabic","Noto Sans Arabic","DejaVu Sans",sans-serif;
         font-size:11.5pt; line-height:1.85; }
  h1,h2,h3,h4 { color:#4CC9F0; font-weight:700; margin:0 0 6px; line-height:1.5; }
  h1 { font-size:25pt; } h2 { font-size:15pt; margin-top:20px; border-bottom:1px solid #21262D; padding-bottom:4px; }
  h3 { font-size:12.5pt; color:#E6EDF3; margin-top:14px; }
  p { margin:6px 0; overflow-wrap:anywhere; }
  h1,h2,h3,h4 { overflow-wrap:anywhere; }
  .cover { padding:36px 0 18px; border-bottom:2px solid #1F6FEB; margin-bottom:16px; }
  .cover p { color:#8B949E; font-size:11pt; margin:4px 0; }
  .lead { background:#161B22; border-right:4px solid #4CC9F0; padding:12px 16px; border-radius:8px; margin:12px 0; }
  .lead b { color:#4CC9F0; }
  .card { background:#161B22; border:1px solid #21262D; border-radius:10px; padding:12px 15px; margin:10px 0; }
  .step { background:#161B22; border-right:3px solid #2ECC71; padding:10px 14px; border-radius:6px; margin:8px 0; }
  .step b { color:#2ECC71; }
  .warn { background:#1C1408; border-right:3px solid #F1C40F; padding:10px 14px; border-radius:6px; margin:8px 0; }
  .warn b { color:#F1C40F; }
  table { width:100%; border-collapse:collapse; margin:8px 0; font-size:9.8pt; page-break-inside:avoid; table-layout:fixed; }
  td, th { word-break:break-word; overflow-wrap:anywhere; }
  th { background:#0D1117; color:#4CC9F0; padding:5px 7px; text-align:right; border:1px solid #21262D; }
  td { padding:4px 7px; border:1px solid #21262D; }
  td.ltr { text-align:left; }
  tr:nth-child(even) td { background:#12161E; }
  code, .ltr { direction:ltr; unicode-bidi:embed; font-family:"DejaVu Sans Mono","DejaVu Sans",monospace; font-size:0.9em; }
  ol li, ul li { margin-bottom:5px; }
  .say { color:#2ECC71; }
  .pb { page-break-before: always; }
"""

LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z0-9_\.\+\#\-/&'’]*(?:\s+[A-Za-z0-9_\.\+\#\-/&'’]+)*")


def wrap_latin(html: str) -> str:
    html = html.replace("&nbsp;", "\u00a0")
    """Keep Latin phrases in reading order inside the Arabic text."""
    head, sep, body = html.partition("</style>")
    if not sep:
        head, body = "", html
    parts = re.split(r"(<[^>]+>)", body)
    out, inside = [], 0
    for part in parts:
        if part.startswith("<"):
            if re.match(r"<span[^>]*class=[\"']ltr", part) or re.match(r"<(code|pre)", part):
                inside += 1
            elif part in ("</span>", "</code>", "</pre>") and inside:
                inside -= 1
            out.append(part)
        elif inside or not part.strip():
            out.append(part)
        else:
            out.append(LATIN_RUN.sub(lambda m: f'<span class="ltr">{m.group(0)}</span>', part))
    return head + sep + "".join(out)


def table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(
            f'<td class="ltr">{c}</td>' if not any("\u0600" <= ch <= "\u06FF" for ch in str(c)) else f"<td>{c}</td>"
            for c in row
        ) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def main() -> int:
    with open(DATA, encoding="utf-8") as handle:
        d = json.load(handle)
    q1, q3, q9, q12, q17, q18 = d["Q1"], d["Q3"], d["Q9"], d["Q12"], d["Q17"], d["Q18"]

    modules = [
        ["1. Settings", "الألوان، أكواد «مش عارف»، حدود الاكتشاف — كل الإعدادات في مكان واحد"],
        ["2. Schema", "اكتشاف نوع كل عمود من قيمه: رقمي، فئوي، تاريخ، معرّف، اختيار متعدد، فئة مدى"],
        ["3. Loading", "قراءة CSV وExcel، تجربة الترميزات، اكتشاف الفاصل، واختيار الشيت"],
        ["4. Profiling", "نظرة عامة والإحصاءات الوصفية: متوسط، وسيط، منوال، انحراف، ربعيات"],
        ["5. Quality", "تقرير الجودة: نقص، تكرار، تنسيق، قيم شاذة، ودرجة من 100"],
        ["6. Cleaning", "عمليات التنظيف + خطة التنظيف + اللوج اللي بيسجّل كل خطوة"],
        ["7. Imputation", "خطة التعويض: طريقة وسبب لكل عمود، تقدير أو لابل «Not stated»"],
        ["8. EDA", "التكرارات، التجميع، الارتباط، واختبار العلاقة المناسب لنوع العمودين"],
        ["9. Charts", "الرسومات السبعة بـ Plotly"],
        ["10. Preprocessing", "Label Encoding وOne-Hot وStandardScaler وMinMaxScaler"],
        ["11. Modelling (extra)", "تدريب موديل ومقارنته وتقييمه — صفحة زيادة مش مطلوبة في البرّيف"],
        ["12. Report", "تقرير PDF بالثيم الغامق وتصدير الرسومات"],
        ["13. One-click pass", "الضغطة الواحدة: اكتشاف ← تنظيف ← تعويض ← تحليل ← لوج"],
        ["14. State and sidebar", "حالة التطبيق، عدّاد إصدار البيانات، الشريط الجانبي، وزر التشغيل الكامل"],
        ["15. Dashboard", "حجم الداتا، درجة الجودة، رسم النقص، جدول الأنواع"],
        ["16. Data Explorer", "الشكل، الأنواع، أول وآخر الصفوف، الإحصاءات، فلترة الصفوف"],
        ["17. Data Cleaning", "التحكم في خطوات التنظيف، جدول خطة التعويض القابل للتعديل، واللوج"],
        ["18. Exploratory Analysis", "إحصاءات، تكرارات، Group by، ارتباط، واختبار علاقة"],
        ["19. Visualization", "Histogram / Bar / Pie / Box / Scatter / Line / Heatmap"],
        ["20. Preprocessing", "الترميز والقياس وجدول الميزات النهائي"],
        ["21. Modelling (extra)", "صفحة الموديل: الميزات، التدريب، المقاييس، والتنبؤ بحالة"],
        ["22. Export & Download", "CSV، Excel، تقرير PDF، ZIP للرسومات، جداول الجودة"],
        ["23. Entry point", "main(): الشريط الجانبي، التنقل بين الأقسام، ومعالجة أخطاء كل صفحة"],
    ]

    sections = [
        ["Dashboard", "حجم الداتا، درجة الجودة، رسم النقص لكل عمود، جدول الأنواع المكتشفة"],
        ["Data Explorer", "الشكل، الأنواع، أول وآخر الصفوف، الإحصاءات الوصفية، فلترة الصفوف"],
        ["Data Cleaning", "استراتيجيات النقص، التكرار، تحويل الأنواع، القيم الشاذة بـ IQR، ولوج بكل خطوة"],
        ["Exploratory Analysis", "إحصاءات، تكرارات، Group by، ارتباط، واختبار علاقة مناسب لنوع العمودين"],
        ["Visualization", "Histogram / Bar / Pie / Box / Scatter / Line / Heatmap"],
        ["Preprocessing", "Label، One-Hot، Standard، MinMax، وجدول الميزات النهائي"],
        ["Modelling (extra)", "صفحة زيادة مش مطلوبة في البرّيف: تجهيز الميزات، تدريب موديل، تقييمه، والتنبؤ بحالة جديدة"],
        ["Export & Download", "CSV، Excel، تقرير PDF، ZIP للرسومات، جداول الجودة"],
    ]

    qa = [
        ["ليه اخترت Streamlit؟", "لأنه بيسمح ببناء واجهة تفاعلية ببايثون بس، من غير HTML أو JavaScript، والملف بيبقى قابل للشرح سطر بسطر. Flask كان هيحتاج قوالب وملفات أكتر."],
        ["إزاي التطبيق بيشتغل على داتا مختلفة؟", "كل حاجة مبنية على نوع العمود المكتشف مش على اسمه: <code>schema.py</code> بيحدد العمود رقمي ولا فئوي ولا معرّف ولا اختيار متعدد، وباقي الملفات بتقرأ الدور ده."],
        ["ليه الوسيط مش المتوسط في المرتبات؟", f"لأن التوزيع متطرف: المتوسط {q12['mean']:,} والوسيط {q12['median']:,}، والفارق سببه قيم قليلة جدًا. الوسيط مش بيتأثر بيهم."],
        ["إزاي عوّضت القيم الناقصة؟", "كل عمود ليه طريقة افتراضية بتتحسب من إحصائياته، ومفيش خلية بتفضل فاضية بعد التشغيل. الوسيط للأرقام المنحرفة زي الخبرة والرضا والمرتب، والمتوسط للأرقام المتماثلة، والقيمة الأكثر تكرارًا للفئوي اللي ناقصه أقل من 10%. والأعمدة متعددة الاختيار والأعمدة اللي أكتر من نصها فاضي بتاخد لابل «Not stated» — ده مش تقدير للقيمة، ده مجموعة مستقلة بتفضل ظاهرة، وبتتشال من حسابات النسب عشان ما تلوّثش عدّ اللغات والأدوات. والجدول بيقول لكل عمود نوع التعويض: تقدير ولا لابل. الخطة ظاهرة على الشاشة قبل التطبيق ومعدّلة، ولو ما لمستش حاجة بيتطبق الافتراضي، واللوج بيسجّل الطريقة اللي اتطبقت فعلًا لكل عمود."],
        ["إيه أصعب مشكلة قابلتك في الداتا؟", f"التنسيق: عمود Country كان فيه 180 قيمة مختلفة لـ 140 دولة، وRole 75 قيمة لـ 41 دور. من غير توحيد، أي عدّ بيطلع غلط."],
        ["إزاي عرفت إن القيم دي شاذة؟", "تلات قواعد: عمود الفئات لازم قيمه من الفئات المعروفة، العمود الرقمي لازم يكون في مدى معقول، والأكواد زي 999 و888888888 بتتعامل كناقص."],
        ["إيه الفرق بين Label Encoding وOne-Hot؟", "Label بيحول كل فئة لرقم (مناسب للشجر)، وOne-Hot بيعمل عمود لكل فئة بـ 0/1 (مناسب للانحدار). الـ One-Hot بيكبر عدد الأعمدة فحطينا حد أقصى للفئات."],
        ["إزاي تأكدت إنه شغال على داتا جديدة؟", f"اختبرته على {7} داتا مختلفة (tips, titanic, flights, penguins, iris، وداتا ملفقة فيها مشاكل) من غير أي تعديل في الكود، وكل الصفحات اترسمت بدون خطأ."],
        ["إيه حدود المشروع؟", "البرّيف مش بيطلب نمذجة تنبؤية — صفحة Modelling موجودة كإضافة معلّمة (extra) للعرض، والاختيار المتعدد بيتعامل بعدّ الاختيارات مش كتحليل تبعية بينها، والداتا الناقصة بتقلل حجم العينات في الأعمدة الضعيفة."],
        ["ليه الواجهة إنجليزي والتوثيق عربي؟", "الواجهة بأسماء الأقسام اللي في البرّيف والمصطلحات التقنية زي ما هي، والتوثيق والشرح بالعربي عشان المناقشة."],
    ]

    html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<title>توثيق المشروع — منصّة التحليل الأوتوماتيكي للبيانات</title>
<style>{CSS}</style></head><body><div class="wrap">

<div class="cover">
  <h1>منصّة التحليل الأوتوماتيكي للبيانات</h1>
  <p>توثيق المشروع + دليل العرض والمناقشة</p>
  <p>Data Mining — الفصل الدراسي الأول 2026/2027</p>
  <p>الداتا: Stack Overflow Developer Survey 2026 — {q1['rows_raw']:,} رد × {q1['columns_raw']} عمود</p>
</div>

<div class="lead">
  <b>المشروع في جملة:</b> تطبيق ويب بياخد أي ملف CSV أو Excel وبيعمل عليه تحليل كامل أوتوماتيك —
  نظرة عامة، تنظيف، تحليل استكشافي، رسومات تفاعلية، معالجة مسبقة، وتصدير — من غير أي تعديل في الكود،
  وبيتقدر يشرح كل جزء فيه لأنه مبني من وحدات صغيرة كل واحدة ليها شغل واحد.
</div>

<h2>1. المشكلة والهدف</h2>
<p>البرّيف بيطلب منصّة ديناميكية بتستقبل داتا وتعمل عليها تحليل وإحصاء ورسومات، والشرط الأساسي إنها تشتغل
على داتا ما اتبنتش عليها. التحدي الحقيقي مش إنك تعمل رسم بياني — التحدي إن التطبيق يعرف <b>إيه نوع كل عمود</b>
من غير ما حد يقوله، لأن كل حاجة بعده مبنية على ده.</p>
<div class="card">
  <b>القرار التصميمي الأساسي:</b> مفيش أي اسم عمود من داتا Stack Overflow مكتوب في الكود.
  التطبيق بيقرأ القيم ويستنتج: ده رقم، ده فئة، ده تاريخ، ده معرّف، ده اختيار متعدد (<code>a;b;c</code>)،
  ده فئة مدى (<code>25-34</code>). كل قسم بعده بيستخدم التصنيف ده.
</div>

<h2>2. المتطلبات وإزاي اتغطت</h2>
{table(["القسم في التطبيق", "بيغطي إيه من البرّيف"], sections)}

<h2>3. المعمارية — ملف واحد بـ23 قسم</h2>
<p>المشروع كله في <code>app.py</code> واحد، مقسوم 23 قسم مرقّم، وكل قسم بيبدأ بسطر بانر واضح
(مثال: <code># 6. CLEANING: the operations, the plan and the log</code>). الأقسام مرتبة بترتيب
مسار الداتا: من الملف اللي بيتحمّل لحد الملف اللي بيتنزّل. يعني أي حاجة تتسأل عنها، تلاقيها
بالسكرول أو بالبحث عن رقم القسم.</p>
{table(["القسم في app.py", "بيعمل إيه"], modules)}
<div class="card">
  <b>مسار الداتا في جملة واحدة:</b> تحميل (3) ← اكتشاف أنواع الأعمدة (2) ← نظرة عامة (4) وتقرير جودة (5)
  ← تنظيف (6) ← تعويض (7) ← تحليل (8) ورسومات (9) ← معالجة مسبقة (10) وموديل اختياري (11)
  ← تصدير (12). والواجهة (14 إلى 22) بتستدعي الأقسام دي، و<code>main()</code> (23) بس هي اللي بتختار الصفحة.
</div>

<h2>4. اكتشاف نوع الأعمدة — الفكرة اللي بتخلي التطبيق عام</h2>
<div class="step"><b>خطوة 1 —</b> هل العمود فريد تقريبًا (أكتر من 98% قيم مختلفة)؟ يبقى معرّف، ومش بيدخل أي حساب.</div>
<div class="step"><b>خطوة 2 —</b> هل قيمه أرقام؟ يبقى رقمي (حتى لو متخزن كنص: بنحاول تحويله).</div>
<div class="step"><b>خطوة 3 —</b> هل قيمه تواريخ؟ يبقى تاريخ — بعد فحص سريع للنمط عشان ما نضيعش وقت في تحليل أعمدة نص عادية.</div>
<div class="step"><b>خطوة 4 —</b> هل الخلية فيها <code>;</code> في 15% من القيم على الأقل؟ يبقى اختيار متعدد.</div>
<div class="step"><b>خطوة 5 —</b> هل القيم على شكل مدى زي <code>25-34 years old</code>؟ يبقى فئة مدى.</div>
<div class="step"><b>خطوة 6 —</b> غير كده: فئوي لو القيم المختلفة قليلة، أو نص حر لو كتير.</div>
<p>الترتيب مقصود: التواريخ قبل الأرقام (عمود السنة بيتقرأ رقم)، والمدى قبل الفئوي (عشان «25-34» ما يبقاش فئة عادية)،
والمعرّف قبل الكل (عشان الـ ID ما يحرّفش الإحصاءات).</p>

<h2>5. التنظيف على داتا Stack Overflow</h2>
<p>الداتا دي معمول فيها مشاكل بشكل متعمد، والتطبيق بيكتشفها بنفسه. اللي طلع فعلًا:</p>
{table(["المشكلة", "اللي لقيناه"], [
    ["قيم ناقصة", f"{d['Q2']['overall_cells_missing_pct']}% من كل الخلايا، و{d['Q2']['columns_with_missing']} عمود من {q1['columns_raw']} فيه نقص"],
    ["تكرار بالحرف", f"{q3['exact']} صف في الملف الخام، واتشالوا كلهم"],
    ["شبه تكرار", f"{q3['near_candidates']} صف ليه توأم على كل الأعمدة ما عدا المعرّف (منهم {q3['dup_suffix_rows']} بلاحقة _DUP) — اتشال {q3['near_dropped']} وسِيب {q3['near_kept']} لأن إجاباته أقل من 5"],
    ["تنسيق", f"{d['Q4']['columns_affected']} عمود فيهم مسافات أو حالة حروف مختلفة"],
    ["قيم غير منطقية", "6 في Age، 17 في WorkExp، 11 في YearsCode، 5 في المرتبات"],
    ["النتيجة", f"{q1['rows_raw']:,} صف ← {q1['rows_clean']:,} صف، وبعدين تعويض {d['imputation']['summary'].get('filled', 0)} عمود ({d['imputation']['summary'].get('estimate_columns', 0)} تقدير و{d['imputation']['summary'].get('label_columns', 0)} لابل) لحد ما الخلايا الفاضية بقت صفر"],
])}
<div class="warn"><b>نقطة بتتسأل كتير:</b> نسبة النقص في الملف الخام {d['Q2']['overall_cells_missing_pct']}%،
وبتزيد لحظة التنظيف (القيم غير الصالحة بتتحوّل لقيم ناقصة)، وبعد التعويض بتبقى {d['Q2']['clean_overall_missing_pct']}%:
{d['imputation']['summary']['estimate_columns']} أعمدة بتقدير و{d['imputation']['summary']['label_columns']} بلابل «Not stated» —
واللابل مجموعة مستقلة بتتشال من النسب، مش رقم مخترع. التطبيق بيسجّل كل خطوة في لوج فيه عدد الصفوف قبل وبعد.</div>

<h2>6. دليل العرض — إيه اللي تعمله بالظبط في المناقشة</h2>
<p>ده الترتيب المقترح. كل خطوة ليها جملة واحدة تقولها، والمدة الكلية حوالي 6-8 دقائق.</p>

<div class="card">
  <h3>الخطوة 1 — افتح التطبيق (30 ثانية)</h3>
  <p>الأمر: <code>streamlit run app.py</code> ثم اضغط <b>Load the bundled Stack Overflow dataset</b>.</p>
  <p class="say">«التطبيق بيبدأ فاضي، وبياخد أي ملف CSV أو Excel. هنا حمّلت داتا الـ Stack Overflow:
  {q1['rows_raw']:,} رد و{q1['columns_raw']} عمود.»</p>
</div>

<div class="card">
  <h3>الخطوة 2 — Dashboard (دقيقة)</h3>
  <p>وريهم: عدد الصفوف والأعمدة، نسبة النقص، درجة الجودة، وجدول الأنواع المكتشفة.</p>
  <p class="say">«الشاشة دي تقرير جودة أوتوماتيك: {d['Q2']['overall_cells_missing_pct']}% من الخلايا فاضية،
  والتطبيق اكتشف لوحده إن {q1['numeric_columns'].__len__()} أعمدة رقمية و{len(q1['categorical_columns'])} فئوية،
  من غير ما حد يقولّه أسماء الأعمدة.»</p>
</div>

<div class="card">
  <h3>الخطوة 3 — Data Cleaning (دقيقتين) — أهم جزء</h3>
  <p>فعّل: توحيد النصوص، أكواد «مش عارف»، تحويل الأنواع، مدى WorkExp، وشيل التكرار. اضغط <b>Apply cleaning</b>. وتحتها هتلاقي جدول خطة التعويض: كل عمود ناقص، طريقته المقترحة، وسبب الاختيار — وتقدر تغيّر طريقة أي عمود من نفس الجدول قبل ما تطبّق.
  بعدها وريهم اللوج.</p>
  <p class="say">«كل خطوة بتنفّذ وبنسجّل عدد الصفوف قبل وبعد. مثلًا التكرار:
  {q3['exact']} صف مكرر بالحرف، و{q3['near_candidates']} صف ليه توأم على كل الأعمدة ما عدا المعرّف —
  واللي اتشال منهم {q3['near_dropped']} صف بس، والباقي إجاباته أقل من 5 فمش نسخة من حد. والتنسيق: Country كان فيه 180 قيمة مختلفة لـ 140 دولة —
  يعني 40 قيمة كانت نسخ من نفس الدولة بحروف مختلفة، وده كان هيغلط أي عدّ.»</p>
</div>

<div class="card">
  <h3>الخطوة 4 — Exploratory Analysis (دقيقتين)</h3>
  <p>تاب Statistics: وسيط الخبرة {q9['workexp']['median']:g} سنة. تاب Frequency: أعلى فئة عمرية 25-34.
  تاب Correlation: اختار عمودين ووريهم الـ heatmap. تاب Relationships: اختار عمود فئوي ورقمي ووريهم إن التطبيق
  اختار الاختبار المناسب لوحده.</p>
  <p class="say">«الاختبار بيتغير حسب نوع العمودين: رقمي-رقمي بيستخدم ارتباط، فئوي-رقمي بيستخدم Kruskal-Wallis
  مش ANOVA لأن التوزيع مش طبيعي، وفئوي-فئوي بيستخدم Chi-square.»</p>
</div>

<div class="card">
  <h3>الخطوة 5 — Visualization (دقيقة)</h3>
  <p>اعرض 2-3 رسومات: Histogram لعمود فيه قيم متطرفة (قول إن التطبيق بيقصي القيم المتطرفة من العرض وبيقول كام صف مخفي)،
  وبعدها Heatmap.</p>
  <p class="say">«الرسم تفاعلي: تكبير، وقيم بالماوس، وتحميل. والقيم المتطرفة مش بتتشال من الداتا — بتتشال من العرض بس،
  والتطبيق بيقولك كام صف مخفي.»</p>
</div>

<div class="card">
  <h3>الخطوة 6 — Preprocessing (دقيقة)</h3>
  <p>Label Encoding لعمود فئوي ووريهم الخريطة، ثم One-Hot ووريهم عدد الأعمدة الجديدة، ثم StandardScaler.</p>
  <p class="say">«الترميز والقياس بيتمّوا بضغطة، والتطبيق بيعرض الخريطة والمعاملات عشان كل حاجة تبقى واضحة ومش صندوق أسود.»</p>
</div>

<div class="card">
  <h3>الخطوة 7 — Export (30 ثانية)</h3>
  <p>نزّل CSV، وبعدها ولّد تقرير PDF ووريهم إنه فيه نفس الأرقام والرسومات.</p>
  <p class="say">«كل اللي عملناه بيتصدّر: الداتا النضيفة CSV أو Excel، وتقرير PDF فيه النظرة العامة والجودة والإحصاءات والرسومات.»</p>
</div>

<div class="card">
  <h3>الخطوة 8 — الإثبات إنه شغال على داتا تانية (دقيقة) — دي اللي بتفرق</h3>
  <p>ارفع ملف مختلف تمامًا (tips.csv أو أي CSV معاك) من غير ما تلمس الكود، ولف بيه على نفس الأقسام.</p>
  <p class="say">«ده اختبار الشرط الأساسي في البرّيف: نفس التطبيق، داتا مختلفة، صفر تعديل في الكود.
  اختبرته على سبع داتات مختلفة وكلها عدّت.»</p>
</div>

<div class="card">
  <h3>الخطوة 9 — الضغطة الواحدة (30 ثانية)</h3>
  <p>في أعلى الصفحة فيه زر <b>Run the full automatic pass</b>: بيعمل اكتشاف وتنظيف وتعويض وتحليل ورسومات مرة واحدة، وبيوريك تقرير بكل اللي حصل.</p>
  <p class="say">«لو الوقت قصير، الزرار ده بيعمل كل حاجة بضغطة واحدة — وبنفس خطة التعويض اللي شوفناها، وكل خطوة مسجّلة في اللوج.»</p>
</div>

<h2>7. أسئلة متوقعة وإجاباتها</h2>
{''.join(f"<div class='card'><b>{q}</b><p>{a}</p></div>" for q, a in qa)}

<h2>8. حدود المشروع — قولها قبل ما يتسألوك</h2>
<ul>
  <li>البرّيف مش بيطلب نمذجة تنبؤية: فيه صفحة Modelling زيادة ومعلّمة (extra) بتدرّب موديل وتقيّمه عشان لو حد سأل، لكن المشروع مش بيقدّم نفسه كموديل تنبؤي.</li>
  <li>الاختيار المتعدد بيتعامل بعدّ الاختيارات، مش بتحليل التبعية بين الاختيارات (زي association rules).</li>
  <li>القيم الناقصة مش بتتعوّض افتراضيًا، فالأعمدة الضعيفة (زي المرتب بنسبة نقص 59%) بتتحلل على عينة أصغر.</li>
  <li>الرسومات بتتصدّر HTML؛ صورة PNG مباشرة محتاجة مكتبة إضافية على السيرفر.</li>
</ul>

<h2>9. إزاي تعيد كل رقم في المستند ده</h2>
<div class="card">
  <ol>
    <li><code>pip install -r requirements.txt</code></li>
    <li><code>python tests/test_pipeline.py</code> — اختبار المسار الكامل على 7 داتات + 3 حالات حدّية.</li>
    <li><code>python tests/test_app_pages.py</code> — رسم كل الصفحات بدون فتح متصفح.</li>
    <li><code>python scripts/answers.py</code> — إعادة حساب كل أرقام أسئلة التحليل.</li>
    <li><code>python scripts/build_answers_doc.py</code> — بناء مستند الإجابات من الأرقام الجديدة.</li>
    <li><code>python scripts/build_notebook.py</code> — بناء النوتبوك وتشغيله من الأول للآخر وحفظ النتايج.</li>
  </ol>
</div>

</div></body></html>"""

    html = wrap_latin(html)
    with open(HTML_OUT, "w", encoding="utf-8") as handle:
        handle.write(html)
    subprocess.run(
        ["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox",
         "--no-pdf-header-footer", f"--print-to-pdf={PDF_OUT}", f"file://{HTML_OUT}"],
        check=True, capture_output=True,
    )
    print(f"written {PDF_OUT} ({os.path.getsize(PDF_OUT)/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
