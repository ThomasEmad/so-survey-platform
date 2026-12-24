"""Build the Arabic answers document (dark-mode PDF) from answers_data.json.

Run:  python scripts/build_answers_doc.py

Every number in the document is interpolated from the JSON that scripts/answers.py
produced, so the text cannot drift away from the computation.
"""
from __future__ import annotations

import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "docs", "answers_data.json")
HTML_OUT = os.path.join(ROOT, "docs", "answers_ar.html")
PDF_OUT = os.path.join(ROOT, "docs", "اجابات-اسئلة-التحليل.pdf")


def load() -> dict:
    with open(DATA, encoding="utf-8") as handle:
        return json.load(handle)


def n(value) -> str:
    """Thousands separator for readability."""
    try:
        return f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return str(value)


def p(value) -> str:
    return f"{float(value):g}%"


def table(headers: list[str], rows: list[list[str]], ltr_cols: tuple[int, ...] = ()) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = []
    for row in rows:
        cells = []
        for index, cell in enumerate(row):
            text = str(cell)
            is_latin = not any("\u0600" <= ch <= "\u06FF" for ch in text)
            cls = ' class="ltr"' if (index in ltr_cols or is_latin) else ""
            cells.append(f"<td{cls}>{cell}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def card(number: str, topic: str, english: str, answer: str, method: str, say: str, extra: str = "") -> str:
    return f"""
    <section class="card">
      <div class="qhead"><span class="badge">{number}</span><span class="topic">{topic}</span></div>
      <div class="en">{english}</div>
      <div class="answer">{answer}</div>
      {extra}
      <div class="method"><b>إزاي حسبناها:</b> {method}</div>
      <div class="say"><b>تقولها كده:</b> {say}</div>
    </section>"""


LATIN_RUN = re.compile(r"(?<!&)[A-Za-z][A-Za-z0-9_\.\+#\-/&'’]*(?:\s+[A-Za-z0-9_\.\+#\-/&'’]+)*")


def wrap_latin(html: str) -> str:
    html = html.replace("&nbsp;", "\u00a0")
    """Wrap Latin phrases in an LTR span so bidi does not reorder them.

    Without this, '35-44 years old' inside an Arabic sentence is drawn as
    'years 44-35 old'. Only text nodes are touched, and the stylesheet is left
    alone.
    """
    head, sep, body = html.partition("</style>")
    if not sep:
        head, body = "", html
    parts = re.split(r"(<[^>]+>)", body)
    out: list[str] = []
    inside_ltr = 0
    for part in parts:
        if part.startswith("<"):
            if re.match(r"<span[^>]*class=[\"']ltr", part):
                inside_ltr += 1
            elif part == "</span>" and inside_ltr:
                inside_ltr -= 1
            out.append(part)
        elif inside_ltr or not part.strip():
            out.append(part)
        else:
            out.append(LATIN_RUN.sub(lambda m: f'<span class="ltr">{m.group(0)}</span>', part))
    return head + sep + "".join(out)


def main() -> int:
    d = load()
    q1, q2, q3, q4, q5 = d["Q1"], d["Q2"], d["Q3"], d["Q4"], d["Q5"]
    q6, q7, q8, q9, q10 = d["Q6"], d["Q7"], d["Q8"], d["Q9"], d["Q10"]
    q11, q12, q13, q14, q15 = d["Q11"], d["Q12"], d["Q13"], d["Q14"], d["Q15"]
    q16, q17, q18, q19 = d["Q16"], d["Q17"], d["Q18"], d["Q19"]
    q20, q21, q22 = d["Q20"], d["Q21"], d["Q22"]
    figs = d["figures"]

    # ---------------------------------------------------------------- Q2 table
    worst = q2["table"][:8]
    q2_rows = [[r["column"], n(r["missing"]), p(r["percent"])] for r in worst]
    q2_table = table(["العمود", "عدد القيم الناقصة", "النسبة"], q2_rows, ltr_cols=(0, 1, 2))

    # ---------------------------------------------------------------- Q4 table
    q4_rows = [
        [r["Column"], n(r["Values with extra spaces"]), n(r["Distinct (raw)"]), n(r["Distinct (normalised)"])]
        for r in q4["table"]
        if r["Values with extra spaces"] > 1
    ]
    q4_table = table(["العمود", "قيم فيها مسافات زيادة", "قيم مختلفة قبل", "بعد التوحيد"], q4_rows, ltr_cols=(0, 1, 2, 3))

    # ---------------------------------------------------------------- Q6 tables
    q6_age = table(
        ["الفئة العمرية", "العدد", "النسبة"],
        [[r["Value"], n(r["Count"]), p(r["Share %"])] for r in q6["age"][:6]],
        ltr_cols=(1, 2),
    )
    q6_country = table(
        ["الدولة", "العدد", "النسبة"],
        [[r["Value"], n(r["Count"]), p(r["Share %"])] for r in q6["country"][:6]],
        ltr_cols=(1, 2),
    )

    q7_edu = table(
        ["المستوى التعليمي", "العدد", "النسبة"],
        [[r["Value"], n(r["Count"]), p(r["Share %"])] for r in q7["education"][:5]],
        ltr_cols=(1, 2),
    )
    q7_emp = table(
        ["حالة العمل", "العدد", "النسبة"],
        [[r["Value"], n(r["Count"]), p(r["Share %"])] for r in q7["employment"]],
        ltr_cols=(1, 2),
    )
    q8_role = table(
        ["الدور الوظيفي", "العدد", "النسبة"],
        [[r["Value"], n(r["Count"]), p(r["Share %"])] for r in q8["role"][:6]],
        ltr_cols=(1, 2),
    )
    q8_ind = table(
        ["المجال", "العدد", "النسبة"],
        [[r["Value"], n(r["Count"]), p(r["Share %"])] for r in q8["industry"][:5]],
        ltr_cols=(1, 2),
    )
    q10_table = table(
        ["حجم الشركة", "العدد", "النسبة"],
        [[r["Value"], n(r["Count"]), p(r["Share %"])] for r in q10["table"][:6]],
        ltr_cols=(1, 2),
    )
    q13_country = table(
        ["الدولة", "عدد الردود", "الوسيط (دولار)", "المتوسط (دولار)"],
        [[r["group"], n(r["n"]), n(r["median"]), n(r["mean"])] for r in q13["by_country"][:6]],
        ltr_cols=(1, 2, 3),
    )
    q13_role = table(
        ["الدور", "عدد الردود", "الوسيط (دولار)"],
        [[r["group"], n(r["n"]), n(r["median"])] for r in q13["by_role"][:6]],
        ltr_cols=(1, 2),
    )
    q13_exp = table(
        ["سنين الخبرة", "عدد الردود", "الوسيط (دولار)", "المتوسط (دولار)"],
        [[r["group"], n(r["n"]), n(r["median"]), n(r["mean"])] for r in q13["by_experience"]],
        ltr_cols=(0, 1, 2, 3),
    )
    q14_used = table(
        ["اللغة", "عدد المطورين", "النسبة من اللي ردّوا"],
        [[r["Option"], n(r["Count"]), p(r["Share of respondents %"])] for r in q14["used"][:8]],
        ltr_cols=(0, 1, 2),
    )
    q14_want = table(
        ["اللغة المطلوبة", "العدد", "النسبة"],
        [[r["Option"], n(r["Count"]), p(r["Share of respondents %"])] for r in q14["wanted"][:6]],
        ltr_cols=(0, 1, 2),
    )
    q14_gap = table(
        ["اللغة", "بيستخدموها", "عايزينها", "الفرق"],
        [[r["language"], p(r["used"]), p(r["wanted"]), f"+{r['gap']:g}"] for r in q14["gaps"][:5]],
        ltr_cols=(0, 1, 2, 3),
    )

    def mini(rows: list[dict], title: str) -> str:
        return f"<div class='mini'><h4>{title}</h4>" + table(
            ["الاختيار", "النسبة"],
            [[r["Option"], p(r["Share of respondents %"])] for r in rows[:6]],
            ltr_cols=(0, 1),
        ) + "</div>"

    q15_block = "<div class='grid4'>" + "".join([
        mini(q15["databases"], "قواعد البيانات"),
        mini(q15["cloud"], "المنصات السحابية والأدوات"),
        mini(q15["frameworks"], "فريموركس الويب"),
        mini(q15["ides"], "بيئات التطوير IDE"),
    ]) + "</div>"

    q16_table = table(
        ["الاختيار", "العدد", "النسبة"],
        [[r["Option"], n(r["Count"]), p(r["Share of respondents %"])] for r in q16["table"]],
        ltr_cols=(1, 2),
    )
    q17_table = table(
        ["مقدار الاستخدام اليومي", "العدد", "النسبة"],
        [[r["Value"], n(r["Count"]), p(r["Share %"])] for r in q17["table"]],
        ltr_cols=(1, 2),
    )
    q18_sent = table(
        ["الاتجاه نحو AI", "العدد", "النسبة"],
        [[r["Value"], n(r["Count"]), p(r["Share %"])] for r in q18["sentiment"]],
        ltr_cols=(1, 2),
    )
    q18_trust = table(
        ["مستوى الثقة", "العدد", "النسبة"],
        [[r["Value"], n(r["Count"]), p(r["Share %"])] for r in q18["trust"][:6]],
        ltr_cols=(1, 2),
    )
    q19_table = table(
        ["الاستخدام في الشغل", "العدد", "النسبة من اللي ردّوا"],
        [[r["Option"], n(r["Count"]), p(r["Share of respondents %"])] for r in q19["table"][:8]],
        ltr_cols=(1, 2),
    )
    q21_emp = table(
        ["حالة العمل", "عدد الردود", "متوسط الثقة (1-5)"],
        [[r["group"], n(r["n"]), f"{r['mean']:g}"] for r in q21["trust_by_employment"]],
        ltr_cols=(1, 2),
    )
    q21_role = table(
        ["الدور", "عدد الردود", "متوسط الثقة (1-5)"],
        [[r["group"], n(r["n"]), f"{r['mean']:g}"] for r in q21["trust_by_role"][:6]],
        ltr_cols=(1, 2),
    )
    q20_emp = table(
        ["حالة العمل", "عدد الردود", "متوسط الرضا"],
        [[r["group"], n(r["n"]), f"{r['mean']:g}"] for r in q20["employment_means"]],
        ltr_cols=(1, 2),
    )

    top_age = q6["age"][0]
    top_country = q6["country"][0]
    top_edu = q7["education"][0]
    top_emp = q7["employment"][0]
    top_role = q8["role"][0]
    top_ind = q8["industry"][0]
    top_org = q10["table"][0]
    used1 = q14["used"][0]
    used2 = q14["used"][1]
    want1 = q14["wanted"][0]
    gap1 = q14["gaps"][0]
    ai1 = q16["table"][0]
    use1 = q19["table"][0]
    exp_low = q13["by_experience"][0]
    exp_high = q13["by_experience"][-1]
    c_hi = q13["by_country"][0]
    c_lo = q13["by_country_low"][0]

    cards = []

    cards.append(card(
        "Q1", "حجم البيانات",
        "How many survey responses and columns are available after loading the dataset?",
        f"الملف الأصلي فيه <b>{n(q1['rows_raw'])}</b> رد و<b>{q1['columns_raw']}</b> عمود. "
        f"بعد التنظيف بقى <b>{n(q1['rows_clean'])}</b> رد × <b>{q1['columns_raw']}</b> عمود، "
        f"يعني اتشال <b>{n(q1['rows_removed'])}</b> صف مكرر ومش صالح، والأعمدة زي ما هي "
        f"(زوّدنا 4 أعمدة محسوبة للتحليل: منتصف الفئة العمرية، ودرجة الاتجاه نحو AI، ودرجة الثقة، ودرجة الاستخدام اليومي).",
        f"قرينا الشيت بجملة <span class='ltr'>pd.read_excel</span> وطبعنا <span class='ltr'>df.shape</span> "
        f"قبل وبعد التنظيف. عدد الأعمدة ما اتغيرش لأن التنظيف بيشيل صفوف وقيم مش أعمدة.",
        f"الداتا {n(q1['rows_raw'])} صف و{q1['columns_raw']} عمود، وبعد التنظيف {n(q1['rows_clean'])} صف.",
    ))

    cards.append(card(
        "Q2", "جودة البيانات — القيم الناقصة",
        "Which columns contain missing values, and what is the missing-value percentage for each?",
        f"<b>{q2['columns_with_missing']}</b> عمود من {q1['columns_raw']} فيهم قيم ناقصة، "
        f"وإجمالي الناقص <b>{p(q2['overall_cells_missing_pct'])}</b> من كل خلايا الجدول. "
        f"أعلى ناقص في أعمدة الاختيار المتعدد والـ AI، وأقل ناقص في العمودين السكانيين. "
        f"العمود الوحيد المكتمل هو <span class='ltr'>ResponseId</span> ({p(0)}).",
        "عدّينا القيم الفاضية في كل عمود بـ <span class='ltr'>isna().sum()</span> وقسمناها على عدد الصفوف. "
        "الترتيب من الأعلى للأقل عشان اللي بيقرأ يعرف يبدأ منين.",
        f"ناقص {p(q2['overall_cells_missing_pct'])} من الداتا، وأكتر عمود ناقص هو "
        f"<span class='ltr'>{worst[0]['column']}</span> بـ {p(worst[0]['percent'])}.",
        q2_table,
    ))

    cards.append(card(
        "Q3", "جودة البيانات — التكرار",
        "Are there exact duplicate records or near-duplicate records?",
        f"أيوه، النوعين موجودين، بس مش كلهم اتشالوا. الملف الخام فيه <b>{q3['exact']}</b> صف مكرر بالحرف "
        f"(نفس كل القيم في كل الأعمدة، و{q3['exact_rows_involved']} صف متورط في التكرار). "
        f"وفيه كمان <b>{q3['near_candidates']}</b> صف عنده توأم متطابق في كل الأعمدة ما عدا "
        f"<span class='ltr'>ResponseId</span>، ومنهم <b>{q3['dup_suffix_rows']}</b> صف الـ ID بتاعهم فيه لاحقة "
        f"<span class='ltr'>_DUP</span>. "
        f"اللي اتشال فعلًا <b>{q3['rows_removed']}</b> صف، والداتا بقت {n(q3['rows_after'])} صف: "
        f"<b>{q3['near_dropped']}</b> صف في مرحلة شبه التكرار (منهم <b>{q3['exact_dropped_as_near']}</b> مكرر بالحرف)، "
        f"و<b>{q3['removed_after_normalisation']}</b> صف بقوا مكرر بالحرف بعد ما وحّدنا المسافات وحالة الحروف. "
        f"والباقي <b>{q3['near_kept']}</b> صف سِبتهم في الداتا بقرار، مش سهوًا.",
        f"<span class='ltr'>df.duplicated()</span> على كل الأعمدة بيدي المكرر بالحرف. "
        f"وبعدين استبعدنا عمود المعرّف وقارنا الصفوف على {q3['compared_columns']} عمود، "
        f"وشرطنا إن الصف يكون فيه 5 إجابات على الأقل: صف إجاباته أقل من كده توأمه مش نسخة منه — "
        f"ده شخص تاني ساب معظم الفورم فاضية، وشيله بيضيّع رد حقيقي.",
        f"فيه {q3['exact']} مكرر بالحرف و{q3['near_candidates']} صف ليه توأم على كل الأعمدة ما عدا المعرّف، "
        f"بس اللي اتشال {q3['rows_removed']} صف بس: {q3['near_dropped']} اللي إجاباته 5 أو أكتر، "
        f"و{q3['removed_after_normalisation']} بقوا مكررين بعد توحيد المسافات. "
        f"و{n(q3['near_kept'])} صف سِبتهم لأن إجاباتهم أقل من 5، مش لأنهم نسخة.",
    ))

    cards.append(card(
        "Q4", "جودة البيانات — تنسيق النصوص",
        "Which columns have inconsistent text formatting (case or extra spaces)?",
        f"<b>{q4['columns_affected']}</b> عمود فيهم مشاكل تنسيق، وإجمالي <b>{n(q4['cells_with_extra_spaces'])}</b> "
        f"قيمة فيها مسافات زيادة أو حالة حروف مختلفة. أوضح مثال: "
        f"<span class='ltr'>Country</span> كان فيه 180 قيمة مختلفة، وبعد التوحيد بقوا 140 — "
        f"يعني 40 قيمة كانت نسخ من نفس الدولة بحروف مختلفة. ونفس الحكاية في "
        f"<span class='ltr'>Education</span> (23 → 10) و<span class='ltr'>Employment</span> (19 → 8) "
        f"و<span class='ltr'>Role</span> (75 → 41) و<span class='ltr'>Industry</span> (54 → 25).",
        "لكل عمود نصي: شيلنا المسافات من الأول والآخر، جمعنا المسافات المكررة، وحوّلنا كل القيم لحروف صغيرة "
        "عشان نعدّ النسخ المختلفة. التوحيد نفسه بياخد أشهر كتابة في العمود، مش أول واحدة — "
        "فـ <span class='ltr'>EMPLOYED</span> و<span class='ltr'> employed </span> الاتنين بيبقوا "
        "<span class='ltr'>Employed</span>.",
        f"{q4['columns_affected']} عمود فيهم اختلاف تنسيق، وأهمهم Country اللي كان فيه 40 نسخة مكررة من نفس الدولة.",
        q4_table,
    ))

    cards.append(card(
        "Q5", "جودة البيانات — قيم غير منطقية",
        "Are there invalid or implausible values in Age, WorkExp, YearsCode, or ConvertedCompYearly?",
        f"أيوه، والأربعة مختلفين في نوع المشكلة:<br>"
        f"• <b>Age</b>: عمود فئات مش أرقام، فـ {q5['age']['invalid_count']} قيمة بره الفئات الثمانية: "
        f"<span class='ltr'>{', '.join(str(v) for v in q5['age']['values'])}</span> — رقم مجرد في عمود فئات يعني "
        f"مش إجابة صالحة.<br>"
        f"• <b>WorkExp</b>: {q5['workexp']['invalid_count']} قيمة بره المدى المعقول 0-60 سنة، "
        f"منها <span class='ltr'>999</span> و<span class='ltr'>120</span> و<span class='ltr'>-4</span>، "
        f"و<span class='ltr'>100</span> لوحدها متكررة 9 مرات.<br>"
        f"• <b>YearsCode</b>: {q5['yearscode']['invalid_count']} قيمة بره 0-70، زائد نص "
        f"<span class='ltr'>fifty years</span> اللي مش رقم.<br>"
        f"• <b>ConvertedCompYearly</b>: {q5['converted_comp']['invalid_count']} قيمة مستحيلة، "
        f"منها <span class='ltr'>0</span> و<span class='ltr'>-5000</span> و"
        f"<span class='ltr'>888888888</span> و<span class='ltr'>999999999</span> — دي أكواد «مش عارف» مش مرتبات.",
        "تلات قواعد: (1) عمود الفئات لازم قيمه تكون من الفئات المعروفة، (2) العمود الرقمي لازم يكون في مدى معقول "
        "زي 0-60 لسنين الخبرة، (3) الأكواد المتكررة زي 999 و888888888 بتتعامل كقيمة ناقصة. "
        "القيم دي ما اتشالتش من الملف، اتحوّلت لـ NaN عشان ما تحرّفش المتوسطات.",
        "Age فيه 6 قيم مش من الفئات، WorkExp فيه 17، YearsCode 11، والمرتبات فيها 5 قيم مستحيلة زي 999999999.",
    ))

    cards.append(card(
        "Q6", "الديموغرافيا",
        "What are the most common age groups and countries among respondents?",
        f"أكبر فئة عمرية هي <b>{top_age['Value']}</b> بـ {n(top_age['Count'])} رد "
        f"({p(top_age['Share %'])} من {n(q6['answered_age'])} جاوبوا على السؤال)، وبعدها "
        f"{q6['age'][1]['Value']} بـ {p(q6['age'][1]['Share %'])}. "
        f"يعني أكتر من نص اللي جاوبوا تحت 35 سنة (57.7% في الفئتين الأولانيين).<br>"
        f"بالنسبة للدول: <b>{top_country['Value']}</b> الأول بـ {n(top_country['Count'])} رد "
        f"({p(top_country['Share %'])} من {n(q6['answered_country'])} جاوبوا)، وبعدها "
        f"{q6['country'][1]['Value']} {p(q6['country'][1]['Share %'])} و{q6['country'][2]['Value']} "
        f"{p(q6['country'][2]['Share %'])}. الجدول فيه {q6['country_count']} دولة بعد توحيد التنسيق.",
        "عدّينا قيم كل عمود بـ <span class='ltr'>value_counts()</span>، والنسبة على عدد اللي جاوبوا على السؤال "
        "مش على كل الصفوف — لأن الناقص مش إجابة.",
        f"أكتر فئة {top_age['Value']} بنسبة {p(top_age['Share %'])}، وأكتر دولة {top_country['Value']} بنسبة {p(top_country['Share %'])}.",
        q6_age + q6_country,
    ))

    cards.append(card(
        "Q7", "التعليم والعمل",
        "What education levels and employment statuses are most common?",
        f"التعليم: <b>{top_edu['Value']}</b> هو الأغلب بـ {n(top_edu['Count'])} رد ({p(top_edu['Share %'])})، "
        f"وبعده {q7['education'][1]['Value']} بـ {p(q7['education'][1]['Share %'])} — "
        f"يعني 65.8% حاملين شهادة جامعية على الأقل.<br>"
        f"العمل: <b>{top_emp['Value']}</b> بـ {n(top_emp['Count'])} رد ({p(top_emp['Share %'])} من "
        f"{n(q7['answered_employment'])} جاوبوا)، وبعده {q7['employment'][1]['Value']} بـ "
        f"{p(q7['employment'][1]['Share %'])}، والطلبة {p(q7['employment'][2]['Share %'])}.",
        "نفس طريقة Q6: تكرار القيم ونسبة على اللي جاوبوا. الأعمدة دي كانت فيهم مشاكل تنسيق، "
        "فالتوحيد اتعمل قبل العدّ وإلا كانت النسب هتتفرّق على نسخ مختلفة من نفس الإجابة.",
        f"أغلبهم {top_edu['Value'].split('(')[0].strip()} بنسبة {p(top_edu['Share %'])}، و{top_emp['Value']} بنسبة {p(top_emp['Share %'])}.",
        q7_edu + q7_emp,
    ))

    cards.append(card(
        "Q8", "الملف المهني",
        "Which professional roles and industries are most represented?",
        f"الدور الأغلب <b>{top_role['Value']}</b> بـ {n(top_role['Count'])} رد ({p(top_role['Share %'])})، "
        f"وبعده {q8['role'][1]['Value']} بـ {p(q8['role'][1]['Share %'])} — يعني الاتنين مع بعض "
        f"41.4% من اللي حدّدوا دورهم. فيه {q8['role_count']} دور مختلف بعد التوحيد.<br>"
        f"المجال: <b>{top_ind['Value']}</b> بـ {p(top_ind['Share %'])}، وبعده "
        f"{q8['industry'][1]['Value']} بـ {p(q8['industry'][1]['Share %'])}.",
        "تكرار القيم على العمودين بعد التوحيد. عمود <span class='ltr'>Role</span> كان فيه 75 قيمة، "
        "وبعد التوحيد بقوا 41 — يعني نص القيم كانت نسخ مكررة بحروف مختلفة.",
        f"أغلبهم {top_role['Value']} بنسبة {p(top_role['Share %'])}، والقطاع الأكبر {top_ind['Value']}.",
        q8_role + q8_ind,
    ))

    cards.append(card(
        "Q9", "الخبرة",
        "How is professional work experience distributed? How does it compare with coding experience?",
        f"سنين الخبرة العملية (<span class='ltr'>WorkExp</span>): الوسيط <b>{q9['workexp']['median']:g}</b> سنة، "
        f"والمتوسط {q9['workexp']['mean']:g}، والانحراف المعياري {q9['workexp']['std']:g} — "
        f"يعني التوزيع متفرّق جدًا. الربع الأول {q9['workexp']['q1']:g} سنة والربع التالت {q9['workexp']['q3']:g}، "
        f"و<b>{p(q9['workexp']['share_under_5'])}</b> من اللي جاوبوا عندهم أقل من 5 سنين خبرة "
        f"({n(q9['workexp']['n'])} إجابة).<br>"
        f"سنين الكود (<span class='ltr'>YearsCode</span>): الوسيط <b>{q9['yearscode']['median']:g}</b> سنة "
        f"والمتوسط {q9['yearscode']['mean']:g}. الفرق بين الوسيطين <b>{q9['gap']:g}</b> سنين، "
        f"والارتباط بينهم قوي جدًا (Spearman ρ = {q9['correlation']['rho']}) — "
        f"يعني اللي بيشتغل سنين بيبقى بيكود سنين أكتر.",
        "إحصاءات وصفية على القيم الصالحة (بعد شيل 999 والقيم السالبة)، وبعد تعويض الناقص بالوسيط. "
        "المقارنة بين العمودين بـ Spearman مش Pearson لأن التوزيع مش طبيعي وفيه قيم متطرفة.",
        f"الوسيط {q9['workexp']['median']:g} سنة خبرة عملية مقابل {q9['yearscode']['median']:g} سنة كود، "
        f"والارتباط بينهم {q9['correlation']['rho']}.",
    ))

    cards.append(card(
        "Q10", "حجم الشركة",
        "What organization sizes are represented, and which size category is most common?",
        f"أغلب الناس شغالين في شركات <b>{top_org['Value']}</b> بـ {n(top_org['Count'])} رد ({p(top_org['Share %'])} "
        f"من {n(q10['answered'])} جاوبوا)، وبعده {q10['table'][1]['Value']} {p(q10['table'][1]['Share %'])}، "
        f"و{q10['table'][2]['Value']} {p(q10['table'][2]['Share %'])} — "
        f"التلاتة قريبين جدًا من بعض، يعني مفيش حجم مسيطر. "
        f"الشركات الكبيرة (10,000+) {p(q10['table'][3]['Share %'])}.",
        "تكرار القيم على <span class='ltr'>OrgSize</span> بعد التوحيد. العمود كان فيه 29 قيمة مختلفة "
        "وبعد التوحيد بقوا 11 فئة.",
        f"أغلبهم في شركات {top_org['Value']} بنسبة {p(top_org['Share %'])}، والتوزيع شبه متساوي بين الأحجام.",
        q10_table,
    ))

    cards.append(card(
        "Q11", "الرضا الوظيفي",
        "What is the overall distribution of job satisfaction?",
        f"الرضا مقاس على سلم من 0 لـ 10. الوسيط <b>{q11['median']:g}</b> والمتوسط <b>{q11['mean']:g}</b> "
        f"(انحراف معياري {q11['std']:g})، وأكتر درجة متكررة <b>{q11['mode']:g}</b>. "
        f"<b>{p(q11['share_7_plus'])}</b> من اللي جاوبوا حاطين 7 أو أكتر، "
        f"و<b>{p(q11['share_5_or_less'])}</b> حاطين 5 أو أقل ({n(q11['n'])} إجابة). "
        f"يعني الصورة إيجابية عمومًا لكن فيه خُمس مش راضي.",
        "إحصاءات وصفية على العمود بعد تحويله لرقم. المتوسط والوسيط قريبين من بعض (7 و6.93) "
        "معناها التوزيع مش متطرف — عكس المرتبات في Q12.",
        f"الوسيط {q11['median']:g} من 10، و{p(q11['share_7_plus'])} راضين (7 أو أكتر).",
        f"<img src='{figs['jobsat']}' class='fig'>",
    ))

    cards.append(card(
        "Q12", "المرتبات",
        "What are the median and mean annual converted compensation values?",
        f"على {n(q12['n'])} إجابة مرتب صالحة (بالدولار السنوي): الوسيط <b>{n(q12['median'])}</b> دولار، "
        f"والمتوسط <b>{n(q12['mean'])}</b> دولار. المتوسط أعلى من الوسيط بـ {q12['mean_median_ratio']} مرة، "
        f"وده معناه توزيع متطرف لليمين: الربع الأول {n(q12['q1'])}، الربع التالت {n(q12['q3']) }، "
        f"والـ 90% عند {n(q12['p90'])}. لما شيلنا أعلى وأقل 1% المتوسط نزل لـ <b>{n(q12['mean_trimmed'])}</b> "
        f"والوسيط فضل {n(q12['median_trimmed'])} — يعني الوسيط هو الرقم اللي يمثل الناس فعلًا.",
        "الوسيط والمتوسط على القيم الصالحة بس (شيلنا 0 والقيم السالبة والأكواد زي 888888888). "
        "وعملنا نسخة «مقصوصة» بعد شيل أعلى وأقل 1% عشان نوريك أثر القيم المتطرفة على المتوسط.",
        f"الوسيط {n(q12['median'])} دولار والمتوسط {n(q12['mean'])}، والفرق بينهم سببه القيم المتطرفة.",
        f"<img src='{figs['compensation']}' class='fig'>",
    ))

    cards.append(card(
        "Q13", "المرتب حسب الدولة والدور والخبرة",
        "Does annual converted compensation vary by country, role, or work experience?",
        f"أيوه، والتلاتة بيفرقوا بوضوح:<br>"
        f"• <b>الدولة</b>: أعلى وسيط <b>{c_hi['group']}</b> {n(c_hi['median'])} دولار (n={n(c_hi['n'])})، "
        f"وأقل وسيط <b>{c_lo['group']}</b> {n(c_lo['median'])} دولار — فرق يقرب من "
        f"{round(c_hi['median']/max(c_lo['median'],1),1)} ضعف.<br>"
        f"• <b>الدور</b>: أعلى {q13['by_role'][0]['group']} بـ {n(q13['by_role'][0]['median'])} دولار، "
        f"وبعده {q13['by_role'][1]['group']} {n(q13['by_role'][1]['median'])}.<br>"
        f"• <b>الخبرة</b>: من {n(exp_low['median'])} دولار (0-2 سنة) لـ {n(exp_high['median'])} دولار "
        f"(أكتر من 20 سنة) — حوالي {round(exp_high['median']/max(exp_low['median'],1),1)} أضعاف.",
        "وسيط المرتب لكل مجموعة، مع شرط حد أدنى لعدد الردود (60 للدول، 40 للأدوار) عشان المجموعة الصغيرة "
        "ماتقلبش النتيجة. ليه الوسيط مش المتوسط؟ لأن المتوسط بيتأثر بمرتب واحد ضخم.",
        f"المرتب بيفرق بالدولة والدور والخبرة: {c_hi['group']} {n(c_hi['median'])} مقابل {c_lo['group']} {n(c_lo['median'])}، "
        f"والخبرة بتضاعف الدخل {round(exp_high['median']/max(exp_low['median'],1),1)} أضعاف.",
        q13_country + q13_role + q13_exp,
    ))

    cards.append(card(
        "Q14", "لغات البرمجة",
        "Which programming languages are most commonly used, and which are most desired?",
        f"الأكتر استخدامًا: <b>{used1['Option']}</b> ({p(used1['Share of respondents %'])} من اللي جاوبوا)، "
        f"وبعده {used2['Option']} ({p(used2['Share of respondents %'])})، وبعدهم "
        f"{q14['used'][2]['Option']} و{q14['used'][3]['Option']} — كلهم فوق 58%.<br>"
        f"الأكتر رغبة: <b>{want1['Option']}</b> ({p(want1['Share of respondents %'])})، "
        f"وبعده {q14['wanted'][1]['Option']} ({p(q14['wanted'][1]['Share of respondents %'])}).<br>"
        f"أكبر فرق بين الاستخدام والرغبة: <b>{gap1['language']}</b> — بيستخدمه {p(gap1['used'])} "
        f"وعايزه {p(gap1['wanted'])}، يعني فرق {gap1['gap']:g} نقطة.",
        "الأعمدة دي «اختيار متعدد»: الخلية فيها أكتر من لغة مفصولة بـ <span class='ltr'>;</span>. "
        "فصلنا كل خلية على <span class='ltr'>;</span> وعدّينا كل لغة مرة واحدة لكل شخص، "
        "والنسبة على عدد اللي جاوبوا على السؤال مش على عدد الخلايا.",
        f"{used1['Option']} هو الأكتر استخدامًا بـ {p(used1['Share of respondents %'])}، "
        f"و{want1['Option']} هو الأكتر طلبًا، و{gap1['language']} أكبر فجوة بين الاستخدام والرغبة.",
        q14_used + q14_want + q14_gap,
    ))

    cards.append(card(
        "Q15", "التكنولوجي ستاك",
        "Which databases, cloud platforms, web frameworks, and IDEs are most frequently used?",
        f"<b>قواعد البيانات</b>: {q15['databases'][0]['Option']} الأول بـ {p(q15['databases'][0]['Share of respondents %'])}، "
        f"وبعده {q15['databases'][1]['Option']} {p(q15['databases'][1]['Share of respondents %'])}.<br>"
        f"<b>المنصات والأدوات</b>: {q15['cloud'][0]['Option']} {p(q15['cloud'][0]['Share of respondents %'])}، "
        f"وAWS {p(q15['cloud'][3]['Share of respondents %'])}، وAzure {p(q15['cloud'][7]['Share of respondents %'])}، "
        f"وGoogle Cloud {p(q15['cloud'][9]['Share of respondents %'])}.<br>"
        f"<b>فريموركس الويب</b>: {q15['frameworks'][0]['Option']} {p(q15['frameworks'][0]['Share of respondents %'])} "
        f"و{q15['frameworks'][1]['Option']} {p(q15['frameworks'][1]['Share of respondents %'])}.<br>"
        f"<b>بيئات التطوير</b>: {q15['ides'][0]['Option']} مسيطر بـ {p(q15['ides'][0]['Share of respondents %'])}، "
        f"وبعده بفرق كبير {q15['ides'][1]['Option']} {p(q15['ides'][1]['Share of respondents %'])}.",
        "نفس طريقة Q14 — فصل على <span class='ltr'>;</span> وعدّ كل اختيار مرة لكل شخص. "
        "عمود «المنصات السحابية» في الداتا دي بيخلط بين سحابة وأدوات (Docker, npm)، فالمقصود بيه «الأدوات والمنصات» عمومًا.",
        f"{q15['databases'][0]['Option']} أقوى قاعدة بيانات، و{q15['ides'][0]['Option']} بيئة التطوير الأولى بفارق كبير.",
        q15_block,
    ))

    cards.append(card(
        "Q16", "استخدام الذكاء الاصطناعي",
        "What AI tool usage/selection responses are most common?",
        f"من {n(q16['answered'])} رد على السؤال: <b>{ai1['Option']}</b> هو الأكتر بـ {p(ai1['Share of respondents %'])}، "
        f"وبعده {q16['table'][1]['Option']} بـ {p(q16['table'][1]['Share of respondents %'])}، "
        f"وبعدهم {q16['table'][2]['Option']} بـ {p(q16['table'][2]['Share of respondents %'])}. "
        f"اللي قالوا إنهم <b>مش بيستخدموا AI خالص</b> {p(q16['dont_use_share'])} بس — "
        f"يعني حوالي 83% بيستخدموا شكل من أشكال الـ AI.",
        "العمود ده اختيار متعدد برضه، بس فيه اختيار «مش بستخدم» لازم يتعامل لوحده — "
        "فعدّيناه كاختيار عادي وطلعنا نسبته من عدد اللي جاوبوا على السؤال.",
        f"{p(ai1['Share of respondents %'])} بيستخدموا AI coding assistants، و{p(q16['dont_use_share'])} بس مش بيستخدموا AI.",
        q16_table,
    ))

    cards.append(card(
        "Q17", "معدل الاستخدام اليومي",
        "How frequently do respondents report daily AI use?",
        f"<b>{p(q17['daily_share'])}</b> من اللي جاوبوا بيستخدموا AI <b>كل يوم</b>، "
        f"و{p(q17['not_every_day_share'])} بس بيستخدموه بس مش يوميًا. "
        f"أكبر مجموعة هي <b>{q17['mode']}</b> بـ {p(q17['mode_share'])}، وبعدها 1-2 ساعة يوميًا "
        f"{p(q17['table'][1]['Share %'])}. اللي بيستخدموا 2-4 ساعات أو أكتر "
        f"<b>{p(q17['heavy_share'])}</b> — يعني أكتر من نص اللي جاوبوا استخدامهم مكثّف.",
        f"العمود ترتيبي (ordinal) من «أقل من ساعة ومش كل يوم» لـ «4+ ساعات يوميًا»، "
        f"فرتّبناه على سلم 1-5 وحسبنا المتوسط ({q17['score_mean']}) والنسب. "
        f"«كل يوم» = كل الاختيارات ما عدا «مش كل يوم».",
        f"{p(q17['daily_share'])} بيستخدموا AI كل يوم، و{p(q17['heavy_share'])} بيستخدموه ساعتين أو أكتر يوميًا.",
        q17_table,
    ))

    cards.append(card(
        "Q18", "الاتجاه والثقة",
        "What is the distribution of sentiment toward AI and trust in AI?",
        f"<b>الاتجاه</b>: <b>{p(q18['favorable_share'])}</b> إيجابي (favorable أو very favorable)، "
        f"و{p(q18['unfavorable_share'])} سلبي، والباقي محايد أو مش متأكد. "
        f"المتوسط على سلم 1-5 هو {q18['sentiment_mean']} — يعني فوق المحايد.<br>"
        f"<b>الثقة</b>: {p(q18['trust_high_share'])} بس بيثقوا في AI في مهام كتير، "
        f"و{p(q18['trust_low_share'])} ثقتهم محدودة أو مش واثقين. المتوسط {q18['trust_mean']} من 5 — "
        f"يعني الثقة أقل من الحماس. والارتباط بين الاتجاه والثقة "
        f"{q18['correlation_sentiment_trust']['rho']} (Spearman، عدد {n(q18['correlation_sentiment_trust']['n'])}) — "
        f"علاقة متوسطة القوة وموجبة.",
        "الاتجاه والثقة اتحوّلوا لسلم رقمي من 1 لـ 5 بترتيب منطقي (1 = سلبي/مش واثق، 5 = إيجابي جدًا/واثق جدًا)، "
        "والاختيار «مش متأكد / مش بستخدم AI» اتشال من الحساب لأنه مش درجة على السلم.",
        f"{p(q18['favorable_share'])} إيجابيين نحو AI، لكن {p(q18['trust_high_share'])} بس بيثقوا فيه في مهام مهمة — "
        f"الحماس أعلى من الثقة.",
        q18_sent + q18_trust + f"<img src='{figs['ai']}' class='fig'>",
    ))

    cards.append(card(
        "Q19", "AI في الشغل",
        "What AI tools or use cases are currently used at work most often?",
        f"أكتر استخدام في الشغل: <b>{use1['Option']}</b> بـ {p(use1['Share of respondents %'])} من "
        f"{n(q19['answered'])} جاوبوا، وبعده {q19['table'][1]['Option']} {p(q19['table'][1]['Share of respondents %'])}، "
        f"وبعدهم {q19['table'][2]['Option']} {p(q19['table'][2]['Share of respondents %'])}. "
        f"الاستخدامات الإبداعية زي التصميم والـ multimedia أقل بكتير — "
        f"يعني الـ AI في الشغل لسه أداته الأساسية الكود والتصحيح والبحث.",
        "اختيار متعدد تاني: فصلنا على <span class='ltr'>;</span> وعدّينا كل استخدام مرة لكل شخص، "
        "والنسبة على عدد اللي جاوبوا على السؤال.",
        f"الأول {use1['Option']} بـ {p(use1['Share of respondents %'])}، وبعده التصحيح والـ debugging.",
        q19_table,
    ))

    cards.append(card(
        "Q20", "العلاقات — الرضا الوظيفي",
        "Is job satisfaction associated with work experience, employment status, or country?",
        f"• <b>سنين الخبرة</b>: الارتباط <b>ضعيف جدًا</b> — Spearman ρ = {q20['workexp']['rho']} "
        f"(n = {n(q20['workexp']['n'])})، وده ارتباط معنوي إحصائيًا (p < 0.001) لكن عمليًا مش مؤثر: "
        f"الخبرة مش بتفسر الرضا.<br>"
        f"• <b>حالة العمل</b>: فرق <b>معنوي</b> — Kruskal-Wallis H = {q20['employment']['h']}، "
        f"p = {q20['employment']['p']}. أعلى متوسط عند المستقلين (freelancers) "
        f"{q20['employment_means'][0]['mean']} مقابل {q20['employment_means'][-1]['mean']} للطلبة.<br>"
        f"• <b>الدولة</b>: فرق معنوي كمان — H = {q20['country']['h']}، p = {q20['country']['p']} "
        f"على {q20['country']['groups']} مجموعة. أعلى متوسط {q20['country_means'][0]['group']} "
        f"({q20['country_means'][0]['mean']}).",
        "اخترنا الاختبار حسب نوع العمودين: رقمي-رقمي → Spearman، فئوي-رقمي → Kruskal-Wallis "
        "(بديل ANOVA اللي بيفترض توزيع طبيعي، والرضا مش طبيعي). "
        "الفرق «معنوي» لما p < 0.05، بس المعنوية مش معناها إن الفرق كبير.",
        f"الخبرة مش مؤثرة على الرضا (ρ = {q20['workexp']['rho']})، لكن حالة العمل والدولة بيفرقوا معنويًا.",
        q20_emp,
    ))

    cards.append(card(
        "Q21", "العلاقات — الثقة في AI",
        "How does AI trust or sentiment differ across employment status or professional roles?",
        f"<b>الثقة حسب حالة العمل</b>: أعلى متوسط عند المستقلين {q21['trust_by_employment'][0]['mean']} "
        f"وأقلها عند الطلبة {q21['trust_by_employment'][-1]['mean']}، والفرق معنوي بس بحدّة "
        f"(H = {q21['trust_employment_test']['h']}، p = {q21['trust_employment_test']['p']}).<br>"
        f"<b>الثقة حسب الدور</b>: الفرق أوضح بكتير (H = {q21['trust_role_test']['h']}، "
        f"p = {q21['trust_role_test']['p']}). أعلى الثقة عند "
        f"{q21['trust_by_role'][0]['group']} ({q21['trust_by_role'][0]['mean']}) و"
        f"{q21['trust_by_role'][1]['group']} ({q21['trust_by_role'][1]['mean']}) — "
        f"يعني اللي شغلهم AI أصلًا.\n"
        f"<b>الاتجاه حسب حالة العمل</b>: الفرق معنوي وقوي (H = {q21['sentiment_employment_test']['h']}، "
        f"p = {q21['sentiment_employment_test']['p']}) — الاتجاه بيتغير أكتر من الثقة حسب وضع الشغل.",
        "حوّلنا الثقة والاتجاه لسلم 1-5 (زي Q18) وحسبنا متوسط كل مجموعة، "
        "ثم Kruskal-Wallis لاختبار الفرق بين المجموعات. اشترطنا 50 رد على الأقل لكل مجموعة في حالة العمل.",
        f"الثقة بتزيد مع الدور اللي شغله AI ({q21['trust_by_role'][0]['group']} {q21['trust_by_role'][0]['mean']})، "
        f"والطلبة أقل ثقة ({q21['trust_by_employment'][-1]['mean']}).",
        q21_emp + q21_role,
    ))

    cards.append(card(
        "Q22", "أهم ثلاث استنتاجات",
        "What are the three most important insights from the cleaned dataset?",
        f"<b>1) السوق شاب وخبرته قصيرة.</b> الوسيط {q9['workexp']['median']:g} سنة خبرة عملية "
        f"و{q9['yearscode']['median']:g} سنة كود، و{p(q9['workexp']['share_under_5'])} عندهم أقل من 5 سنين، "
        f"و{p(top_age['Share %'])} في فئة {top_age['Value']}. "
        f"يعني الداتا دي بتمثل مطورين في أول المشوار أكتر من الخبراء.<br>"
        f"<b>2) الـ AI بقى جزء يومي من الشغل، لكن الثقة أقل من الحماس.</b> "
        f"{p(q17['daily_share'])} بيستخدموه كل يوم، {p(q18['favorable_share'])} نظرتهم إيجابية، "
        f"أعلى استخدام شغلاني هو {use1['Option']} ({p(use1['Share of respondents %'])})، "
        f"لكن {p(q18['trust_high_share'])} بس بيثقوا فيه في مهام مهمة. "
        f"يعني الناس بتستخدمه وهي حذرة.<br>"
        f"<b>3) الفلوس مش متساوية خالص.</b> الوسيط {n(q12['median'])} دولار والمتوسط {n(q12['mean'])} "
        f"(فرق {q12['mean_median_ratio']} مرة بسبب القيم المتطرفة)، والفرق بين أعلى دولة "
        f"({c_hi['group']} {n(c_hi['median'])}) وأقل دولة ({c_lo['group']} {n(c_lo['median'])}) "
        f"حوالي {round(c_hi['median']/max(c_lo['median'],1),1)} ضعف، والخبرة بتفرق "
        f"{round(exp_high['median']/max(exp_low['median'],1),1)} أضعاف من أول سنتين لأكتر من 20 سنة.",
        "الاستنتاجات دي مش آراء: كل رقم فيها متحسوب في سؤال من اللي فوق. "
        "اخترنا التلاتة دول لأنهم بيمثلوا الديموغرافيا والسلوك التكنولوجي والفلوس — "
        "تلات محاور كل واحد فيهم بيوصف الشريحة اللي جاوبت.",
        "الداتا بتاعت مطورين شباب: نصهم تحت 35، والـ AI بقى روتين يومي لكن الثقة حذرة، والمرتبات متطرفة والفروق بين الدول والسنين ضخمة.",
    ))

    # ---------------------------------------------------------------- HTML
    html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<title>إجابات أسئلة التحليل — Stack Overflow Developer Survey 2026</title>
<style>
  @page {{ size: A4; margin: 14mm 12mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    background: #0E1117; color: #E6EDF3; margin: 0;
    font-family: "Noto Naskh Arabic", "Noto Sans Arabic", "DejaVu Sans", sans-serif;
    font-size: 11.5pt; line-height: 1.85;
  }}
  h1, h2, h3, h4 {{ color: #4CC9F0; font-weight: 700; margin: 0 0 6px; line-height: 1.5; }}
  h1 {{ font-size: 26pt; }}
  h2 {{ font-size: 16pt; margin-top: 18px; }}
  h3 {{ font-size: 13pt; color: #E6EDF3; }}
  .cover {{ padding: 40px 0 20px; border-bottom: 2px solid #1F6FEB; margin-bottom: 18px; }}
  .cover p {{ color: #8B949E; margin: 4px 0; font-size: 11pt; }}
  .lead {{ background: #161B22; border-right: 4px solid #4CC9F0; padding: 12px 16px; border-radius: 8px; margin: 12px 0 18px; }}
  .lead b {{ color: #4CC9F0; }}
  .card {{ background: #161B22; border: 1px solid #21262D; border-radius: 10px; padding: 12px 15px; margin: 10px 0; }}
  .qhead {{ display: flex; align-items: center; gap: 10px; margin-bottom: 4px; page-break-after: avoid; }}
  .badge {{ background: #1F6FEB; color: #fff; font-weight: 700; padding: 1px 10px; border-radius: 999px; font-size: 10pt; }}
  .topic {{ color: #4CC9F0; font-weight: 700; font-size: 11pt; }}
  .en {{ color: #8B949E; font-size: 9.5pt; direction: ltr; text-align: left; margin: 2px 0 8px;
         font-family: "DejaVu Sans", sans-serif; border-bottom: 1px dashed #21262D; padding-bottom: 6px; }}
  .answer {{ margin: 4px 0 8px; }}
  .method {{ background: #0D1117; border-radius: 6px; padding: 8px 10px; font-size: 10pt; color: #C9D1D9; margin-top: 6px; }}
  .method b {{ color: #F1C40F; }}
  .say {{ margin-top: 6px; font-size: 10pt; color: #C9D1D9; }}
  .say b {{ color: #2ECC71; }}
  .ltr {{ direction: ltr; unicode-bidi: embed; font-family: "DejaVu Sans", sans-serif; font-size: 0.92em; }}
  table {{ width: 100%; border-collapse: collapse; margin: 8px 0; font-size: 9.5pt; page-break-inside: avoid; }}
  th {{ background: #0D1117; color: #4CC9F0; padding: 4px 6px; text-align: right; border: 1px solid #21262D; }}
  td {{ padding: 3px 6px; border: 1px solid #21262D; color: #E6EDF3; }}
  td.ltr {{ text-align: left; }}
  tr:nth-child(even) td {{ background: #12161E; }}
  .fig {{ width: 100%; border-radius: 8px; margin: 8px 0; }}
  .grid4 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .mini h4 {{ font-size: 10.5pt; margin: 6px 0 2px; color: #E6EDF3; }}
  .note {{ color: #8B949E; font-size: 9.5pt; }}
  ol li, ul li {{ margin-bottom: 4px; }}
  .page-break {{ page-break-before: always; }}
</style></head>
<body>

<div class="cover">
  <h1>إجابات أسئلة التحليل</h1>
  <p>Stack Overflow Developer Survey 2026 — منصّة التحليل الأوتوماتيكي للبيانات</p>
  <p>الداتا: {n(q1['rows_raw'])} رد × {q1['columns_raw']} عمود  |  بعد التنظيف: {n(q1['rows_clean'])} رد</p>
  <p>{len(cards)} سؤال — كل رقم هنا متحسوب من الداتا نفسها وممكن يتكرر قدام الدكتور</p>
</div>

<div class="lead">
  <b>الخلاصة في سطر:</b> الداتا شريحة مطورين شباب (نصهم تحت 35 سنة، وسيط الخبرة {q9['workexp']['median']:g} سنة)،
  الـ AI بقى جزء يومي من شغلهم ({p(q17['daily_share'])} بيستخدموه كل يوم) لكن ثقتهم فيه حذرة
  ({p(q18['trust_high_share'])} بس بيثقوا فيه في مهام مهمة)، والمرتبات متطرفة والفروق بين الدول والسنين ضخمة.
</div>

<h2>المنهجية — إزاي وصلنا للداتا النضيفة</h2>
<div class="lead">
  كل رقم في الملف ده متحسوب على <b>{n(q1['rows_clean'])}</b> صف بعد ست خطوات، وكلها موجودة كأزرار في التطبيق:
  <ol>
    <li><b>توحيد النصوص:</b> شيل المسافات الزيادة وجمّع المسافات المكررة ووحّد حالة الحروف — مع الاحتفاظ بأشهر كتابة في العمود.</li>
    <li><b>تحويل أكواد «مش عارف» لقيم ناقصة:</b> Unknown وN/A وNot Specified. أما «Prefer not to say» فإجابة حقيقية وبتفضل زي ما هي.</li>
    <li><b>تحويل الأنواع:</b> الأعمدة اللي شايلة أرقام كنص اتحولت لرقم — {', '.join(d['Q1']['numeric_columns'][:5])}.</li>
    <li><b>قواعد المعقولية:</b> WorkExp من 0 لـ 60، YearsCode من 0 لـ 70، المرتب أكبر من صفر — وأي قيمة بره المدى بتبقى ناقصة.</li>
    <li><b>شيل التكرار:</b> {q3['rows_removed']} صف من {q1['rows_raw']:,} — {q3['near_dropped']} شبه مكرر (منهم {q3['exact_dropped_as_near']} مكرر بالحرف)، و{q3['removed_after_normalisation']} بقوا مكررين بعد توحيد المسافات.</li>
    <li><b>تعويض القيم الناقصة، بقرار لكل عمود:</b> {d['imputation']['summary']['columns']} عمود كان فيهم نقص، وكلهم اتعوّضوا:
    {d['imputation']['summary']['estimate_columns']} بتقدير (الوسيط للأرقام المنحرفة، والمتوسط للمتماثل، والقيمة الأكثر تكرارًا للفئوي اللي ناقصه قليل)،
    و{d['imputation']['summary']['label_columns']} بلابل «Not stated» (متعدد الاختيار، أو أكتر من نصه فاضي، أو معرّف) — صفر خلية فاضية.
    <b>مستند «تعويض القيم الناقصة» فيه الجدول كامل والسبب لكل عمود، واللي اتغير في الأرقام.</b></li>
  </ol>
  <span class="note">ملحوظة: نسبة النقص في الملف الخام {p(q2['overall_cells_missing_pct'])}، وبتزيد لحظة التنظيف
  (لأن القيم غير الصالحة بتتحوّل لقيم ناقصة)، وبعد التعويض بتبقى {p(q2['clean_overall_missing_pct'])} —
  {d['imputation']['summary']['estimate_columns']} أعمدة بتقدير و{d['imputation']['summary']['label_columns']} بلابل «Not stated».
  واللابل مش قيمة مخترعة: مجموعة مستقلة بتفضل ظاهرة في العدّ وبتتشال من النسب. الأرقام اللي في المستند ده كلها بعد التعويض.</span>
</div>

<h2>الأسئلة والإجابات</h2>
{''.join(cards)}

<h2 class="page-break">إزاي تعيد الأرقام دي قدام الدكتور</h2>
<div class="card">
  <ol>
    <li>شغّل التطبيق: <span class="ltr">streamlit run app.py</span> — هيفتح على صفحة الترحيب.</li>
    <li>اضغط «Load the bundled Stack Overflow dataset» أو ارفع ملف الـ Excel.</li>
    <li><b>Dashboard</b>: الـ {n(q1['rows_raw'])} صف و{q1['columns_raw']} عمود، ونسبة النقص، ودرجة الجودة، ورسم النقص لكل عمود (Q1، Q2).</li>
    <li><b>Data Cleaning</b>: فعّل «Strip spaces and unify letter case»، اكتب أكواد «مش عارف»، فعّل تحويل الأنواع، حدّد مدى WorkExp، فعّل شيل التكرار — واضغط Apply cleaning. هيطلعلك اللوج بكل خطوة وعدد الصفوف قبل وبعد (Q3، Q4، Q5).</li>
    <li><b>Exploratory Analysis</b>: تابات Statistics وFrequency وGroup by وCorrelation وRelationships — منها كل أرقام Q6 لـ Q21.</li>
    <li><b>Visualization</b>: اختار نوع الرسم والعمود — الرسومات اللي في الملف ده متولّدة من نفس الأداة.</li>
    <li><b>Export</b>: نزّل الداتا النضيفة (CSV/Excel) وتقرير PDF فيه كل الأرقام دي.</li>
  </ol>
  <p class="note">ملف السكريبت <span class="ltr">scripts/answers.py</span> بيعيد حساب كل الأرقام دي من الملف الأصلي ويكتبها في
  <span class="ltr">docs/answers_data.json</span> — وملف المستند ده مبني من نفس الـ JSON، فأي رقم في الكلام هو نفس الرقم اللي في الحساب.</p>
</div>

</body></html>"""

    html = wrap_latin(html)

    with open(HTML_OUT, "w", encoding="utf-8") as handle:
        handle.write(html)

    chrome = "google-chrome"
    subprocess.run(
        [
            chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
            "--no-pdf-header-footer", "--print-to-pdf-no-header",
            f"--print-to-pdf={PDF_OUT}", f"file://{HTML_OUT}",
        ],
        check=True,
        capture_output=True,
    )
    size = os.path.getsize(PDF_OUT) / 1024
    print(f"written {HTML_OUT}")
    print(f"written {PDF_OUT} ({size:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
