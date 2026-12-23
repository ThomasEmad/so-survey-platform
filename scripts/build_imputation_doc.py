"""Build the Arabic imputation document: the plan, the reasons, and what moved.

Run:  python scripts/build_imputation_doc.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = os.path.join(ROOT, "docs", "answers_data.json")
MOVEMENT = os.path.join(ROOT, "docs", "answers_movement.json")
HTML_OUT = os.path.join(ROOT, "docs", "imputation_ar.html")
PDF_OUT = os.path.join(ROOT, "docs", "خطة-تعويض-القيم-الناقصة.pdf")

CSS = """
  @page { size: A4; margin: 13mm 11mm; }
  * { box-sizing: border-box; }
  html, body { background:#0E1117; }
  body { color:#E6EDF3; margin:0;
         font-family:"Noto Naskh Arabic","Noto Sans Arabic","DejaVu Sans",sans-serif;
         font-size:10.5pt; line-height:1.75; }
  .wrap { width:188mm; max-width:188mm; overflow:hidden; }
  h1,h2,h3 { color:#4CC9F0; font-weight:700; margin:0 0 6px; }
  h1 { font-size:24pt; } h2 { font-size:14pt; margin-top:16px; border-bottom:1px solid #21262D; padding-bottom:3px; }
  h3 { font-size:11.5pt; color:#E6EDF3; }
  p { margin:5px 0; overflow-wrap:anywhere; }
  .cover { padding:26px 0 14px; border-bottom:2px solid #1F6FEB; margin-bottom:12px; }
  .cover p { color:#8B949E; font-size:10.5pt; margin:3px 0; }
  .lead { background:#161B22; border-right:4px solid #4CC9F0; padding:10px 14px; border-radius:8px; margin:10px 0; }
  .lead b { color:#4CC9F0; }
  .warn { background:#1C1408; border-right:3px solid #F1C40F; padding:9px 13px; border-radius:6px; margin:9px 0; }
  .warn b { color:#F1C40F; }
  .ok { background:#0C1A12; border-right:3px solid #2ECC71; padding:9px 13px; border-radius:6px; margin:9px 0; }
  .ok b { color:#2ECC71; }
  table { width:100%; border-collapse:collapse; margin:7px 0; font-size:8.4pt; page-break-inside:auto; table-layout:fixed; }
  th { background:#0D1117; color:#4CC9F0; padding:4px 5px; text-align:right; border:1px solid #21262D; font-weight:700; }
  td { padding:3px 5px; border:1px solid #21262D; vertical-align:top; word-break:break-word; overflow-wrap:anywhere; }
  td.ltr { text-align:left; direction:ltr; }
  tr:nth-child(even) td { background:#12161E; }
  tr { page-break-inside:avoid; }
  thead { display:table-header-group; }
  code, .ltr { direction:ltr; unicode-bidi:embed; font-family:"DejaVu Sans Mono","DejaVu Sans",monospace; font-size:0.88em; }
  ol li, ul li { margin-bottom:4px; }
"""

LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z0-9_\.\+\#\-/&'’]*(?:\s+[A-Za-z0-9_\.\+\#\-/&'’]+)*")


def wrap_latin(html: str) -> str:
    html = html.replace("&nbsp;", "\u00a0")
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


AR_LABELS = {
    "Rows analysed": "عدد الصفوف اللي اتحللت",
    "Biggest age group (% of those who answered)": "أكبر فئة عمرية (٪ من اللي جاوبوا)",
    "Biggest age group": "أكبر فئة عمرية",
    "Biggest country (% of those who answered)": "أكبر دولة (٪ من اللي جاوبوا)",
    "Employed (% of those who answered)": "نسبة الموظفين (٪ من اللي جاوبوا)",
    "Full-stack developers (% of those who answered)": "نسبة الـ full-stack (٪ من اللي جاوبوا)",
    "Median work experience (years)": "وسيط سنين الخبرة",
    "Median years of coding": "وسيط سنين الكود",
    "Share with under 5 years of experience (%)": "نسبة أقل من 5 سنين خبرة (٪)",
    "Biggest organisation size (% of those who answered)": "أكبر حجم شركة (٪ من اللي جاوبوا)",
    "Median job satisfaction": "وسيط الرضا الوظيفي",
    "Mean job satisfaction": "متوسط الرضا الوظيفي",
    "Satisfied respondents (7 or more, %)": "نسبة الراضين 7 أو أكتر (٪)",
    "Median annual pay (USD)": "وسيط المرتب السنوي (دولار)",
    "Mean annual pay (USD)": "متوسط المرتب السنوي (دولار)",
    "Median pay, highest country (USD)": "وسيط المرتب لأعلى دولة (دولار)",
    "Median pay, lowest country (USD)": "وسيط المرتب لأقل دولة (دولار)",
    "Median pay, 20+ years of experience (USD)": "وسيط مرتب 20+ سنة خبرة (دولار)",
    "Most used language (% of those who answered)": "أكتر لغة استخدامًا (٪ من اللي جاوبوا)",
    "Respondents who use no AI tools (%)": "نسبة اللي مش بيستخدموا AI (٪)",
    "Daily AI users (% of those who answered)": "نسبة الاستخدام اليومي للـ AI (٪)",
    "Heavy AI users, 2+ hours a day (%)": "نسبة الاستخدام الكثيف ساعتين+ (٪)",
    "Favourable towards AI (%)": "نسبة النظرة الإيجابية للـ AI (٪)",
    "Trust AI with important work (%)": "نسبة الثقة في مهام مهمة (٪)",
    "Mean sentiment score (1-5)": "متوسط درجة الاتجاه (1-5)",
    "Satisfaction vs experience (Spearman rho)": "ارتباط الرضا بالخبرة (Spearman)",
    "Satisfaction by employment (Kruskal-Wallis H)": "اختبار الرضا حسب حالة العمل",
    "Respondents in the satisfaction test": "عدد الردود في اختبار الرضا",
    "Highest trust score by role (mean)": "أعلى ثقة حسب الدور (متوسط)",
}

WHY_MOVED = {
    "Biggest age group (% of those who answered)":
        "الفئة العمرية الأغلب اتعوّضت بالـ mode، فالردود الناقصة دخلت فيها — نسبتها بقت أعلى، وده أثر اختيار التعويض نفسه.",
    "Employed (% of those who answered)":
        "نفس السبب: التعويض بالـ mode حطّ الردود الناقصة في «Employed»، فالنسبة زادت.",
    "Share with under 5 years of experience (%)":
        "المقام كبر: بعد تعويض الخبرة بقى كل الصفوف داخلين في الحساب بدل اللي جاوبوا بس.",
    "Satisfied respondents (7 or more, %)":
        "أوضح أثر: تعويض الرضا بالوسيط حطّ كل القيم الناقصة عند الوسيط، فنسبة 7+ قفزت. ده أهم رقم تقوله بصراحة.",
    "Mean job satisfaction":
        "المتوسط اتحرك شوية بس، لأن القيم اتحطت عند الوسيط نفسه.",
    "Satisfaction vs experience (Spearman rho)":
        "الارتباط ضعف شوية لأن قيم كتير بقت ثابتة عند الوسيط، والقيم الثابتة بتقلل الارتباط.",
    "Satisfaction by employment (Kruskal-Wallis H)":
        "قيمة الاختبار كبرت لأن حجم العينة كبر، والفرق نفسه فضل معنوي.",
    "Respondents in the satisfaction test":
        "كل الصفوف دخلت الاختبار بدل اللي جاوبوا بس، وده اللي غيّر قيمة الاختبار.",
}


def arabic_reason(item: dict) -> str:
    """Write the reason for one column in Arabic from the plan's own numbers."""
    method = item["Method"]
    share = item["Missing %"]
    kind = item["Type"]
    distinct = item.get("Distinct") or 0
    skew = item.get("Skew")

    if kind == "multi-select":
        return ("اختيار متعدد: الخلية الفاضية معناها إن الشخص ما جاوبش على السؤال، "
                "والتعويض كان هيخترع استخدام لتكنولوجيا ما ذكرهاش.")
    if method == "left missing":
        return (f"{share:.1f}% ناقصة: تعويض أكتر من نص العمود معناه إن أغلب القيم من عندنا، "
                "فأي إحصاء عليه يبقى بلا معنى — فبنسيبها وبنحسب على اللي جاوبوا.")
    if method == "median":
        direction = "لليمين" if (skew or 0) > 0 else "للشمال"
        return (f"رقمي ومنحرف {direction} (skew {skew:+.2f}): المتوسط بيتأثر بالقيم الشاذة، "
                "والوسيط لأ — فالوسيط أدق تعويض.")
    if method == "mean":
        return (f"رقمي وقريب من التماثل (skew {skew:+.2f}): المتوسط واقع وسط التوزيع، "
                "فمفيش سبب نسيب الوسيط وناخد المتوسط.")
    if method == "mode":
        return (f"فئوي فيه {distinct} قيمة وناقصه {share:.1f}% بس: التعويض بأكتر قيمة تكرارًا "
                "مش هيقلب التوزيع.")
    if method == "constant":
        return (f"فئوي فيه {distinct} قيمة وناقصه {share:.1f}%: لو عوّضنا بأكتر قيمة كانت فئة واحدة "
                "هتبلع العمود كله، فحطينا «Not stated» كمجموعة مستقلة تسيب الإجابات الحقيقية زي ما هي.")
    return ""


def fmt_num(value: float) -> str:
    """Keep three decimals for values under 1 so 0.103 does not print as 0.1."""
    if abs(value) < 1:
        return f"{value:.3f}"
    return f"{value:,.2f}"


def main() -> int:
    with open(PLAN, encoding="utf-8") as handle:
        data = json.load(handle)
    with open(MOVEMENT, encoding="utf-8") as handle:
        movement = json.load(handle)

    plan = data["imputation"]["plan"]
    summary = data["imputation"]["summary"]

    type_ar = {
        "numeric": "رقمي",
        "categorical": "فئوي",
        "range label": "مدى",
        "free text": "نص",
        "multi-select": "اختيار متعدد",
        "identifier": "معرّف",
        "boolean": "منطقي",
        "datetime": "تاريخ",
    }
    rows = []
    for item in plan:
        method = item["Method"]
        method_ar = {
            "median": "الوسيط (median)",
            "mean": "المتوسط (mean)",
            "mode": "القيمة الأكثر تكرارًا (mode)",
            "constant": f"لابل: {item['Fill value']} (مش تقدير)",
            "left missing": "نسيبها ناقصة",
        }.get(method, method)
        rows.append(
            [
                item["Column"],
                type_ar.get(item["Type"], item["Type"]),
                f"{item['Missing']:,}",
                f"{item['Missing %']}%",
                method_ar,
                arabic_reason(item),
            ]
        )

    def cell(value: str) -> str:
        latin = not any("\u0600" <= ch <= "\u06FF" for ch in str(value))
        return f'<td class="ltr">{value}</td>' if latin else f"<td>{value}</td>"

    plan_html = ("<table><colgroup><col style='width:16%'><col style='width:11%'>"
                 "<col style='width:6%'><col style='width:6%'><col style='width:13%'>"
                 "<col style='width:48%'></colgroup><thead><tr>") + "".join(
        f"<th>{h}</th>" for h in ["العمود", "النوع", "ناقص", "النسبة", "الطريقة", "السبب"]
    ) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(cell(c) for c in row) + "</tr>" for row in rows
    ) + "</tbody></table>"

    moved = [m for m in movement if m["change"] == "changed"]
    moved_rows = []
    for item in moved:
        label = AR_LABELS.get(item["label"], item["label"])
        before, after = item["before"], item["after"]
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            delta = ("+" if item["delta"] > 0 else "") + fmt_num(item["delta"])
            moved_rows.append([item["question"], label, fmt_num(before), fmt_num(after), delta])
        else:
            moved_rows.append([item["question"], label, str(before), str(after), "—"])
    moved_html = "<table><thead><tr>" + "".join(
        f"<th>{h}</th>" for h in ["السؤال", "الرقم", "قبل", "بعد", "الفرق"]
    ) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(cell(c) for c in row) + "</tr>" for row in moved_rows
    ) + "</tbody></table>"

    why_list = "".join(
        f"<div class='step'><b>{AR_LABELS.get(m['label'], m['label'])}:</b> "
        f"{WHY_MOVED.get(m['label'], '')}</div>"
        for m in moved
        if m["label"] in WHY_MOVED
    )

    multi = [p for p in plan if p["Method"] == "constant" and p["Type"] == "multi-select"]
    high = [p for p in plan if p["Method"] == "constant" and p["Type"] not in ("multi-select",)]

    html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<title>خطة تعويض القيم الناقصة</title>
<style>{CSS}</style></head><body><div class="wrap">

<div class="cover">
  <h1>تعويض القيم الناقصة</h1>
  <p>خطة عمود بعمود، والسبب مكتوب لكل عمود — Stack Overflow Developer Survey 2026</p>
  <p>{summary.get('columns', 0)} عمود فيه قيم ناقصة · {summary.get('filled', 0)} اتعوّضوا ({summary.get('cells_filled', 0):,} خلية):
  {summary.get('estimate_columns', 0)} بتقدير و{summary.get('label_columns', 0)} بلابل «Not stated» · {summary.get('left', 0)} سايبينها فاضية</p>
</div>

<div class="lead">
  <b>القاعدة اللي مشيت عليها:</b> كل عمود بياخد طريقة افتراضية بتتحسب من إحصائياته، والتشغيل بينتهي
  ومفيش خلية فاضية. وفيه نوعين تعويض، والجدول بيقول كل عمود واخد أنهي واحد:
  <b>تقدير</b> (متوسط، وسيط، القيمة الأكثر تكرارًا) — رقم محسوب من الإجابات اللي موجودة فعلًا،
  و<b>لابل</b> («Not stated») — مش تخمين للقيمة، ده مجموعة مستقلة بتفضل ظاهرة، وبتتشال من حسابات النسب
  عشان ما تلوّثش عدّ اللغات والأدوات. ومفيش عمود رقمي بيتحوّل لنص: الأرقام بتفضل أرقام عشان أي إحصاء عليها يفضل ممكن.
</div>

<h2>1. القواعد الخمسة</h2>
<ol>
  <li><b>عمود رقمي متماثل تقريبًا (skew أقل من 0.5):</b> المتوسط (mean)، لأنه قريب من نص التوزيع.</li>
  <li><b>عمود رقمي متطرف (skew أكبر):</b> الوسيط (median)، لأن المتوسط بيتأثر بالقيم الشاذة والوسيط لأ.</li>
  <li><b>عمود رقمي أكتر من نصه فاضي:</b> الوسيط برضه، بس مكتوب في السبب إنه تقدير على عمود ضعيف — بنحافظ على العمود رقمي عشان الإحصاء عليه يفضل ممكن.</li>
  <li><b>عمود فئوي ناقصه أقل من 10%:</b> القيمة الأكثر تكرارًا (mode)، لأن الزيادة مش هتقلب التوزيع.</li>
  <li><b>عمود فئوي ناقصه كبير، أو متعدد الاختيار، أو معرّف:</b> لابل «Not stated» — مش تقدير، ومجموعة مستقلة بتفضل ظاهرة وبتتشال من النسب.</li>
</ol>

<h2>2. الخطة — عمود بعمود</h2>
{plan_html}

<h2>3. الأعمدة اللي اتعوّضت بلابل، مش بتقدير — وليه</h2>
<div class="warn">
  <b>{len(multi)} أعمدة متعددة الاختيار</b> (زي <span class="ltr">LanguagesHaveWorkedWith</span> و<span class="ltr">DatabasesHaveWorkedWith</span>):
  الخلية الفاضية هنا معناها «الشخص ده ما جاوبش على السؤال»، مش «البيانات ناقصة».
  لو عوّضناها بقيمة مخترعة كنا هنخترع أشخاص بيستخدموا لغات ما كتبوهاش.
  فالقرار: لابل «Not stated» — بيخلي الخلية مش فاضية، وبيعترف إن الشخص ما جاوبش، وبيتشال من عدّ الاختيارات
  ومن مقام النسب، فكل سؤال عن اللغات وقواعد البيانات والأدوات بيتحسب على اللي جاوبوا فعلًا.
</div>
<div class="warn">
  <b>{len(high)} أعمدة تانية</b> ناقصها كبير
  ({'، '.join(f"<span class='ltr'>{p['Column']}</span> {p['Missing %']}%" for p in high[:5])} …):
  دول فئوي/نصي، فتخمين قيمة منهم معناه اختراع فئة. واخدين لابل «Not stated» كمجموعة مستقلة،
  ومكتوب في السبب إنه لابل مش تقدير.
</div>

<h2>4. اللي اتغيّر في الإجابات بعد التعويض</h2>
<p>من 29 رقم أساسي، <b>{len(moved)}</b> أرقام اتحركت والباقي زي ما هو. الجدول ده هو اللي تقوله لو حد سأل
«ليه رقمك مختلف عن رقم زميلك؟» — الإجابة: لأننا عوّضنا، ودي الأرقام اللي اتحركت بالظبط.</p>
{moved_html}
<h3>ليه كل رقم اتحرك</h3>
{why_list}

<div class="ok">
  <b>نقطة مهمة في الدفاع عن الأرقام:</b> اللابل «Not stated» بيتشال من كل نسبة في مستند الإجابات،
  فعدّ اللغات والأدوات والـ AI بيتحسب على اللي جاوبوا فعلًا. اللي بيتأثر هو الأعمدة اللي اتعوّضت بتقدير
  (الخبرة، الكود، الرضا، المرتب)، وكل رقم منهم في الجدول فوق ومعه السبب.
</div>

<h2>5. إزاي تعيدها بنفسك</h2>
<div class="card">
  <ol>
    <li>في التطبيق: صفحة <b>Data Cleaning</b> ← قسم <b>8b. Automatic imputation</b> — الجدول بيظهر قبل التطبيق،
    وبعدين علّم على «Apply this automatic imputation» واضغط Apply cleaning. اللوج بيسجّل كل عمود وطريقته وسببه.</li>
    <li>من غير واجهة: <code>python scripts/answers.py --impute</code> بيحسب الإجابات على الداتا المعوّضة،
    و<code>python scripts/answers.py</code> من غير العلامة بيحسبها على اللي جاوبوا بس.</li>
    <li>و<code>python scripts/compare_answers.py</code> بيطلع جدول المقارنة اللي فوق.</li>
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
