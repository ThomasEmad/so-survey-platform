"""Build the Arabic presentation slides (PPTX + PDF, dark theme).

Run:  python scripts/build_slides.py
"""
from __future__ import annotations

import json
import os
import subprocess

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "docs", "answers_data.json")
OUT_PPTX = os.path.join(ROOT, "docs", "slides_ar.pptx")

BG = RGBColor(0x0E, 0x11, 0x17)
PANEL = RGBColor(0x16, 0x1B, 0x22)
TEXT = RGBColor(0xE6, 0xED, 0xF3)
MUTED = RGBColor(0x8B, 0x94, 0x9E)
ACCENT = RGBColor(0x4C, 0xC9, 0xF0)
GOOD = RGBColor(0x2E, 0xCC, 0x71)

FONT = "Noto Naskh Arabic"


def rtl(paragraph) -> None:
    """Mark a paragraph as right-to-left so PowerPoint shapes Arabic correctly."""
    p = paragraph._p
    pPr = p.get_or_add_pPr()
    pPr.set("rtl", "1")
    paragraph.alignment = PP_ALIGN.RIGHT


def add_text(slide, text: str, top: int, size: int, colour=TEXT, bold=False,
             left=Emu(600000), width=Emu(8200000), height=Emu(900000), font=FONT) -> None:
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    lines = text.split("\n")
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        run = paragraph.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = colour
        run.font.name = font
        rtl(paragraph)


def new_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background = slide.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    background.fill.solid()
    background.fill.fore_color.rgb = BG
    background.line.fill.background()
    return slide


def bar(slide, prs: Presentation, colour=ACCENT) -> None:
    shape = slide.shapes.add_shape(1, Emu(0), Emu(0), prs.slide_width, Emu(70000))
    shape.fill.solid()
    shape.fill.fore_color.rgb = colour
    shape.line.fill.background()


def main() -> int:
    with open(DATA, encoding="utf-8") as handle:
        d = json.load(handle)
    q1, q2, q3, q9, q12, q17, q18 = d["Q1"], d["Q2"], d["Q3"], d["Q9"], d["Q12"], d["Q17"], d["Q18"]

    prs = Presentation()
    prs.slide_width = Emu(9144000)
    prs.slide_height = Emu(5143500)

    # 1 title
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "منصّة التحليل الأوتوماتيكي للبيانات", 1300000, 34, ACCENT, True)
    add_text(slide, "تطبيق ويب بيحلّل أي ملف CSV أو Excel من غير تعديل في الكود", 2100000, 18, TEXT)
    add_text(slide, "Data Mining — مشروع الفصل الدراسي\nالداتا: Stack Overflow Developer Survey 2026",
             2900000, 14, MUTED)

    # 2 problem
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "المشكلة", 400000, 26, ACCENT, True)
    add_text(slide, "• كل داتا ليها أعمدة مختلفة وأسماء مختلفة\n"
                   "• التحليل اليدوي بيتكرر كل مرة من الأول\n"
                   "• الأدوات الجاهزة بتفترض إنك تعرف الداتا قبل ما تشوفها\n"
                   "• والبرّيف بيطلب حاجة تشتغل على داتا ما اتبنتش عليها", 1100000, 16, TEXT)

    # 3 requirements
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "المتطلبات السبعة — كلها موجودة", 400000, 26, ACCENT, True)
    add_text(slide, "1. نظرة عامة على الداتا        5. معالجة مسبقة\n"
                   "2. تنظيف البيانات                6. تطبيق ويب ديناميكي\n"
                   "3. تحليل استكشافي              7. تصدير\n"
                   "4. رسومات تفاعلية", 1200000, 16, TEXT)
    add_text(slide, "زيادة على المطلوب: تقرير جودة أوتوماتيك، تقرير PDF، فلترة متقدمة، خطة تعويض ظاهرة وقابلة للتعديل قبل التطبيق، ضغطة واحدة تعمل كل الخطوات، نوتبوك شغّال،\n"
                   "اكتشاف نوع الأعمدة تلقائيًا، ومعالجة أخطاء لكل صفحة", 2900000, 14, GOOD)

    # 4 architecture
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "المعمارية: وحدات صغيرة، كل واحدة ليها شغل واحد", 400000, 24, ACCENT, True)
    add_text(slide, "الواجهة والتنقل فقط — app.py\n"
                   "قراءة CSV وExcel وأي ترميز — data_loader.py\n"
                   "اكتشاف نوع كل عمود — schema.py\n"
                   "تقرير الجودة ودرجة من 100 — quality.py\n"
                   "التنظيف مع لوج بكل خطوة — cleaning.py\n"
                   "إحصاءات وارتباط واختبارات — eda.py\n"
                   "الرسومات السبعة — viz.py\n"
                   "ترميز وقياس — preprocessing.py", 1100000, 14, TEXT)

    # 5 the key idea
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "الفكرة اللي بتخلي التطبيق يشتغل على أي داتا", 400000, 24, ACCENT, True)
    add_text(slide, "مفيش أي اسم عمود مكتوب في الكود.\n"
                   "التطبيق بيقرأ القيم ويستنتج نوع العمود:", 1100000, 16, TEXT)
    add_text(slide, "رقم  •  فئة  •  تاريخ  •  معرّف  •  اختيار متعدد (a;b;c)  •  فئة مدى (25-34)",
             1900000, 16, GOOD, True)
    add_text(slide, "وبعد كده كل قسم بيستخدم التصنيف ده: الأعمدة الرقمية بتتحسب،\n"
                   "الفئوية بتتعدّ، والمتعددة بتتفصل على الفاصلة قبل العدّ.", 2600000, 15, TEXT)

    # 6 cleaning
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "اللي لقيناه في الداتا", 400000, 26, ACCENT, True)
    add_text(slide, f"• {q2['overall_cells_missing_pct']}% من الخلايا ناقصة في {q2['columns_with_missing']} عمود\n"
                   f"• {q3['exact']} صف مكرر بالحرف، و{q3['near_candidates']} صف ليه توأم — اتشال منهم {q3['near_dropped']} بس\n"
                   f"• {d['Q4']['columns_affected']} عمود فيهم تنسيق مختلف: Country فيه 180 قيمة لـ 140 دولة\n"
                   f"• قيم مستحيلة: 999 و888888888 في المرتبات، و120 سنة خبرة\n"
                   f"• النتيجة: {q1['rows_raw']:,} صف ← {q1['rows_clean']:,} صف", 1200000, 16, TEXT)
    add_text(slide, "التعويض: كل عمود ليه طريقة افتراضية من إحصائياته — والأرقام بالوسيط/المتوسط، والفئات والاختيار المتعدد بلابل «Not stated»\nالنتيجة: صفر خلية فاضية، والخطة ظاهرة وقابلة للتعديل قبل التطبيق، واللوج بيسجّل الطريقة اللي اتطبقت",
             3850000, 13, GOOD)

    # 7 key numbers
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "أرقام من التحليل", 400000, 26, ACCENT, True)
    add_text(slide, f"وسيط الخبرة {q9['workexp']['median']:g} سنة  •  وسيط الكود {q9['yearscode']['median']:g} سنة\n"
                   f"وسيط المرتب {q12['median']:,}$  •  المتوسط {q12['mean']:,}$ (متطرف)\n"
                   f"{q17['daily_share']}% بيستخدموا AI كل يوم\n"
                   f"{q18['favorable_share']}% نظرتهم إيجابية، لكن {q18['trust_high_share']}% بس بيثقوا فيه\n"
                   f"الفرق بين أعلى وأقل دولة في المرتب 11 ضعف", 1300000, 17, TEXT)

    # 8 charts
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "الرسومات السبعة", 400000, 26, ACCENT, True)
    add_text(slide, "Histogram  •  Bar  •  Pie  •  Box  •  Scatter  •  Line  •  Correlation heatmap",
             1300000, 15, GOOD, True, font="DejaVu Sans")
    add_text(slide, "• كل رسم تفاعلي: تكبير وتلميح وتحميل\n"
                   "• المستخدم بيختار الأعمدة ونوع الرسم\n"
                   "• القيم المتطرفة بتتقصى من العرض والعدد بيظهر في العنوان\n"
                   "• الرسم بيتصدّر HTML مع باقي الرسومات في ZIP", 2000000, 15, TEXT)

    # 9 preprocessing
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "المعالجة المسبقة", 400000, 26, ACCENT, True)
    add_text(slide, "كل فئة برقم مع عرض الخريطة — Label Encoding\n"
                   "عمود لكل فئة بـ 0/1 مع حد أقصى — One-Hot Encoding\n"
                   "متوسط صفر وانحراف معياري 1 — StandardScaler\n"
                   "القيم بين 0 و1 — MinMaxScaler\n\n"
                   "والنتيجة: جدول ميزات رقمي جاهز للتصدير", 1300000, 15, TEXT,
             font="DejaVu Sans")

    # 10 testing
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "إزاي اتأكدنا إنه شغال على داتا جديدة", 400000, 24, ACCENT, True)
    add_text(slide, "7 داتات مختلفة: Stack Overflow, tips, titanic, flights, penguins, iris,\n"
                   "وداتا ملفّقة فيها مشاكل تنسيق وتكرار وقيم نصية\n\n"
                   "اختبار 1: المسار الكامل (تحميل ← تنظيف ← تحليل ← رسومات ← ترميز ← تصدير)\n"
                   "اختبار 2: رسم كل صفحة من التمانية بدون متصفح\n"
                   "اختبار 3: حالات حدّية — عمود واحد، داتا بدون أرقام، داتا فاضية\n\n"
                   "كلها عدّت، وصفر تعديل في الكود", 1100000, 14, TEXT)

    # 11 limits
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "الحدود — نقولها قبل ما تتسأل", 400000, 26, ACCENT, True)
    add_text(slide, "• البرّيف مش بيطلب نمذجة تنبؤية: صفحة Modelling زيادة (extra) للعرض، والمخرَج جاهز لموديل حقيقي بعد كده\n"
                   "• الاختيار المتعدد بيتعامل بعدّ الاختيارات، مش بتحليل التبعية بينها\n"
                   "• بدون تعويض افتراضي، الأعمدة الضعيفة بتتحلل على عينة أصغر\n"
                   "• الرسومات بتتصدّر HTML، والـ PNG محتاج مكتبة إضافية على السيرفر", 1300000, 15, TEXT)

    # 12 close
    slide = new_slide(prs); bar(slide, prs)
    add_text(slide, "الخلاصة", 500000, 28, ACCENT, True)
    add_text(slide, "تطبيق واحد بياخد أي داتا ويطلع منها:\n"
                   "تقرير جودة، داتا نضيفة، تحليل، رسومات، وجدول ميزات — بضغطة.\n\n"
                   "والكود مقسّم بحيث كل جزء منه ممكن يتشرح لوحده.", 1400000, 17, TEXT)
    add_text(slide, "شكرًا", 3700000, 22, GOOD, True)

    prs.save(OUT_PPTX)
    print(f"written {OUT_PPTX}")

    subprocess.run(
        ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir",
         os.path.join(ROOT, "docs"), OUT_PPTX],
        check=True, capture_output=True,
    )
    pdf = OUT_PPTX.replace(".pptx", ".pdf")
    print(f"written {pdf} ({os.path.getsize(pdf)/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
