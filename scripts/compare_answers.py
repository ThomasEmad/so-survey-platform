"""Compare the answers computed with and without imputation.

Run:  python scripts/compare_answers.py

Writes docs/answers_movement.json and prints the table that goes into the
imputation document, so "what moved" is measured rather than claimed.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEFORE = os.path.join(ROOT, "docs", "answers_data_noimpute.json")
AFTER = os.path.join(ROOT, "docs", "answers_data.json")
OUT = os.path.join(ROOT, "docs", "answers_movement.json")


def dig(data: dict, path: str):
    """Read a dotted path such as 'Q6.age.0.Share %' out of the answers dict."""
    node = data
    for part in path.split("."):
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node[part]
    return node


# (question, label, path, kind)  kind: number | money | percent | text
METRICS = [
    ("Q1", "Rows analysed", "Q1.rows_clean", "number"),
    ("Q6", "Biggest age group (% of those who answered)", "Q6.age.0.Share %", "percent"),
    ("Q6", "Biggest age group", "Q6.age.0.Value", "text"),
    ("Q6", "Biggest country (% of those who answered)", "Q6.country.0.Share %", "percent"),
    ("Q7", "Employed (% of those who answered)", "Q7.employment.0.Share %", "percent"),
    ("Q8", "Full-stack developers (% of those who answered)", "Q8.role.0.Share %", "percent"),
    ("Q9", "Median work experience (years)", "Q9.workexp.median", "number"),
    ("Q9", "Median years of coding", "Q9.yearscode.median", "number"),
    ("Q9", "Share with under 5 years of experience (%)", "Q9.workexp.share_under_5", "percent"),
    ("Q10", "Biggest organisation size (% of those who answered)", "Q10.table.0.Share %", "percent"),
    ("Q11", "Median job satisfaction", "Q11.median", "number"),
    ("Q11", "Mean job satisfaction", "Q11.mean", "number"),
    ("Q11", "Satisfied respondents (7 or more, %)", "Q11.share_7_plus", "percent"),
    ("Q12", "Median annual pay (USD)", "Q12.median", "money"),
    ("Q12", "Mean annual pay (USD)", "Q12.mean", "money"),
    ("Q13", "Median pay, highest country (USD)", "Q13.by_country.0.median", "money"),
    ("Q13", "Median pay, lowest country (USD)", "Q13.by_country_low.0.median", "money"),
    ("Q13", "Median pay, 20+ years of experience (USD)", "Q13.by_experience.4.median", "money"),
    ("Q14", "Most used language (% of those who answered)", "Q14.used.0.Share of respondents %", "percent"),
    ("Q16", "Respondents who use no AI tools (%)", "Q16.dont_use_share", "percent"),
    ("Q17", "Daily AI users (% of those who answered)", "Q17.daily_share", "percent"),
    ("Q17", "Heavy AI users, 2+ hours a day (%)", "Q17.heavy_share", "percent"),
    ("Q18", "Favourable towards AI (%)", "Q18.favorable_share", "percent"),
    ("Q18", "Trust AI with important work (%)", "Q18.trust_high_share", "percent"),
    ("Q18", "Mean sentiment score (1-5)", "Q18.sentiment_mean", "number"),
    ("Q20", "Satisfaction vs experience (Spearman rho)", "Q20.workexp.rho", "number"),
    ("Q20", "Satisfaction by employment (Kruskal-Wallis H)", "Q20.employment.h", "number"),
    ("Q20", "Respondents in the satisfaction test", "Q20.workexp.n", "number"),
    ("Q21", "Highest trust score by role (mean)", "Q21.trust_by_role.0.mean", "number"),
]


def main() -> int:
    with open(BEFORE, encoding="utf-8") as handle:
        before = json.load(handle)
    with open(AFTER, encoding="utf-8") as handle:
        after = json.load(handle)

    rows = []
    moved = 0
    for question, label, path, kind in METRICS:
        try:
            old = dig(before, path)
            new = dig(after, path)
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if isinstance(old, str) or isinstance(new, str):
            change = "changed" if str(old) != str(new) else "unchanged"
            delta = ""
        else:
            delta = round(float(new) - float(old), 4)
            change = "changed" if abs(delta) > 0.005 else "unchanged"
        if change == "changed":
            moved += 1
        rows.append(
            {
                "question": question,
                "label": label,
                "kind": kind,
                "before": old,
                "after": new,
                "delta": delta,
                "change": change,
            }
        )

    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)

    print(f"{moved} of {len(rows)} headline numbers changed\n")
    print(f"{'question':9s} {'metric':52s} {'before':>14s} {'after':>14s} {'delta':>12s}")
    for row in rows:
        print(
            f"{row['question']:9s} {row['label'][:52]:52s} "
            f"{str(row['before'])[:14]:>14s} {str(row['after'])[:14]:>14s} {str(row['delta'])[:12]:>12s}"
        )
    print(f"\nwritten {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
