"""Compute the answers to the Analysis Questions sheet from the data itself.

Run:  python scripts/answers.py

Writes docs/answers_data.json (every number, used to build the Arabic answers
document) and docs/figures/*.png (the charts used in it).

The cleaning here is the same pipeline the application performs, so every number
can be reproduced in the interface: text normalisation, unknown markers to
missing, type conversion, plausibility ranges, duplicate removal. No value is
imputed: each question is answered by the respondents who answered it.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app import is_text_column, CleaningPlan, apply_cleaning
from app import DARK_BG, DARK_PANEL, DARK_TEXT, DARK_MUTED, PALETTE
from app import frequency_table, multi_select_frequency
from app import duplicate_report, formatting_report, mixed_format_report
from app import analyse_columns, column_profile

DATA = os.path.join(ROOT, "data", "so_survey_2026.csv")
FIG_DIR = os.path.join(ROOT, "docs", "figures")
IMPUTE = "--impute" in sys.argv
OUT = os.path.join(ROOT, "docs", "answers_data.json" if IMPUTE else "answers_data_noimpute.json")

# The imputation plan fills high-missing categorical columns with this label.
# Questions about "the most common value" must not report that label as an answer,
# so it is dropped from frequency tables and group comparisons and reported
# separately as its own share.
REPORT_DROP = "Not stated"


def reportable(series: pd.Series) -> pd.Series:
    return series[series.astype(str) != REPORT_DROP]


def not_stated_share(series: pd.Series) -> float:
    return pct((series.astype(str) == REPORT_DROP).sum(), series.notna().sum())


AGE_BANDS = [
    "Under 18 years old", "18-24 years old", "25-34 years old", "35-44 years old",
    "45-54 years old", "55-64 years old", "65 years or older", "Prefer not to say",
]
AGE_MIDPOINT = {
    "Under 18 years old": 16, "18-24 years old": 21, "25-34 years old": 29.5,
    "35-44 years old": 39.5, "45-54 years old": 49.5, "55-64 years old": 59.5,
    "65 years or older": 68,
}
SENTIMENT_SCALE = {
    "Very unfavorable": 1, "Somewhat unfavorable": 2, "Neutral": 3,
    "Somewhat favorable": 4, "Very favorable": 5,
}
TRUST_SCALE = {
    "I do not trust it for most work tasks": 1,
    "I trust it for low-risk work tasks only": 2,
    "I trust it when I can easily verify the output": 3,
    "I trust it for many tasks, but not important work decisions": 4,
    "I trust it for many tasks, including important work decisions": 5,
}
DAILY_SCALE = {
    "<1 hour and not every day": 1, "<1 hour every day": 2,
    "1-2 hours/day": 3, "2-4 hours/day": 4, "4+ hours/day": 5,
}


def text_values(series: pd.Series) -> list[str]:
    """The distinct text values in a column, as strings, in a stable order.

    pandas 3 (and `future.infer_string`) can leave numbers and NaN inside a text
    column, and `sorted` then compares a str with a float and raises. Everything is
    turned into text first, so the sort is always between strings.
    """
    seen = {str(v).strip() for v in series.tolist() if pd.notna(v)}
    return sorted(seen)


def pct(part: float, whole: float) -> float:
    return round(float(part) / float(whole) * 100, 1) if whole else 0.0


def money(value: float) -> int:
    return int(round(float(value)))


def save_fig(fig, name: str) -> str:
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    return f"figures/{name}"


def dark_axes(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(DARK_PANEL)
    ax.set_title(title, color=DARK_TEXT, fontsize=12, pad=10)
    ax.set_xlabel(xlabel, color=DARK_MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=DARK_MUTED, fontsize=9)
    ax.tick_params(colors=DARK_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#2A2F3A")


def kruskal(df: pd.DataFrame, group_col: str, value_col: str) -> dict:
    from scipy import stats

    pair = df[[group_col, value_col]].dropna()
    groups = [g[value_col].values for _, g in pair.groupby(pair[group_col].astype(str)) if len(g) > 1]
    if len(groups) < 2:
        return {}
    h, p = stats.kruskal(*groups)
    return {"h": round(float(h), 2), "p": float(f"{p:.3g}"), "significant": bool(p < 0.05), "groups": len(groups)}


def spearman(df: pd.DataFrame, a: str, b: str) -> dict:
    from scipy import stats

    pair = df[[a, b]].dropna()
    if len(pair) < 10:
        return {}
    rho, p = stats.spearmanr(pair[a], pair[b])
    return {"rho": round(float(rho), 3), "p": float(f"{p:.3g}"), "n": int(len(pair)), "significant": bool(p < 0.05)}


def main() -> int:
    os.makedirs(FIG_DIR, exist_ok=True)
    raw = pd.read_csv(DATA)
    answers: dict = {}

    # ---------------------------------------------------------------- Q1 / Q2
    profile_raw = column_profile(raw)
    raw_columns = raw.columns.tolist()

    missing_raw = (
        pd.DataFrame({"column": raw.columns, "missing": raw.isna().sum().values})
        .assign(percent=lambda d: (d["missing"] / len(raw) * 100).round(1))
        .sort_values("missing", ascending=False)
        .reset_index(drop=True)
    )

    # ---------------------------------------------------------------- Q3 / Q4
    ids = ["ResponseId"]
    dups = duplicate_report(raw, ids)
    dup_suffix = int(raw["ResponseId"].astype(str).str.endswith("_DUP").sum())
    formatting = formatting_report(
        raw, [c for c in raw.columns if is_text_column(raw[c]) and c != "ResponseId"
              and profile_raw.set_index("Column").loc[c, "Detected role"] != "multi-select"]
    )

    # ---------------------------------------------------------------- cleaning
    plan = CleaningPlan(
        normalise_text=True,
        case_mode="canonical",
        unknown_markers=["unknown", "n/a", "not specified"],
        auto_convert_types=True,
        drop_duplicates=True,
        domain_rules={
            "WorkExp": (0, 60),
            "YearsCode": (0, 70),
            "ConvertedCompYearly": (1, 5_000_000),
        },
        outlier_action="none",
    )
    clean, cleaning_log = apply_cleaning(raw, plan, profile_raw)

    # Age is a banded column: keep only the eight real bands.
    age_before = clean["Age"].copy()
    age_valid = clean["Age"].isin(AGE_BANDS)
    age_invalid_values = sorted(age_before[~age_valid].dropna().astype(str).unique().tolist())
    clean.loc[~age_valid, "Age"] = np.nan
    clean["age_midpoint"] = clean["Age"].map(AGE_MIDPOINT)
    clean["sentiment_score"] = clean["AISentiment"].map(SENTIMENT_SCALE)
    clean["trust_score"] = clean["AITrust"].map(TRUST_SCALE)
    clean["ai_daily_score"] = clean["AIDaily"].map(DAILY_SCALE)

    # Near-duplicates are removed after exact duplicates, on all non-id columns.
    near = duplicate_report(clean, ids)
    compare = [c for c in clean.columns if c not in ids and c not in
               ("age_midpoint", "sentiment_score", "trust_score", "ai_daily_score")]
    filled = clean[compare].notna().sum(axis=1)
    near_mask = clean[compare].duplicated(keep="first") & (filled >= 5)
    near_removed = int(near_mask.sum())
    clean = clean[~near_mask].reset_index(drop=True)

    # Optional: fill every column the imputation rules can defend, each with a
    # recorded reason. Without --impute the answers are computed on the people
    # who answered, which is the other defensible choice.
    imputation_records: list[dict] = []
    imputation_summary: dict = {}
    if IMPUTE:
        from app import apply_imputation, build_imputation_plan, plan_summary

        derived = [c for c in ("age_midpoint", "sentiment_score", "trust_score", "ai_daily_score") if c in clean.columns]
        imputation_plan = build_imputation_plan(clean.drop(columns=derived))
        clean, impute_log = apply_imputation(clean, imputation_plan)
        imputation_records = imputation_plan.to_dict(orient="records")
        imputation_summary = plan_summary(imputation_plan)

    answers["Q1"] = {
        "rows_raw": int(len(raw)),
        "columns_raw": int(len(raw_columns)),
        "rows_clean": int(len(clean)),
        "columns_clean": int(len(clean.columns)),
        "rows_removed": int(len(raw) - len(clean)),
        "duplicates_exact": dups["exact_count"],
        "duplicates_near": near_removed,
        "columns": raw_columns,
        "numeric_columns": analyse_columns(clean)["numeric"],
        "categorical_columns": analyse_columns(clean)["categorical"],
    }

    answers["Q2"] = {
        "table": missing_raw.to_dict(orient="records"),
        "worst": missing_raw.head(6).to_dict(orient="records"),
        "best": missing_raw.tail(3).to_dict(orient="records"),
        "columns_with_missing": int((missing_raw["missing"] > 0).sum()),
        "overall_cells_missing_pct": round(float(raw.isna().mean().mean() * 100), 2),
        # Measured on the real survey columns only: the derived score columns
        # (age_midpoint, sentiment_score, trust_score, ai_daily_score) are helpers
        # computed from answers, so a blank there is not a blank in the data.
        "clean_overall_missing_pct": round(
            float(clean[[c for c in clean.columns if c not in
                         ("age_midpoint", "sentiment_score", "trust_score", "ai_daily_score")]]
                  .isna().mean().mean() * 100), 2),
        "clean_missing_cells": int(
            clean[[c for c in clean.columns if c not in
                   ("age_midpoint", "sentiment_score", "trust_score", "ai_daily_score")]]
            .isna().sum().sum()),
    }

    answers["Q3"] = {
        "exact": dups["exact_count"],
        "exact_after_normalisation": int(len(raw) - len(clean) - near_removed),
        "exact_rows_involved": int(raw.duplicated(keep=False).sum()),
        "near": near_removed,
        "dup_suffix_rows": dup_suffix,
        "compared_columns": len(dups["compared_columns"]),
        "rows_after": int(len(clean)),
    }

    answers["Q4"] = {
        "table": formatting.to_dict(orient="records"),
        "columns_affected": int(formatting["Needs cleaning"].sum()),
        "cells_with_extra_spaces": int(formatting["Values with extra spaces"].sum()),
        "mixed_format": mixed_format_report(raw).to_dict(orient="records"),
    }

    # ---------------------------------------------------------------- Q5
    workexp_invalid = int(raw["WorkExp"].astype(str).str.strip().pipe(
        lambda s: pd.to_numeric(s, errors="coerce").pipe(lambda n: ((n < 0) | (n > 60)).sum())
    ))
    years_invalid = int(pd.to_numeric(raw["YearsCode"].astype(str).str.strip(), errors="coerce").pipe(
        lambda n: ((n < 0) | (n > 70)).sum()
    ))
    comp_numeric = pd.to_numeric(raw["ConvertedCompYearly"].astype(str).str.strip(), errors="coerce")
    comp_invalid = int(((comp_numeric <= 0) | (comp_numeric > 5_000_000)).sum())
    age_invalid_mask = ~raw["Age"].isna() & ~raw["Age"].isin(AGE_BANDS)
    age_invalid_count = int(age_invalid_mask.sum())
    age_invalid_values = text_values(raw.loc[age_invalid_mask, "Age"])

    answers["Q5"] = {
        "age": {
            "invalid_count": age_invalid_count,
            "values": age_invalid_values,
            "note": "Age is a banded column, so a bare number is not a valid answer.",
        },
        "workexp": {
            "invalid_count": workexp_invalid,
            "values": sorted(float(v) for v in pd.to_numeric(raw["WorkExp"].astype(str).str.strip(), errors="coerce")
                             .dropna().pipe(lambda s: s[(s < 0) | (s > 60)]).unique().tolist()),
        },
        "yearscode": {
            "invalid_count": years_invalid,
            "values": sorted(float(v) for v in pd.to_numeric(raw["YearsCode"].astype(str).str.strip(), errors="coerce")
                             .dropna().pipe(lambda s: s[(s < 0) | (s > 70)]).unique().tolist()),
            "text_values": text_values(raw["YearsCode"].astype(str).str.strip()
                                       [pd.to_numeric(raw["YearsCode"].astype(str).str.strip(), errors="coerce").isna()]),
        },
        "converted_comp": {
            "invalid_count": comp_invalid,
            "values": sorted(float(v) for v in comp_numeric.dropna().pipe(lambda s: s[(s <= 0) | (s > 5_000_000)]).unique().tolist()),
            "text_values": text_values(raw["ConvertedCompYearly"].astype(str).str.strip()[comp_numeric.isna()]),
        },
    }

    # ---------------------------------------------------------------- Q6-Q11
    age_counts = frequency_table(reportable(clean["Age"]), 10)
    country_counts = frequency_table(reportable(clean["Country"]), 12)
    education_counts = frequency_table(reportable(clean["Education"]), 10)
    employment_counts = frequency_table(reportable(clean["Employment"]), 10)
    role_counts = frequency_table(reportable(clean["Role"]), 12)
    industry_counts = frequency_table(reportable(clean["Industry"]), 10)
    orgsize_counts = frequency_table(reportable(clean["OrgSize"]), 10)
    jobsat = clean["JobSat"].dropna()

    answers["Q6"] = {
        "age": age_counts.to_dict(orient="records"),
        "country": country_counts.to_dict(orient="records"),
        "country_count": int(clean["Country"].nunique()),
        "answered_age": int(clean["Age"].notna().sum()),
        "not_stated_age": not_stated_share(clean["Age"]),
        "not_stated_country": not_stated_share(clean["Country"]),
        "answered_country": int(clean["Country"].notna().sum()),
    }
    answers["Q7"] = {
        "education": education_counts.to_dict(orient="records"),
        "employment": employment_counts.to_dict(orient="records"),
        "answered_education": int(clean["Education"].notna().sum()),
        "answered_employment": int(clean["Employment"].notna().sum()),
        "not_stated_role": not_stated_share(clean["Role"]),
        "not_stated_industry": not_stated_share(clean["Industry"]),
    }
    answers["Q8"] = {
        "role": role_counts.to_dict(orient="records"),
        "industry": industry_counts.to_dict(orient="records"),
        "role_count": int(clean["Role"].nunique()),
        "industry_count": int(clean["Industry"].nunique()),
    }

    workexp = clean["WorkExp"].dropna()
    years = clean["YearsCode"].dropna()
    answers["Q9"] = {
        "workexp": {
            "n": int(workexp.count()), "mean": round(float(workexp.mean()), 2),
            "median": round(float(workexp.median()), 2), "std": round(float(workexp.std()), 2),
            "min": float(workexp.min()), "max": float(workexp.max()),
            "q1": round(float(workexp.quantile(0.25)), 2), "q3": round(float(workexp.quantile(0.75)), 2),
            "share_under_5": pct((workexp < 5).sum(), len(workexp)),
        },
        "yearscode": {
            "n": int(years.count()), "mean": round(float(years.mean()), 2),
            "median": round(float(years.median()), 2), "std": round(float(years.std()), 2),
            "min": float(years.min()), "max": float(years.max()),
            "q1": round(float(years.quantile(0.25)), 2), "q3": round(float(years.quantile(0.75)), 2),
        },
        "gap": round(float(years.median() - workexp.median()), 2),
        "correlation": spearman(clean, "WorkExp", "YearsCode"),
    }

    answers["Q10"] = {
        "table": orgsize_counts.to_dict(orient="records"),
        "answered": int(clean["OrgSize"].notna().sum()),
        "not_stated": not_stated_share(clean["OrgSize"]),
    }

    answers["Q11"] = {
        "n": int(jobsat.count()),
        "mean": round(float(jobsat.mean()), 2),
        "median": round(float(jobsat.median()), 2),
        "mode": float(jobsat.mode().iloc[0]) if not jobsat.mode().empty else None,
        "std": round(float(jobsat.std()), 2),
        "distribution": [
            {"score": int(score), "count": int(count),
             "percent": pct(count, jobsat.count())}
            for score, count in jobsat.value_counts().sort_index().items()
        ],
        "share_7_plus": pct((jobsat >= 7).sum(), len(jobsat)),
        "share_5_or_less": pct((jobsat <= 5).sum(), len(jobsat)),
    }

    # ---------------------------------------------------------------- Q12/Q13
    comp = clean["ConvertedCompYearly"].dropna()
    trimmed = comp[(comp >= comp.quantile(0.01)) & (comp <= comp.quantile(0.99))]
    answers["Q12"] = {
        "n": int(comp.count()),
        "median": money(comp.median()),
        "mean": money(comp.mean()),
        "mean_trimmed": money(trimmed.mean()),
        "median_trimmed": money(trimmed.median()),
        "q1": money(comp.quantile(0.25)),
        "q3": money(comp.quantile(0.75)),
        "p90": money(comp.quantile(0.90)),
        "p99": money(comp.quantile(0.99)),
        "max": money(comp.max()),
        "mean_median_ratio": round(float(comp.mean() / comp.median()), 2),
        "missing": int(clean["ConvertedCompYearly"].isna().sum()),
    }

    def comp_by(column: str, min_rows: int = 50) -> list[dict]:
        grouped = clean[[column, "ConvertedCompYearly"]].dropna()
        grouped = grouped[grouped[column].astype(str) != REPORT_DROP]
        result = (
            grouped.groupby(column)["ConvertedCompYearly"]
            .agg(["count", "median", "mean"])
            .query("count >= @min_rows")
            .sort_values("median", ascending=False)
        )
        return [
            {
                "group": str(index),
                "n": int(row["count"]),
                "median": money(row["median"]),
                "mean": money(row["mean"]),
            }
            for index, row in result.iterrows()
        ]

    exp_bucket = pd.cut(clean["WorkExp"], bins=[-0.1, 2, 5, 10, 20, 100],
                        labels=["0-2", "3-5", "6-10", "11-20", "20+"])
    clean_exp = clean.assign(workexp_bucket=exp_bucket)
    exp_rows = (
        clean_exp[["workexp_bucket", "ConvertedCompYearly"]].dropna()
        .groupby("workexp_bucket", observed=True)["ConvertedCompYearly"]
        .agg(["count", "median", "mean"])
    )
    answers["Q13"] = {
        "by_country": comp_by("Country", 60)[:10],
        "by_country_low": list(reversed(comp_by("Country", 60)))[:5],
        "by_role": comp_by("Role", 40)[:10],
        "by_experience": [
            {"group": str(index), "n": int(row["count"]),
             "median": money(row["median"]), "mean": money(row["mean"])}
            for index, row in exp_rows.iterrows()
        ],
        "country_count_compared": int(clean["Country"].nunique()),
    }

    # ---------------------------------------------------------------- Q14/Q15
    langs_used = multi_select_frequency(clean, "LanguagesHaveWorkedWith", 15)
    langs_want = multi_select_frequency(clean, "LanguagesWantToWorkWith", 15)
    # Shares for every option, not only the fifteen shown in the tables, so a
    # language that is rare in one list is not reported as 0%.
    used_all = multi_select_frequency(clean, "LanguagesHaveWorkedWith", 400)
    want_all = multi_select_frequency(clean, "LanguagesWantToWorkWith", 400)
    used_map = dict(zip(used_all["Option"], used_all["Share of respondents %"]))
    want_map = dict(zip(want_all["Option"], want_all["Share of respondents %"]))
    gaps = [
        {
            "language": language,
            "used": used_map.get(language, 0.0),
            "wanted": want_map.get(language, 0.0),
            "gap": round(want_map.get(language, 0.0) - used_map.get(language, 0.0), 1),
        }
        for language in sorted(set(used_map) | set(want_map))
        if max(used_map.get(language, 0.0), want_map.get(language, 0.0)) >= 5.0
    ]
    answers["Q14"] = {
        "used": langs_used.to_dict(orient="records"),
        "wanted": langs_want.to_dict(orient="records"),
        "answered_used": int(clean["LanguagesHaveWorkedWith"].notna().sum()),
        "answered_wanted": int(clean["LanguagesWantToWorkWith"].notna().sum()),
        "gaps": sorted(gaps, key=lambda r: r["gap"], reverse=True)[:6],
    }

    answers["Q15"] = {
        "databases": multi_select_frequency(clean, "DatabasesHaveWorkedWith", 10).to_dict(orient="records"),
        "cloud": multi_select_frequency(clean, "CloudPlatHaveWorkedWith", 10).to_dict(orient="records"),
        "frameworks": multi_select_frequency(clean, "WebFrameworkHaveWorkedWith", 10).to_dict(orient="records"),
        "ides": multi_select_frequency(clean, "DevIDEHaveWorkedWith", 10).to_dict(orient="records"),
    }

    # ---------------------------------------------------------------- Q16-Q19
    ai_select = multi_select_frequency(clean, "AISelect", 10)
    dont_use = int(clean["AISelect"].astype(str).str.contains("don’t use AI tools", na=False).sum())
    answers["Q16"] = {
        "table": ai_select.to_dict(orient="records"),
        "answered": int(reportable(clean["AISelect"]).notna().sum()),
        "dont_use_share": pct(dont_use, reportable(clean["AISelect"]).notna().sum()),
        "options_total": int(reportable(clean["AISelect"]).dropna().astype(str).str.split(";").explode().str.strip().nunique()),
    }
    # The "Not stated" label is a non-answer, not an answer: every share below is over
    # the people who actually answered the question.
    daily_values = reportable(clean["AIDaily"])
    daily_answered = daily_values.notna().sum()
    not_every_day = int((clean["AIDaily"] == "<1 hour and not every day").sum())
    every_day = int(clean["AIDaily"].isin(["<1 hour every day", "1-2 hours/day", "2-4 hours/day", "4+ hours/day"]).sum())
    answers["Q17"] = {
        "table": frequency_table(daily_values, 10).to_dict(orient="records"),
        "answered": int(daily_answered),
        "daily_share": pct(every_day, daily_answered),
        "not_every_day_share": pct(not_every_day, daily_answered),
        "mode": "4+ hours/day",
        "mode_share": pct(int((clean["AIDaily"] == "4+ hours/day").sum()), daily_answered),
        "score_mean": round(float(clean["ai_daily_score"].dropna().mean()), 2),
        "heavy_share": pct((clean["ai_daily_score"] >= 4).sum(), clean["ai_daily_score"].notna().sum()),
    }
    answers["Q18"] = {
        "sentiment": frequency_table(reportable(clean["AISentiment"]), 10).to_dict(orient="records"),
        "trust": frequency_table(reportable(clean["AITrust"]), 10).to_dict(orient="records"),
        "sentiment_mean": round(float(clean["sentiment_score"].dropna().mean()), 2),
        "trust_mean": round(float(clean["trust_score"].dropna().mean()), 2),
        "favorable_share": pct(clean["sentiment_score"].isin([4, 5]).sum(), clean["sentiment_score"].notna().sum()),
        "unfavorable_share": pct(clean["sentiment_score"].isin([1, 2]).sum(), clean["sentiment_score"].notna().sum()),
        "trust_high_share": pct(clean["trust_score"].isin([4, 5]).sum(), clean["trust_score"].notna().sum()),
        "trust_low_share": pct(clean["trust_score"].isin([1, 2]).sum(), clean["trust_score"].notna().sum()),
        "correlation_sentiment_trust": spearman(clean, "sentiment_score", "trust_score"),
    }
    answers["Q19"] = {
        "table": multi_select_frequency(clean, "AIWorkCurrentlyUse", 12).to_dict(orient="records"),
        "answered": int(reportable(clean["AIWorkCurrentlyUse"]).notna().sum()),
    }

    # ---------------------------------------------------------------- Q20/Q21
    jobsat_workexp = spearman(clean, "JobSat", "WorkExp")
    jobsat_years = spearman(clean, "JobSat", "YearsCode")
    comparable = clean[clean["Employment"].astype(str) != REPORT_DROP]
    jobsat_employment = kruskal(comparable, "Employment", "JobSat")
    jobsat_country = kruskal(comparable, "Country", "JobSat")
    emp_means = (
        clean[clean["Employment"].astype(str) != REPORT_DROP][["Employment", "JobSat"]].dropna()
        .groupby("Employment")["JobSat"].agg(["count", "mean", "median"])
        .query("count >= 50").sort_values("mean", ascending=False).round(2)
    )
    country_means = (
        clean[clean["Country"].astype(str) != REPORT_DROP][["Country", "JobSat"]].dropna()
        .groupby("Country")["JobSat"].agg(["count", "mean"])
        .query("count >= 80").sort_values("mean", ascending=False).round(2)
    )
    answers["Q20"] = {
        "workexp": jobsat_workexp,
        "yearscode": jobsat_years,
        "employment": jobsat_employment,
        "country": jobsat_country,
        "employment_means": [
            {"group": str(i), "n": int(r["count"]), "mean": float(r["mean"]), "median": float(r["median"])}
            for i, r in emp_means.iterrows()
        ],
        "country_means": [
            {"group": str(i), "n": int(r["count"]), "mean": float(r["mean"])}
            for i, r in country_means.iterrows()
        ],
    }

    def score_by(score_col: str, group_col: str, min_rows: int = 50) -> list[dict]:
        grouped = clean[[group_col, score_col]].dropna()
        grouped = grouped[grouped[group_col].astype(str) != REPORT_DROP]
        table = grouped.groupby(group_col)[score_col].agg(["count", "mean"]).query("count >= @min_rows")
        return [
            {"group": str(i), "n": int(r["count"]), "mean": round(float(r["mean"]), 2)}
            for i, r in table.sort_values("mean", ascending=False).iterrows()
        ]

    answers["Q21"] = {
        "trust_by_employment": score_by("trust_score", "Employment"),
        "trust_by_role": score_by("trust_score", "Role", 40)[:10],
        "sentiment_by_employment": score_by("sentiment_score", "Employment"),
        "sentiment_by_role": score_by("sentiment_score", "Role", 40)[:10],
        "trust_employment_test": kruskal(clean, "Employment", "trust_score"),
        "trust_role_test": kruskal(clean, "Role", "trust_score"),
        "sentiment_employment_test": kruskal(clean, "Employment", "sentiment_score"),
    }

    # ---------------------------------------------------------------- Q22
    answers["Q22"] = {
        "candidates": {
            "experience_short": {
                "median_workexp": answers["Q9"]["workexp"]["median"],
                "median_yearscode": answers["Q9"]["yearscode"]["median"],
                "under_5_share": answers["Q9"]["workexp"]["share_under_5"],
            },
            "ai_adoption": {
                "daily_share": answers["Q17"]["daily_share"],
                "favorable_share": answers["Q18"]["favorable_share"],
                "trust_high_share": answers["Q18"]["trust_high_share"],
                "top_use": answers["Q19"]["table"][0] if answers["Q19"]["table"] else None,
            },
            "pay_skew": {
                "median": answers["Q12"]["median"],
                "mean": answers["Q12"]["mean"],
                "ratio": answers["Q12"]["mean_median_ratio"],
                "top_country": answers["Q13"]["by_country"][0] if answers["Q13"]["by_country"] else None,
                "bottom_country": answers["Q13"]["by_country"][-1] if answers["Q13"]["by_country"] else None,
            },
            "satisfaction": {
                "median": answers["Q11"]["median"],
                "mean": answers["Q11"]["mean"],
                "share_7_plus": answers["Q11"]["share_7_plus"],
                "employment_test": jobsat_employment,
                "workexp_test": jobsat_workexp,
            },
        }
    }

    answers["imputation"] = {
        "applied": IMPUTE,
        "summary": imputation_summary,
        "plan": imputation_records,
    }
    answers["cleaning_log"] = cleaning_log
    answers["dataset"] = {
        "file": "so_survey_2026.csv",
        "source": "Stack Overflow Developer Survey 2026 - Student Dataset sheet",
        "rows_raw": int(len(raw)),
        "rows_clean": int(len(clean)),
    }

    # ---------------------------------------------------------------- figures
    figures = {}

    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=DARK_BG)
    top = missing_raw.head(15)
    ax.barh(top["column"][::-1], top["percent"][::-1], color=PALETTE[1])
    dark_axes(ax, "Missing values by column (%)", "Missing %")
    figures["missing"] = save_fig(fig, "missing.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor=DARK_BG)
    axes[0].barh(age_counts["Value"][::-1], age_counts["Count"][::-1], color=PALETTE[0])
    dark_axes(axes[0], "Age groups", "Respondents")
    axes[1].barh(country_counts["Value"].head(10)[::-1], country_counts["Count"].head(10)[::-1], color=PALETTE[5])
    dark_axes(axes[1], "Top 10 countries", "Respondents")
    figures["demographics"] = save_fig(fig, "demographics.png")

    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=DARK_BG)
    clipped = comp[(comp <= comp.quantile(0.99)) & (comp > 0)]
    # Bins must be spaced on the log scale too, otherwise one bin swallows
    # everything below 10,000 and the chart says nothing.
    bins = np.logspace(np.log10(clipped.min()), np.log10(clipped.max()), 55)
    ax.hist(clipped, bins=bins, color=PALETTE[4], edgecolor=DARK_BG)
    ax.set_xscale("log")
    dark_axes(ax, "Annual converted compensation (log scale, 99th percentile shown)", "USD", "Respondents")
    figures["compensation"] = save_fig(fig, "compensation.png")

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=DARK_BG)
    top_used = langs_used.head(10).iloc[::-1]
    ax.barh(top_used["Option"], top_used["Share of respondents %"], color=PALETTE[6])
    dark_axes(ax, "Most used programming languages (% of respondents)", "%")
    figures["languages"] = save_fig(fig, "languages.png")

    fig, ax = plt.subplots(figsize=(8, 4), facecolor=DARK_BG)
    distribution = pd.Series({int(row["score"]): row["count"] for row in answers["Q11"]["distribution"]})
    ax.bar(distribution.index.astype(str), distribution.values, color=PALETTE[9])
    dark_axes(ax, "Job satisfaction (0-10)", "Score", "Respondents")
    figures["jobsat"] = save_fig(fig, "jobsat.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=DARK_BG)
    sentiment = pd.DataFrame(answers["Q18"]["sentiment"])
    axes[0].barh(sentiment["Value"][::-1], sentiment["Count"][::-1], color=PALETTE[2])
    dark_axes(axes[0], "Sentiment toward AI", "Respondents")
    trust = pd.DataFrame(answers["Q18"]["trust"]).head(6)
    axes[1].barh([v[:34] for v in trust["Value"]][::-1], trust["Count"][::-1], color=PALETTE[3])
    dark_axes(axes[1], "Trust in AI", "Respondents")
    figures["ai"] = save_fig(fig, "ai.png")

    answers["figures"] = figures

    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(answers, handle, ensure_ascii=False, indent=2)

    print(f"rows {len(raw)} -> {len(clean)}  (removed {len(raw)-len(clean)})")
    print(f"Q2 missing worst: {[ (r['column'], r['percent']) for r in answers['Q2']['worst'] ]}")
    print(f"Q3 exact {answers['Q3']['exact']} near {answers['Q3']['near']} dup-suffix {answers['Q3']['dup_suffix_rows']}")
    print(f"Q5 age {age_invalid_count} workexp {workexp_invalid} years {years_invalid} comp {comp_invalid}")
    print(f"Q9 workexp median {answers['Q9']['workexp']['median']} years median {answers['Q9']['yearscode']['median']}")
    print(f"Q11 jobsat median {answers['Q11']['median']} mean {answers['Q11']['mean']}")
    print(f"Q12 comp median {answers['Q12']['median']} mean {answers['Q12']['mean']}")
    print(f"Q17 daily {answers['Q17']['daily_share']}  Q18 favorable {answers['Q18']['favorable_share']}")
    print(f"Q20 workexp rho {answers['Q20']['workexp']} employment {answers['Q20']['employment']}")
    print(f"written {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
