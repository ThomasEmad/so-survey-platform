"""Deep profiling of the injected data-quality issues.

Prints every number the cleaning answers (Q2-Q5) depend on, so the app's own
detection can be compared against the instructor's notes sheet.
"""
import re
import pandas as pd
import numpy as np

SRC = "/downloads/sheet-00cec1fd.xlsx"

df = pd.read_excel(SRC, sheet_name="Student Dataset", header=0)
print("shape", df.shape)

print("\n=== Q2 missing ===")
miss = df.isna().sum()
for c in df.columns:
    print(f"{c:28s} {miss[c]:6d}  {miss[c]/len(df)*100:5.2f}%")

print("\n=== Q3 duplicates ===")
print("exact dup rows (all cols):", df.duplicated().sum())
print("dup on all except ResponseId:", df.drop(columns=["ResponseId"]).duplicated().sum())
suffix = df["ResponseId"].astype(str).str.contains("_DUP")
print("ResponseId containing _DUP:", suffix.sum())
print("sample:", df.loc[suffix, "ResponseId"].head(5).tolist())
# after dropping exact dupes, how many near-dupes remain?
d2 = df.drop_duplicates()
print("after drop exact:", d2.shape, "dup on all-except-id:", d2.drop(columns=["ResponseId"]).duplicated().sum())

print("\n=== Q4 formatting ===")
text_cols = [c for c in df.columns if df[c].dtype == object and c != "ResponseId"]
for c in text_cols:
    s = df[c].dropna().astype(str)
    lead = (s != s.str.strip()).sum()
    collapsed = (s.str.strip() != s.str.strip().str.replace(r"\s+", " ", regex=True)).sum()
    norm = s.str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
    groups = norm.groupby(norm).size()
    mixed = int((groups > 1).sum())
    print(f"{c:28s} leading/trailing={lead:4d} multi-space={collapsed:3d} case-variant-groups={mixed:3d} raw_unique={s.nunique():4d} norm_unique={norm.nunique():4d}")

print("\n=== Q5 invalid values ===")
print("Age values:", sorted(df["Age"].dropna().astype(str).unique()))
VALID_AGE = {"Under 18 years old", "18-24 years old", "25-34 years old", "35-44 years old",
             "45-54 years old", "55-64 years old", "65 years or older", "Prefer not to say"}
bad_age = df["Age"].dropna().astype(str)
bad_age = bad_age[~bad_age.str.strip().str.lower().isin({v.lower() for v in VALID_AGE})]
print("Age invalid:", len(bad_age), bad_age.value_counts().to_dict())

print("\nYearsCode unique:", sorted(df["YearsCode"].dropna().astype(str).unique())[:100])
print("\nWorkExp unique:", sorted(df["WorkExp"].dropna().astype(str).unique())[:100])
print("\nCompensation stats:", df["Compensation"].describe().to_dict())
print("ConvertedCompYearly non-numeric:", df["ConvertedCompYearly"].dropna().astype(str)[
    ~df["ConvertedCompYearly"].dropna().astype(str).str.strip().str.replace(r"\.", "", regex=True).str.isdigit()].unique())
print("JobSat values:", sorted(df["JobSat"].dropna().astype(str).unique()))
