"""Exploratory data analysis: frequencies, grouping, correlation, relationships."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MULTI_SELECT_SEPARATOR


def frequency_table(series: pd.Series, top_n: int = 20, dropna: bool = True) -> pd.DataFrame:
    """Value counts with share and a running cumulative share."""
    values = series.dropna() if dropna else series
    counts = values.astype(str).value_counts().head(top_n)
    total = max(len(values), 1)
    table = pd.DataFrame(
        {
            "Value": counts.index.astype(str),
            "Count": counts.values,
        }
    )
    table["Share %"] = (table["Count"] / total * 100).round(2)
    table["Cumulative %"] = table["Share %"].cumsum().round(2)
    return table.reset_index(drop=True)


def groupby_aggregate(
    df: pd.DataFrame,
    by: str | list[str],
    target: str | None = None,
    aggs: list[str] | None = None,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Group rows and aggregate.

    With a numeric target the result is a mean/sum/... per group; without one it
    is a simple row count per group.
    """
    aggs = aggs or (["mean", "median", "count"] if target else ["count"])
    if target is None:
        result = df.groupby(by, dropna=False).size().reset_index(name="Rows")
        result = result.sort_values("Rows", ascending=False)
    else:
        if not pd.api.types.is_numeric_dtype(df[target]):
            raise ValueError(f"'{target}' is not numeric, so it cannot be aggregated.")
        usable = [a for a in aggs if a in {"mean", "median", "sum", "min", "max", "std", "count"}]
        result = (
            df.groupby(by, dropna=False)[target]
            .agg(usable)
            .reset_index()
            .sort_values(usable[0], ascending=False)
        )
        for col in result.columns:
            if result[col].dtype.kind == "f":
                result[col] = result[col].round(2)
    if top_n:
        result = result.head(top_n)
    return result.reset_index(drop=True)


def correlation_matrix(
    df: pd.DataFrame, columns: list[str] | None = None, method: str = "pearson"
) -> pd.DataFrame:
    """Correlation matrix of numeric columns."""
    columns = columns or df.select_dtypes("number").columns.tolist()
    columns = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(columns) < 2:
        raise ValueError("Correlation needs at least two numeric columns.")
    return df[columns].corr(method=method, numeric_only=True).round(3)


def top_correlations(
    df: pd.DataFrame, columns: list[str] | None = None, method: str = "pearson", n: int = 10
) -> pd.DataFrame:
    """The strongest column pairs, ignoring the diagonal."""
    corr = correlation_matrix(df, columns, method)
    pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = corr.iloc[i, j]
            if pd.notna(value):
                pairs.append(
                    {"Column A": cols[i], "Column B": cols[j], "Correlation": round(float(value), 3)}
                )
    table = pd.DataFrame(pairs)
    if table.empty:
        return table
    table["Strength"] = table["Correlation"].abs()
    return table.sort_values("Strength", ascending=False).drop(columns="Strength").head(n).reset_index(drop=True)


def multi_select_frequency(
    df: pd.DataFrame, column: str, top_n: int = 15, separator: str = MULTI_SELECT_SEPARATOR
) -> pd.DataFrame:
    """Count each option inside a multi-select column.

    One cell can hold 'Python;SQL;Rust'; each option is counted once per
    respondent, so the percentages are 'share of respondents who use it'.
    """
    values = df[column].dropna().astype(str)
    # The imputation plan fills a skipped multi-select with a label. It is not an
    # option anybody chose, so it is counted separately and kept out of the shares.
    label = "Not stated"
    label_rows = int((values.str.strip().str.lower() == label.lower()).sum())
    values = values[values.str.strip().str.lower() != label.lower()]
    if values.empty:
        return pd.DataFrame(columns=["Option", "Count", "Share of respondents %"])
    exploded = (
        values.str.split(separator)
        .explode()
        .str.strip()
        .replace("", np.nan)
        .dropna()
    )
    counts = exploded.value_counts().head(top_n)
    respondents = len(values)
    table = pd.DataFrame(
        {
            "Option": counts.index,
            "Count": counts.values,
            "Share of respondents %": (counts.values / respondents * 100).round(2),
        }
    )
    return table.reset_index(drop=True)


def crosstab_table(
    df: pd.DataFrame, row_col: str, col_col: str, normalise: bool = True
) -> pd.DataFrame:
    """Cross-tabulation of two categorical columns."""
    table = pd.crosstab(df[row_col], df[col_col], dropna=True)
    if normalise and table.size:
        return (table.div(table.sum(axis=1), axis=0) * 100).round(2)
    return table


def relationship_summary(
    df: pd.DataFrame, x: str, y: str
) -> dict:
    """Describe the relationship between two columns with a suitable test.

    numeric vs numeric -> Pearson and Spearman correlation
    categorical vs numeric -> group means plus Kruskal-Wallis (or ANOVA) test
    categorical vs categorical -> chi-square test of independence
    """
    numeric_x = pd.api.types.is_numeric_dtype(df[x])
    numeric_y = pd.api.types.is_numeric_dtype(df[y])
    pair = df[[x, y]].dropna()
    result: dict = {"x": x, "y": y, "rows_used": int(len(pair))}

    if len(pair) < 10:
        result["note"] = "Not enough complete rows for a reliable test."
        return result

    try:
        from scipy import stats
    except Exception:  # pragma: no cover - scipy ships with seaborn/pandas stacks
        stats = None

    if numeric_x and numeric_y:
        result["type"] = "numeric vs numeric"
        result["pearson"] = round(float(pair[x].corr(pair[y], method="pearson")), 4)
        result["spearman"] = round(float(pair[x].corr(pair[y], method="spearman")), 4)
        if stats is not None:
            rho, p = stats.spearmanr(pair[x], pair[y])
            result["p_value"] = float(f"{p:.3g}") if p == p else None
        result["interpretation"] = _strength(result["pearson"])
        return result

    if numeric_x != numeric_y:
        cat, num = (y, x) if numeric_x else (x, y)
        result["type"] = "categorical vs numeric"
        groups = [g[num].dropna().values for _, g in pair.groupby(pair[cat].astype(str)) if len(g) > 1]
        summary = (
            pair.groupby(pair[cat].astype(str))[num]
            .agg(["count", "mean", "median"])
            .round(2)
            .sort_values("mean", ascending=False)
        )
        result["group_means"] = summary.reset_index().rename(columns={"index": cat})
        result["highest_mean_group"] = str(summary.index[0]) if len(summary) else None
        result["lowest_mean_group"] = str(summary.index[-1]) if len(summary) else None
        result["mean_gap"] = (
            round(float(summary["mean"].iloc[0] - summary["mean"].iloc[-1]), 2)
            if len(summary) > 1
            else 0.0
        )
        if stats is not None and len(groups) >= 2:
            try:
                h, p = stats.kruskal(*groups)
                result["test"] = "Kruskal-Wallis"
                result["p_value"] = float(f"{p:.3g}")
                result["significant"] = bool(p < 0.05)
            except Exception:
                pass
        return result

    result["type"] = "categorical vs categorical"
    table = pd.crosstab(pair[x].astype(str), pair[y].astype(str))
    if stats is not None and table.size:
        chi2, p, dof, _ = stats.chi2_contingency(table)
        result["test"] = "Chi-square"
        result["chi2"] = round(float(chi2), 2)
        result["dof"] = int(dof)
        result["p_value"] = float(f"{p:.3g}")
        result["significant"] = bool(p < 0.05)
    result["crosstab"] = table
    return result


def _strength(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 0.7:
        return "strong"
    if magnitude >= 0.4:
        return "moderate"
    if magnitude >= 0.2:
        return "weak"
    return "very weak"


def numeric_profile(df: pd.DataFrame, column: str) -> dict:
    """Distribution facts for one numeric column, used by the EDA page."""
    series = df[column].dropna()
    if series.empty:
        return {}
    return {
        "count": int(series.count()),
        "mean": round(float(series.mean()), 3),
        "median": round(float(series.median()), 3),
        "mode": round(float(series.mode().iloc[0]), 3) if not series.mode().empty else None,
        "std": round(float(series.std()), 3) if len(series) > 1 else 0.0,
        "min": round(float(series.min()), 3),
        "max": round(float(series.max()), 3),
        "q1": round(float(series.quantile(0.25)), 3),
        "q3": round(float(series.quantile(0.75)), 3),
        "skew": round(float(series.skew()), 3) if len(series) > 2 else 0.0,
    }
