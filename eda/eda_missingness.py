"""
eda_missingness.py — Characterise the structure of missing data.
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from scipy import stats

LOGGER = logging.getLogger(__name__)


def missingness_by_column(df: pd.DataFrame) -> pd.DataFrame:
    """Simple per-column completeness, sorted worst first."""
    out = pd.DataFrame({
        "n_missing": df.isna().sum(),
        "pct_missing": (100 * df.isna().mean()).round(1),
    }).sort_values("pct_missing", ascending=False)
    return out


def informative_missingness(df: pd.DataFrame, feature: str = "no2_col",
                            label: str = "pm25") -> dict:
    """
    Test whether the label differs on days the feature is missing.

    A significant difference means missingness is informative: the model is
    trained on a biased subsample, and the resulting product applies only to
    conditions resembling the observed subsample.
    """
    sub = df[[feature, label]].dropna(subset=[label])
    observed = sub.loc[sub[feature].notna(), label]
    missing = sub.loc[sub[feature].isna(), label]

    if len(observed) < 30 or len(missing) < 30:
        LOGGER.info("Too few rows in one group to test %s.", feature)
        return {"feature": feature, "testable": False}

    u_stat, p_mw = stats.mannwhitneyu(observed, missing, alternative="two-sided")
    pooled_sd = np.sqrt((observed.var(ddof=1) + missing.var(ddof=1)) / 2)
    cohens_d = (observed.mean() - missing.mean()) / pooled_sd if pooled_sd > 0 else np.nan

    result = {
        "feature": feature, "testable": True,
        "n_observed": len(observed), "n_missing": len(missing),
        f"{label}_median_when_observed": round(observed.median(), 1),
        f"{label}_median_when_missing": round(missing.median(), 1),
        "p_value": p_mw, "cohens_d": round(float(cohens_d), 3),
    }

    if p_mw < 0.05 and abs(cohens_d) > 0.2:
        LOGGER.warning(
            "%s missingness is INFORMATIVE: %s median %.1f when observed vs "
            "%.1f when missing (d=%.2f, p=%.1e). Report this as a limitation.",
            feature, label, observed.median(), missing.median(), cohens_d, p_mw)
    else:
        LOGGER.info("%s missingness shows no strong association with %s.", feature, label)
    return result


def missingness_by_month(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Monthly availability per column.

    Expect a strong seasonal signal: cloud-limited products lose most data
    in the monsoon and recover in the dry winter.
    """
    work = df.copy()
    work["month"] = pd.to_datetime(work["date"]).dt.to_period("M").astype(str)
    cols = [c for c in columns if c in work.columns]
    return (work.groupby("month")[cols]
                .apply(lambda g: 100 * g.notna().mean())
                .round(1))


def missingness_by_station(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Per-station availability — identifies stations to drop."""
    cols = [c for c in columns if c in df.columns]
    out = (df.groupby("station_id")[cols]
             .apply(lambda g: 100 * g.notna().mean())
             .round(1))
    out["n_days"] = df.groupby("station_id").size()
    return out.sort_values(cols[0] if cols else "n_days")