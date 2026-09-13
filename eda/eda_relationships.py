"""
eda_relationships.py — Bivariate and stratified relationship diagnostics.
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from scipy import stats

LOGGER = logging.getLogger(__name__)

CORE_PAIRS = [
    ("no2_col", "no2"), ("co_col", "co"), ("aod_055", "pm25"),
    ("aod_over_blh", "pm25"), ("blh_daily", "pm25"), ("t2m_daily", "o3"),
    ("wind_speed_daily", "pm25"), ("rh_daily", "pm25"),
    ("fire_count_100km", "pm25"), ("fire_count_100km", "hcho_col"),
]


def pair_correlations(df: pd.DataFrame, pairs=CORE_PAIRS,
                      min_n: int = 50) -> pd.DataFrame:
    """
    Pearson and Spearman for each physically motivated pair.

    Report both. Pearson measures linear association and is sensitive to
    outliers; Spearman measures monotonic association and is not. A large
    gap between them signals a nonlinear relationship, which is itself an
    argument for tree-based models over linear ones.
    """
    rows = []
    for x, y in pairs:
        if x not in df.columns or y not in df.columns:
            continue
        sub = df[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(sub) < min_n:
            rows.append({"x": x, "y": y, "n": len(sub), "pearson_r": np.nan,
                         "spearman_r": np.nan, "note": "too few paired rows"})
            continue
        r_p, p_p = stats.pearsonr(sub[x], sub[y])
        r_s, _ = stats.spearmanr(sub[x], sub[y])
        rows.append({
            "x": x, "y": y, "n": len(sub),
            "pearson_r": round(r_p, 3), "spearman_r": round(r_s, 3),
            "p_value": f"{p_p:.2e}",
            "note": "nonlinear?" if abs(r_s) - abs(r_p) > 0.10 else "",
        })
    return pd.DataFrame(rows)


def stratified_correlation(df: pd.DataFrame, x: str, y: str,
                           by: str, bins: int = 4) -> pd.DataFrame:
    """
    Correlation between x and y within strata of a third variable.

    The canonical use: does the AOD-PM2.5 relationship strengthen when the
    boundary layer is shallow? Theory says yes, because a shallow layer
    concentrates the column near the surface where the monitor sits.
    """
    sub = df[[x, y, by]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < bins * 30:
        LOGGER.warning("Only %d rows for stratified analysis of %s vs %s.", len(sub), x, y)
        return pd.DataFrame()

    sub["_stratum"] = pd.qcut(sub[by], q=bins, duplicates="drop")
    rows = []
    for stratum, grp in sub.groupby("_stratum", observed=True):
        if len(grp) < 20:
            continue
        r, p = stats.pearsonr(grp[x], grp[y])
        rows.append({
            f"{by}_range": str(stratum), "n": len(grp),
            f"{by}_median": round(grp[by].median(), 1),
            "pearson_r": round(r, 3), "p_value": f"{p:.1e}",
        })
    return pd.DataFrame(rows)


def seasonal_correlation(df: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """Correlation by month — reveals when a relationship holds and when it breaks."""
    work = df[[x, y, "date"]].replace([np.inf, -np.inf], np.nan).dropna()
    work["month"] = pd.to_datetime(work["date"]).dt.to_period("M").astype(str)
    rows = []
    for month, grp in work.groupby("month"):
        if len(grp) < 30:
            continue
        r, p = stats.pearsonr(grp[x], grp[y])
        rows.append({"month": month, "n": len(grp),
                     "pearson_r": round(r, 3), "p_value": f"{p:.1e}"})
    return pd.DataFrame(rows)


def regional_correlation(df: pd.DataFrame, x: str, y: str,
                         group_col: str = "metro_group") -> pd.DataFrame:
    """Correlation per station group — reveals where a relationship holds."""
    col = group_col if group_col in df.columns else "city"
    work = df[[x, y, col]].replace([np.inf, -np.inf], np.nan).dropna()
    rows = []
    for name, grp in work.groupby(col):
        if len(grp) < 25:
            continue
        r, p = stats.pearsonr(grp[x], grp[y])
        rows.append({col: name, "n": len(grp),
                     "pearson_r": round(r, 3), "p_value": f"{p:.1e}"})
    return pd.DataFrame(rows).sort_values("pearson_r", ascending=False)