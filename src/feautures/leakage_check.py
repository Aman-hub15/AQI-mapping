"""
leakage_check.py — Automated audit of the master table before modelling.

Run this after every rebuild. It reports rather than fixes: the decisions
are yours, but they must be conscious ones.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

LOGGER = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088
LABEL_COLUMNS = ("pm25", "pm10", "no2", "so2", "co", "o3", "nh3")


def check_duplicates(df: pd.DataFrame) -> int:
    n = int(df.duplicated(subset=["station_id", "date"]).sum())
    LOGGER.info("Duplicate station-days: %d", n)
    if n:
        LOGGER.error("Duplicates present — deduplicate before modelling.")
    return n


def check_label_leakage(df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    """Any feature whose name contains a label name is suspect."""
    suspects = [c for c in feature_cols
                if any(lbl in c for lbl in LABEL_COLUMNS)
                and not c.endswith(("_col", "_col_count"))]
    if suspects:
        LOGGER.error("Possible target leakage in features: %s", suspects)
    else:
        LOGGER.info("No feature names collide with label names.")
    return suspects


def check_station_clustering(stations: pd.DataFrame, threshold_km: float = 10.0) -> pd.DataFrame:
    """
    Find station pairs closer than threshold_km.

    Pairs this close share satellite pixels and must not be split across
    training and test folds.
    """
    lat, lon = np.radians(stations["latitude"].values), np.radians(stations["longitude"].values)
    xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    chord = 2.0 * np.sin(threshold_km / (2.0 * EARTH_RADIUS_KM))

    tree = cKDTree(xyz)
    pairs = tree.query_pairs(r=chord, output_type="ndarray")
    ids = stations["station_id"].astype(str).values
    cities = stations["city"].astype(str).values if "city" in stations.columns else np.array([""] * len(ids))

    rows = [{"station_a": ids[i], "station_b": ids[j],
             "city_a": cities[i], "city_b": cities[j],
             "same_city": cities[i] == cities[j]} for i, j in pairs]
    out = pd.DataFrame(rows)

    LOGGER.info("Station pairs within %.0f km: %d", threshold_km, len(out))
    if not out.empty:
        cross = out[~out["same_city"]]
        if not cross.empty:
            LOGGER.warning("Close pairs in DIFFERENT cities (%d) — grouping by city "
                           "will not separate them:\n%s", len(cross), cross.to_string(index=False))
    return out


def check_temporal_causality(df: pd.DataFrame) -> list[str]:
    """
    Verify each _lag1 feature equals the previous day's base value.

    A mismatch means the lag was computed without grouping by station, or
    without sorting, or across an unguarded data gap.
    """
    problems = []
    work = df.sort_values(["station_id", "date"]).copy()
    work["_d"] = pd.to_datetime(work["date"])

    for col in [c for c in work.columns if c.endswith("_lag1")]:
        base = col[:-5]
        if base not in work.columns:
            continue
        g = work.groupby("station_id", sort=False)
        expected = g[base].shift(1)
        day_gap = (work["_d"] - g["_d"].shift(1)).dt.days
        comparable = (day_gap == 1) & expected.notna() & work[col].notna()
        if comparable.sum() == 0:
            continue
        mismatch = ~np.isclose(work.loc[comparable, col], expected[comparable], equal_nan=True)
        rate = float(mismatch.mean())
        if rate > 0.001:
            problems.append(f"{col}: {rate:.1%} mismatch against shift(1)")
            LOGGER.error("Lag mismatch in %s: %.1f%%", col, 100 * rate)

    if not problems:
        LOGGER.info("All _lag1 features are consistent with a causal shift.")
    return problems


def check_availability(df: pd.DataFrame, min_pct: float = 20.0) -> pd.DataFrame:
    """Flag columns too sparse to be useful."""
    pct = (100.0 * df.notna().mean()).sort_values()
    sparse = pct[pct < min_pct]
    if len(sparse):
        LOGGER.warning("Columns below %.0f%% availability:\n%s", min_pct, sparse.to_string())
    return pct.to_frame("pct_present")


def run_audit(master: pd.DataFrame, stations: pd.DataFrame,
              feature_cols: list[str] | None = None) -> dict:
    """Run every check and return a summary dictionary."""
    feature_cols = feature_cols or [c for c in master.columns
                                    if c not in ("date", "station_id", "city", "state")]
    LOGGER.info("=" * 60)
    LOGGER.info("LEAKAGE AUDIT")
    LOGGER.info("=" * 60)
    result = {
        "duplicates": check_duplicates(master),
        "label_leakage": check_label_leakage(master, feature_cols),
        "close_pairs": check_station_clustering(stations),
        "causality_problems": check_temporal_causality(master),
        "availability": check_availability(master),
    }
    LOGGER.info("=" * 60)
    return result