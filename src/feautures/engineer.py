"""
engineer.py — Causal, leakage-free feature engineering for the master table.

Every temporal feature uses information from the current day or earlier.
Every operation is grouped by station so values never cross station boundaries.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

LAG_COLUMNS = ["no2_col", "hcho_col", "co_col", "aod_055",
               "blh_daily", "wind_speed_daily", "precip_mm_daily",
               "fire_count_100km"]


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclic encodings and simple season flags."""
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    doy = dates.dt.dayofyear
    month = dates.dt.month

    out["doy"] = doy
    out["month"] = month
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    out["is_winter"] = month.isin([11, 12, 1, 2]).astype(int)
    out["is_burning_season"] = month.isin([10, 11]).astype(int)
    return out


def add_physical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ratios and corrections that encode known atmospheric physics.

    Supplying C ~ column / BLH directly saves the model from approximating a
    division with axis-aligned splits, which is expensive in tree models and
    needs far more data than you have.
    """
    out = df.copy()

    if {"aod_055", "blh_daily"} <= set(out.columns):
        out["aod_over_blh"] = out["aod_055"] / out["blh_daily"].replace(0, np.nan)
    if {"no2_col", "blh_daily"} <= set(out.columns):
        out["no2_col_over_blh"] = out["no2_col"] / out["blh_daily"].replace(0, np.nan)
    if {"aod_055", "blh_overpass"} <= set(out.columns):
        out["aod_over_blh_overpass"] = out["aod_055"] / out["blh_overpass"].replace(0, np.nan)

    if {"aod_055", "rh_daily"} <= set(out.columns):
        # Hygroscopic growth correction, clipped: f(RH) diverges at RH -> 100.
        rh = out["rh_daily"].clip(upper=95.0)
        out["aod_rh_corrected"] = out["aod_055"] * (1.0 - rh / 100.0)

    if {"u10_daily", "v10_daily"} <= set(out.columns):
        speed = np.sqrt(out["u10_daily"] ** 2 + out["v10_daily"] ** 2).replace(0, np.nan)
        out["wind_u_norm"] = out["u10_daily"] / speed
        out["wind_v_norm"] = out["v10_daily"] / speed

    if {"hcho_col", "no2_col"} <= set(out.columns):
        # The classical ozone-formation-regime indicator; links Objectives 1 and 2.
        out["hcho_no2_ratio"] = out["hcho_col"] / out["no2_col"].replace(0, np.nan)

    if "blh_daily" in out.columns:
        out["log_blh"] = np.log(out["blh_daily"].clip(lower=1.0))

    return out


def add_lag_features(df: pd.DataFrame, columns=LAG_COLUMNS,
                     lags=(1, 2), roll_windows=(3,),
                     max_gap_days: int = 2) -> pd.DataFrame:
    """
    Causal lag and rolling features, grouped by station and gap-aware.

    A plain shift(1) across a data gap returns whatever row happens to precede
    the current one, which may be a week earlier. Lags whose true day gap
    exceeds max_gap_days are invalidated rather than silently used.
    """
    out = df.sort_values(["station_id", "date"]).copy()
    dates = pd.to_datetime(out["date"])

    available = [c for c in columns if c in out.columns]
    missing = set(columns) - set(available)
    if missing:
        LOGGER.warning("Lag columns not present, skipped: %s", sorted(missing))

    grouped = out.groupby("station_id", sort=False)

    for lag in lags:
        gap = (dates - grouped[dates.name].shift(lag)) if dates.name in out.columns else None
        # Compute the true day gap explicitly.
        day_gap = (dates - pd.to_datetime(grouped["date"].shift(lag))).dt.days
        valid = day_gap <= max_gap_days * lag
        for col in available:
            lagged = grouped[col].shift(lag)
            out[f"{col}_lag{lag}"] = lagged.where(valid)

    for window in roll_windows:
        for col in available:
            rolled = (grouped[col]
                      .rolling(window=window, min_periods=max(2, window - 1))
                      .mean()
                      .reset_index(level=0, drop=True))
            out[f"{col}_roll{window}"] = rolled

    n_new = len([c for c in out.columns if "_lag" in c or "_roll" in c])
    LOGGER.info("Added %d lag/rolling features over %d base columns.", n_new, len(available))
    return out


def engineer_all(df: pd.DataFrame) -> pd.DataFrame:
    """Apply every feature stage in order."""
    out = add_temporal_features(df)
    out = add_physical_features(out)
    out = add_lag_features(out)
    LOGGER.info("Feature engineering complete: %d columns, %d rows.", out.shape[1], len(out))
    return out