"""
cpcb_clean.py — Quality control and AQI-compliant daily aggregation for CPCB
CAAQMS data downloaded from the CCR portal.

Raw files are never modified. Every filtering step is counted and logged.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

IST = "Asia/Kolkata"
NULL_TOKENS = ["None", "NA", "N/A", "-", "--", "", "NaN", "nan", "null"]

# Generous physical ceilings. These exist to remove instrument faults, not to
# remove real pollution episodes: Delhi PM2.5 genuinely exceeds 900 ug/m3.
CEILINGS = {"pm25": 1500.0, "pm10": 3000.0, "no2": 700.0,
            "so2": 700.0, "o3": 500.0, "nh3": 1000.0, "co": 60.0}   # co in mg/m3

# Sentinel values used by loggers to mean "no data".
SENTINELS = {999.0, 9999.0, -999.0, -9999.0}

# 24-hour mean pollutants vs maximum 8-hour rolling mean pollutants (CPCB rules).
MEAN_24H = ("pm25", "pm10", "no2", "so2", "nh3")
MAX_8H = ("co", "o3")

CANONICAL = {
    "pm2.5": "pm25", "pm25": "pm25", "pm10": "pm10",
    "no2": "no2", "so2": "so2", "co": "co", "ozone": "o3", "o3": "o3", "nh3": "nh3",
}


def _canonical_name(column: str) -> str | None:
    """Map a messy CPCB column header to a canonical pollutant key."""
    key = column.lower().split("(")[0].strip().replace(" ", "")
    return CANONICAL.get(key)


def read_cpcb_file(path: str | Path, station_id: str) -> pd.DataFrame:
    """
    Read one CCR export into a long tidy frame.

    CCR files carry a variable-length metadata preamble before the header row,
    so the header row is located by searching for a date column rather than
    assumed to be at a fixed line number. The portal serves both .csv and
    .xlsx exports with the same preamble-then-table layout.
    """
    path = Path(path)
    is_excel = path.suffix.lower() in (".xlsx", ".xls")
    read = (lambda **kw: pd.read_excel(path, **kw)) if is_excel else (lambda **kw: pd.read_csv(path, **kw))

    raw = read(header=None, dtype=str, keep_default_na=False)

    header_row = None
    for i in range(min(len(raw), 40)):
        cells = [str(c).strip().lower() for c in raw.iloc[i].tolist()]
        if any(c in ("from date", "date", "timestamp", "to date") for c in cells):
            header_row = i
            break
    if header_row is None:
        raise ValueError(f"Could not locate a header row in {path.name}")

    df = read(skiprows=header_row, na_values=NULL_TOKENS)
    df.columns = [str(c).strip() for c in df.columns]

    time_col = next((c for c in df.columns
                     if c.lower() in ("from date", "date", "timestamp")), None)
    if time_col is None:
        raise ValueError(f"No timestamp column found in {path.name}")

    df["timestamp_ist"] = pd.to_datetime(df[time_col], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["timestamp_ist"])

    keep = {}
    for col in df.columns:
        name = _canonical_name(col)
        if name and name not in keep:
            keep[name] = pd.to_numeric(df[col], errors="coerce")
    if not keep:
        raise ValueError(f"No recognised pollutant columns in {path.name}. Columns: {list(df.columns)}")

    out = pd.DataFrame(keep)
    out.insert(0, "timestamp_ist", df["timestamp_ist"].values)
    out.insert(0, "station_id", station_id)
    LOGGER.info("%s: %d raw records, pollutants %s", path.name, len(out), sorted(keep))
    return out


def quality_control(df: pd.DataFrame, stuck_run: int = 12) -> pd.DataFrame:
    """
    Apply CPCB quality control. Each rule is counted and logged.

    Rules
    -----
    1. Drop duplicate timestamps per station (keep first).
    2. Remove sentinel values (999, 9999, -999, -9999).
    3. Remove negatives (physically impossible).
    4. Remove exact zeros (a 15-minute mean of exactly 0 is an instrument fault).
    5. Remove values above generous physical ceilings.
    6. Remove 'stuck sensor' runs: >= stuck_run identical consecutive readings.
    """
    df = df.sort_values(["station_id", "timestamp_ist"]).copy()

    before = len(df)
    df = df.drop_duplicates(subset=["station_id", "timestamp_ist"], keep="first")
    if len(df) < before:
        LOGGER.info("QC1 duplicates: removed %d rows", before - len(df))

    pollutants = [c for c in df.columns if c in CEILINGS]

    for pol in pollutants:
        series = df[pol]
        n0 = series.notna().sum()

        series = series.mask(series.isin(SENTINELS))
        n_sent = n0 - series.notna().sum()

        series = series.mask(series < 0)
        n_neg = n0 - n_sent - series.notna().sum()

        series = series.mask(series == 0)
        n_zero = n0 - n_sent - n_neg - series.notna().sum()

        series = series.mask(series > CEILINGS[pol])
        n_ceil = n0 - n_sent - n_neg - n_zero - series.notna().sum()

        # Stuck-sensor detection: identify runs of identical consecutive values.
        grp = (series != series.shift()).cumsum()
        run_len = series.groupby([df["station_id"], grp]).transform("size")
        stuck = series.notna() & (run_len >= stuck_run)
        series = series.mask(stuck)
        n_stuck = int(stuck.sum())

        df[pol] = series
        removed = n_sent + n_neg + n_zero + n_ceil + n_stuck
        if removed:
            LOGGER.info(
                "QC %-5s: %d/%d removed (sentinel %d, negative %d, zero %d, ceiling %d, stuck %d)",
                pol, removed, n0, n_sent, n_neg, n_zero, n_ceil, n_stuck,
            )
    return df


def to_hourly(df: pd.DataFrame, min_sub_hourly: int = 3) -> pd.DataFrame:
    """Resample sub-hourly data to hourly means, requiring enough valid sub-samples."""
    frames = []
    for station, grp in df.groupby("station_id"):
        g = grp.set_index("timestamp_ist").sort_index()
        pollutants = [c for c in g.columns if c in CEILINGS]
        res = g[pollutants].resample("1h")
        means, counts = res.mean(), res.count()
        # If the file was already hourly, counts are 1 and no threshold applies.
        threshold = 1 if counts.max().max() <= 1 else min_sub_hourly
        hourly = means.where(counts >= threshold)
        hourly.insert(0, "station_id", station)
        frames.append(hourly.reset_index())
    out = pd.concat(frames, ignore_index=True)
    LOGGER.info("Hourly series: %d station-hours", len(out))
    return out


def to_daily(df: pd.DataFrame, min_hours_24: int = 16,
             min_hours_8: int = 6, min_windows: int = 8) -> pd.DataFrame:
    """
    Aggregate hourly data to AQI-compliant daily values.

    24-hour mean pollutants require at least min_hours_24 valid hours.
    CO and O3 use the maximum 8-hour rolling mean; each window needs
    min_hours_8 valid hours, and the day needs min_windows valid windows.

    The completeness thresholds are the mechanism that stops a 'daily mean'
    built from three night-time hours entering the training set.
    """
    frames = []
    for station, grp in df.groupby("station_id"):
        g = grp.set_index("timestamp_ist").sort_index()
        daily = pd.DataFrame(index=g.resample("1D").size().index)

        for pol in [p for p in MEAN_24H if p in g.columns]:
            res = g[pol].resample("1D")
            daily[pol] = res.mean().where(res.count() >= min_hours_24)
            daily[f"{pol}_n_hours"] = res.count()

        for pol in [p for p in MAX_8H if p in g.columns]:
            roll = g[pol].rolling(window=8, min_periods=min_hours_8).mean()
            res = roll.resample("1D")
            daily[pol] = res.max().where(res.count() >= min_windows)
            daily[f"{pol}_n_windows"] = res.count()

        daily.insert(0, "station_id", station)
        frames.append(daily.reset_index().rename(columns={"timestamp_ist": "date"}))

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    pol_cols = [c for c in out.columns if c in CEILINGS]
    out = out.dropna(subset=pol_cols, how="all")
    LOGGER.info("Daily series: %d station-days across %d stations",
                len(out), out["station_id"].nunique())
    return out


def process_directory(indir: str | Path, out_csv: str | Path,
                      station_from_filename: bool = True,
                      station_map: dict[str, str] | None = None) -> pd.DataFrame:
    """
    Run the full CPCB pipeline over a folder of CCR exports.

    CCR filenames aren't the project's station_id convention, so station_map
    (filename stem -> station_id) overrides the filename-derived guess where given.
    """
    indir = Path(indir)
    files = sorted(list(indir.glob("*.csv")) + list(indir.glob("*.xlsx")))
    if not files:
        raise FileNotFoundError(f"No CPCB files in {indir}")

    station_map = station_map or {}
    frames = []
    for f in files:
        station = station_map.get(f.stem, f.stem if station_from_filename else "UNKNOWN")
        try:
            frames.append(read_cpcb_file(f, station))
        except ValueError as exc:
            LOGGER.error("Skipping %s: %s", f.name, exc)

    if not frames:
        raise RuntimeError("No CPCB file could be parsed.")

    raw = pd.concat(frames, ignore_index=True)
    daily = to_daily(to_hourly(quality_control(raw)))

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out_csv, index=False)
    LOGGER.info("Wrote %s", out_csv)
    return daily