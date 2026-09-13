"""
check_stations.py — Validate the manually created station metadata table.

Run this immediately after editing stations.csv and before any download or
extraction step. A bad coordinate here corrupts every downstream table.

Usage
-----
    python -m src.validation.check_stations --stations data/raw/cpcb/stations.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REQUIRED = ["station_id", "cpcb_station_name", "city", "latitude", "longitude"]
INDIA_BOX = {"lat": (6.0, 38.0), "lon": (68.0, 98.0)}
EARTH_RADIUS_KM = 6371.0088


def validate(path: str | Path) -> int:
    """Return the number of errors found. 0 means the file is usable."""
    df = pd.read_csv(path)
    errors, warnings = [], []

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        print(f"FATAL: missing required columns {missing}")
        return 1

    # 1. Unique, non-empty station_id
    dup = df[df.duplicated("station_id", keep=False)]
    if len(dup):
        errors.append(f"Duplicate station_id values:\n{dup[['station_id','city']].to_string(index=False)}")
    if df["station_id"].isna().any() or (df["station_id"].astype(str).str.strip() == "").any():
        errors.append("Empty station_id present.")

    # 2. Coordinates parse as numbers
    for col in ("latitude", "longitude"):
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad = df[coerced.isna()]
        if len(bad):
            errors.append(f"Non-numeric {col}:\n{bad[['station_id', col]].to_string(index=False)}")
        df[col] = coerced

    # 3. Coordinates inside India
    out_lat = df[~df["latitude"].between(*INDIA_BOX["lat"])]
    out_lon = df[~df["longitude"].between(*INDIA_BOX["lon"])]
    if len(out_lat):
        errors.append(f"Latitude outside India:\n{out_lat[['station_id','latitude']].to_string(index=False)}")
    if len(out_lon):
        errors.append(f"Longitude outside India:\n{out_lon[['station_id','longitude']].to_string(index=False)}")

    # 4. Transposition detector: a valid lon in the lat column
    swapped = df[(df["latitude"] > 38) & (df["latitude"] < 98)]
    if len(swapped):
        errors.append(f"Latitude looks like a longitude (transposed?):\n"
                      f"{swapped[['station_id','latitude','longitude']].to_string(index=False)}")

    # 5. Decimal precision
    def n_decimals(x) -> int:
        s = f"{x}"
        return len(s.split(".")[1]) if "." in s else 0

    coarse = df[df["latitude"].apply(n_decimals) < 3]
    if len(coarse):
        warnings.append(f"Fewer than 3 decimal places (>100 m ambiguity):\n"
                        f"{coarse[['station_id','latitude','longitude']].to_string(index=False)}")

    # 6. Near-identical coordinates across different cities
    lat, lon = np.radians(df["latitude"].values), np.radians(df["longitude"].values)
    xyz = np.column_stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    chord = 2.0 * np.sin(1.0 / (2.0 * EARTH_RADIUS_KM))      # 1 km
    pairs = cKDTree(xyz).query_pairs(r=chord, output_type="ndarray")
    for i, j in pairs:
        errors.append(f"Stations <1 km apart: {df.station_id[i]} and {df.station_id[j]} "
                      f"({df.city[i]} / {df.city[j]}) — duplicate entry?")

    # 7. Close pairs that grouping by city would NOT separate
    chord10 = 2.0 * np.sin(10.0 / (2.0 * EARTH_RADIUS_KM))
    for i, j in cKDTree(xyz).query_pairs(r=chord10, output_type="ndarray"):
        same_city = df.city[i] == df.city[j]
        same_metro = ("metro_group" in df.columns
                      and df.metro_group[i] == df.metro_group[j]
                      and pd.notna(df.metro_group[i]))
        if not same_city and not same_metro:
            warnings.append(f"{df.station_id[i]} ({df.city[i]}) and {df.station_id[j]} "
                            f"({df.city[j]}) are <10 km apart but in different groups. "
                            f"Set a shared metro_group or they will leak across CV folds.")

    # 8. Grouping diagnostics
    group_col = "metro_group" if "metro_group" in df.columns else "city"
    counts = df[group_col].value_counts()
    if counts.max() > 6:
        warnings.append(f"Group '{counts.idxmax()}' has {counts.max()} stations — "
                        f"it will dominate training.")
    if len(counts) < 8:
        warnings.append(f"Only {len(counts)} groups. Grouped cross-validation needs more.")

    print("=" * 70)
    print(f"STATION FILE VALIDATION: {path}")
    print(f"Stations: {len(df)}   Groups ({group_col}): {df[group_col].nunique()}")
    print(f"Lat range: {df.latitude.min():.4f} to {df.latitude.max():.4f}")
    print(f"Lon range: {df.longitude.min():.4f} to {df.longitude.max():.4f}")
    print("=" * 70)
    for w in warnings:
        print(f"\n[WARNING] {w}")
    for e in errors:
        print(f"\n[ERROR] {e}")
    print("\n" + ("PASSED — file is usable." if not errors
                  else f"FAILED — {len(errors)} error(s) must be fixed."))
    return len(errors)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Validate stations.csv")
    p.add_argument("--stations", default="data/raw/cpcb/stations.csv")
    args = p.parse_args(argv)
    return 1 if validate(args.stations) else 0


if __name__ == "__main__":
    sys.exit(main())