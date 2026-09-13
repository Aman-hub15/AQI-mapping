"""
gee_extract.py — Server-side extraction of satellite features at station
locations via Google Earth Engine, exported to Google Drive as CSV.

Part of: Surface AQI and HCHO Hotspots over India.

Usage
-----
    python -m src.data_acquisition.gee_extract \
        --project ee-aman-aqi \
        --stations data/raw/cpcb/stations.csv \
        --start 2023-10-01 --days 123 \
        --radius 10000 --folder gee_exports --monitor
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import ee
import pandas as pd

LOGGER = logging.getLogger(__name__)

AVO_CM2 = 6.02214076e19          # mol m-2 -> molecules cm-2
MAIAC_SCALE = 0.001              # MCD19A2 Optical_Depth_055 scale factor
S5P_GRID_M = 1113.2              # Earth Engine storage grid for S5P L3

SOURCES = {
    # band_name: (collection_id, source_band, multiplicative factor)
    "no2_col":  ("COPERNICUS/S5P/OFFL/L3_NO2",  "tropospheric_NO2_column_number_density",  AVO_CM2),
    "hcho_col": ("COPERNICUS/S5P/OFFL/L3_HCHO", "tropospheric_HCHO_column_number_density", AVO_CM2),
    "co_col":   ("COPERNICUS/S5P/OFFL/L3_CO",   "CO_column_number_density",                AVO_CM2),
    "aod_055":  ("MODIS/061/MCD19A2_GRANULES",  "Optical_Depth_055",                       MAIAC_SCALE),
}


def initialise(project: str) -> None:
    """Authenticate once interactively, then initialise for this project."""
    try:
        ee.Initialize(project=project)
    except Exception:                                     # noqa: BLE001
        LOGGER.info("Not authenticated yet; launching interactive flow.")
        ee.Authenticate()
        ee.Initialize(project=project)
    LOGGER.info("Earth Engine initialised for project '%s'.", project)


def stations_to_fc(csv_path: str | Path, radius_m: float) -> ee.FeatureCollection:
    """
    Build a buffered FeatureCollection from a station CSV.

    The CSV must contain: station_id, city, latitude, longitude.
    Rows with missing or out-of-range coordinates are dropped with a warning,
    because a station at (0, 0) silently poisons a training set.
    """
    df = pd.read_csv(csv_path)
    required = {"station_id", "city", "latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Station file is missing columns: {sorted(missing)}")

    before = len(df)
    df = df.dropna(subset=["latitude", "longitude"])
    df = df[df["latitude"].between(6, 38) & df["longitude"].between(68, 98)]
    if len(df) < before:
        LOGGER.warning("Dropped %d stations with missing or non-Indian coordinates.", before - len(df))
    if df.empty:
        raise ValueError("No usable stations remain.")

    features = [
        ee.Feature(
            ee.Geometry.Point([float(r.longitude), float(r.latitude)]).buffer(radius_m),
            {"station_id": str(r.station_id), "city": str(r.city)},
        )
        for r in df.itertuples(index=False)
    ]
    LOGGER.info("Built %d station footprints of radius %.0f m.", len(features), radius_m)
    return ee.FeatureCollection(features)


def _safe_mean(collection_id: str, band: str, factor: float,
               t0: ee.Date, t1: ee.Date, out_name: str) -> ee.Image:
    """Daily mean that returns a fully masked single-band image when empty."""
    sub = ee.ImageCollection(collection_id).select(band).filterDate(t0, t1)
    img = ee.Image(ee.Algorithms.If(
        sub.size().gt(0),
        sub.mean().multiply(factor),
        ee.Image.constant(0).selfMask(),
    ))
    return img.rename(out_name)


def daily_stack(t0: ee.Date) -> ee.Image:
    """One image per day with one band per source, bands always present."""
    t1 = t0.advance(1, "day")
    bands = [_safe_mean(cid, band, factor, t0, t1, name)
             for name, (cid, band, factor) in SOURCES.items()]
    stack = bands[0]
    for extra in bands[1:]:
        stack = stack.addBands(extra)
    return stack


def build_samples(footprints: ee.FeatureCollection, start: str, n_days: int) -> ee.FeatureCollection:
    """Server-side station x day sample table with means and pixel counts."""
    start_date = ee.Date(start)
    reducer = ee.Reducer.mean().combine(reducer2=ee.Reducer.count(), sharedInputs=True)

    def one_day(offset):
        t0 = start_date.advance(ee.Number(offset), "day")
        return (daily_stack(t0)
                .reduceRegions(collection=footprints, reducer=reducer,
                               scale=S5P_GRID_M, tileScale=4)
                .map(lambda f: f.set("date", t0.format("YYYY-MM-dd")).setGeometry(None)))

    return ee.FeatureCollection(ee.List.sequence(0, n_days - 1).map(one_day)).flatten()


def export_samples(samples: ee.FeatureCollection, description: str,
                   folder: str, monitor: bool = False) -> ee.batch.Task:
    """Start a Drive export task and optionally block until it finishes."""
    selectors = ["date", "station_id", "city"]
    for name in SOURCES:
        selectors += [f"{name}_mean", f"{name}_count"]

    task = ee.batch.Export.table.toDrive(
        collection=samples, description=description, folder=folder,
        fileNamePrefix=description, fileFormat="CSV", selectors=selectors,
    )
    task.start()
    LOGGER.info("Export task '%s' started (id=%s).", description, task.id)

    if monitor:
        while task.active():
            LOGGER.info("  ... task state: %s", task.status().get("state"))
            time.sleep(30)
        status = task.status()
        LOGGER.info("Task finished with state '%s'.", status.get("state"))
        if status.get("state") != "COMPLETED":
            LOGGER.error("Failure: %s", status.get("error_message"))
    return task


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Extract satellite features at CPCB stations via GEE.")
    p.add_argument("--project", required=True)
    p.add_argument("--stations", required=True, help="CSV with station_id, city, latitude, longitude.")
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--days", type=int, required=True)
    p.add_argument("--radius", type=float, default=10000.0)
    p.add_argument("--folder", default="gee_exports")
    p.add_argument("--description", default=None)
    p.add_argument("--monitor", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    initialise(args.project)
    footprints = stations_to_fc(args.stations, args.radius)
    samples = build_samples(footprints, args.start, args.days)

    description = args.description or f"satellite_features_{args.start}_{args.days}d_r{int(args.radius)}m"
    export_samples(samples, description, args.folder, monitor=args.monitor)
    return 0


if __name__ == "__main__":
    sys.exit(main())