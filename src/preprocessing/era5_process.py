"""
era5_process.py — Derive RH and wind from ERA5, aggregate to IST days, and
extract values at station locations.

Outputs one row per station per IST date, with both 24-hour means and an
overpass-window mean centred on the Sentinel-5P crossing time.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

LOGGER = logging.getLogger(__name__)

IST = "Asia/Kolkata"
OVERPASS_UTC = (7, 9)          # 07:00-09:00 UTC  ==  12:30-14:30 IST


def _normalise_coords(ds: xr.Dataset) -> xr.Dataset:
    """
    Harmonise coordinate names across CDS delivery formats.

    Newer CDS NetCDF files name the time coordinate 'valid_time' and may use
    'lat'/'lon'. Renaming here means no downstream function has to care.
    """
    renames = {}
    for src, dst in (("valid_time", "time"), ("lat", "latitude"), ("lon", "longitude")):
        if src in ds.coords or src in ds.dims:
            renames[src] = dst
    return ds.rename(renames) if renames else ds


def saturation_vapour_pressure(temp_k: xr.DataArray) -> xr.DataArray:
    """
    Magnus-Tetens saturation vapour pressure over water, in hPa.

        es(T) = 6.112 * exp(17.67 * Tc / (Tc + 243.5)),  Tc in degrees Celsius
    """
    tc = temp_k - 273.15
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))


def add_derived(ds: xr.Dataset) -> xr.Dataset:
    """Add relative humidity, wind speed and meteorological wind direction."""
    ds = _normalise_coords(ds)

    if {"t2m", "d2m"} <= set(ds.data_vars):
        ds["rh"] = (100.0 * saturation_vapour_pressure(ds["d2m"])
                    / saturation_vapour_pressure(ds["t2m"])).clip(0, 100)
        ds["rh"].attrs = {"units": "%", "long_name": "2 m relative humidity (Magnus)"}
    else:
        LOGGER.warning("t2m/d2m absent; relative humidity not derived.")

    if {"u10", "v10"} <= set(ds.data_vars):
        ds["wind_speed"] = np.sqrt(ds["u10"] ** 2 + ds["v10"] ** 2)
        ds["wind_speed"].attrs = {"units": "m s-1", "long_name": "10 m wind speed"}
        # Meteorological convention: the direction the wind blows FROM.
        ds["wind_dir"] = (270.0 - np.degrees(np.arctan2(ds["v10"], ds["u10"]))) % 360.0
        ds["wind_dir"].attrs = {"units": "degrees", "long_name": "10 m wind direction (from)"}

    if "tp" in ds.data_vars:
        ds["precip_mm"] = ds["tp"] * 1000.0        # ERA5 gives metres of water equivalent
        ds["precip_mm"].attrs = {"units": "mm", "long_name": "hourly total precipitation"}

    return ds


def to_ist_days(ds: xr.Dataset) -> xr.Dataset:
    """
    Aggregate hourly ERA5 to IST calendar days.

    The project's join key is the IST date, because the CPCB AQI is defined on
    an IST calendar day. Aggregating in UTC would offset every meteorological
    daily mean by 5.5 hours relative to the ground observations it is paired with.
    """
    ds = ds.assign_coords(time=ds["time"].to_index().tz_localize("UTC").tz_convert(IST).tz_localize(None))

    mean_vars = [v for v in ("t2m", "d2m", "sp", "u10", "v10", "blh",
                             "rh", "wind_speed", "ssrd") if v in ds.data_vars]
    daily = ds[mean_vars].resample(time="1D").mean()
    daily = daily.rename({v: f"{v}_daily" for v in mean_vars})

    if "blh" in ds.data_vars:
        daily["blh_max"] = ds["blh"].resample(time="1D").max()
        daily["blh_min"] = ds["blh"].resample(time="1D").min()
    if "wind_speed" in ds.data_vars:
        daily["wind_speed_max"] = ds["wind_speed"].resample(time="1D").max()
    if "precip_mm" in ds.data_vars:
        daily["precip_mm_daily"] = ds["precip_mm"].resample(time="1D").sum()

    # Overpass window, selected on the original UTC hours before conversion.
    utc_hour = (ds["time"].dt.hour - 5) % 24            # IST hour -> approximate UTC hour
    window = ds.sel(time=ds["time"][(utc_hour >= OVERPASS_UTC[0]) & (utc_hour < OVERPASS_UTC[1])])
    ov_vars = [v for v in mean_vars if v in window.data_vars]
    overpass = window[ov_vars].resample(time="1D").mean()
    overpass = overpass.rename({v: f"{v}_overpass" for v in ov_vars})

    out = xr.merge([daily, overpass])
    LOGGER.info("Aggregated to %d IST days with %d variables.", out.sizes["time"], len(out.data_vars))
    return out


def extract_at_stations(ds: xr.Dataset, stations: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorised nearest-neighbour extraction at station coordinates.

    Passing DataArrays indexed by a shared 'station' dimension makes xarray
    perform pointwise selection rather than the outer product it would build
    from plain lists. This is the difference between N rows and N-squared.
    """
    required = {"station_id", "latitude", "longitude"}
    if not required <= set(stations.columns):
        raise ValueError(f"stations must contain {sorted(required)}")

    ids = stations["station_id"].astype(str).values
    lat = xr.DataArray(stations["latitude"].values.astype(float), dims="station",
                       coords={"station": ids})
    lon = xr.DataArray(stations["longitude"].values.astype(float), dims="station",
                       coords={"station": ids})

    picked = ds.sel(latitude=lat, longitude=lon, method="nearest")
    df = picked.to_dataframe().reset_index()
    df = df.rename(columns={"station": "station_id", "time": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.date
    LOGGER.info("Extracted %d station-days.", len(df))
    return df


def process_files(paths: list[str | Path], stations_csv: str | Path,
                  out_csv: str | Path) -> pd.DataFrame:
    """Full pipeline: open monthly files, derive, aggregate, extract, save."""
    ds = xr.open_mfdataset([str(p) for p in paths], combine="by_coords")
    ds = add_derived(ds)
    daily = to_ist_days(ds).load()
    stations = pd.read_csv(stations_csv)
    df = extract_at_stations(daily, stations)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    LOGGER.info("Wrote %s (%d rows).", out_csv, len(df))
    print(f"Wrote {out_csv} ({len(df)} rows).")
    return df