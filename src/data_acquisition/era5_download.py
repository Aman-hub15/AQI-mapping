"""
era5_download.py — Reproducible ERA5 single-level downloads via the CDS API.

Downloads one file per month, writes a JSON manifest beside each file, and
never overwrites an existing download. --start/--end accept either 'YYYY-MM'
(whole month) or 'YYYY-MM-DD' (exact day); a day-level boundary only pulls
the requested days for that boundary month rather than the whole month.

Usage
-----
    python -m src.data_acquisition.era5_download \
        --start 2023-10-01 --end 2024-01-31 \
        --bbox 72 21 89 32 \
        --outdir data/raw/meteorology/era5
"""
from __future__ import annotations

import argparse
import calendar
import json
import logging
import sys
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import cdsapi

LOGGER = logging.getLogger(__name__)

DATASET = "reanalysis-era5-single-levels"

VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "boundary_layer_height",
    "total_precipitation",
    "surface_solar_radiation_downwards",
]

ALL_HOURS = [f"{h:02d}:00" for h in range(24)]
ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]


def parse_boundary(s: str, is_end: bool = False) -> date:
    """
    Parse a --start/--end value, accepting either 'YYYY-MM' or 'YYYY-MM-DD'.

    A bare month is expanded to its first day (start) or last day (end), so
    'YYYY-MM' keeps downloading the whole month exactly as before.
    """
    parts = s.split("-")
    if len(parts) == 2:
        y, m = (int(x) for x in parts)
        d = calendar.monthrange(y, m)[1] if is_end else 1
        return date(y, m, d)
    return date.fromisoformat(s)


def month_range(start: date, end: date) -> list[tuple[int, int]]:
    """Inclusive list of (year, month) covering the calendar months from start to end."""
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def days_for_month(year: int, month: int, start: date, end: date) -> list[str]:
    """Day-of-month strings to request, clipped to the overall [start, end] range."""
    last_day = calendar.monthrange(year, month)[1]
    d0 = start.day if (year, month) == (start.year, start.month) else 1
    d1 = end.day if (year, month) == (end.year, end.month) else last_day
    return [f"{d:02d}" for d in range(d0, d1 + 1)]


def build_request(year: int, month: int, bbox: tuple[float, float, float, float],
                  days: list[str] = ALL_DAYS) -> dict:
    """
    Build one monthly CDS request.

    CDS expects area as [north, west, south, east]; our project convention
    everywhere else is (lon_min, lat_min, lon_max, lat_max). Converting in one
    place prevents the silent transposition that produces an empty ocean file.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    return {
        "product_type": ["reanalysis"],
        "variable": VARIABLES,
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": days,
        "time": ALL_HOURS,
        "area": [lat_max, lon_min, lat_min, lon_max],
        "grid": [0.25, 0.25],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def _unzip_if_needed(path: Path) -> list[Path]:
    """
    Extract in place if the CDS backend zipped the delivery.

    Despite requesting "download_format": "unarchived", the CDS backend still
    zips ERA5 single-levels downloads whenever the request spans both
    instantaneous and accumulated variables, splitting them into separate
    member files. Without this, the ".nc" file on disk is actually a zip and
    xarray fails to open it.
    """
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic != b"PK\x03\x04":
        return [path]

    extracted = []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            out_path = path.with_name(f"{path.stem}_{name}")
            out_path.write_bytes(zf.read(name))
            extracted.append(out_path)
    path.unlink()
    LOGGER.info("%s was a zip archive; extracted %d file(s) and removed the zip.",
                path.name, len(extracted))
    return extracted


def download_month(client: cdsapi.Client, year: int, month: int, days: list[str],
                   bbox: tuple[float, float, float, float], outdir: Path,
                   overwrite: bool = False) -> list[Path]:
    """Retrieve one month (or the requested days within it) and write a manifest."""
    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / f"era5_single_levels_{year}{month:02d}.nc"
    manifest = target.with_suffix(".json")

    if manifest.exists() and not overwrite:
        LOGGER.info("Already present, skipping: %s", manifest.stem)
        return sorted(outdir.glob(f"{target.stem}*.nc"))

    request = build_request(year, month, bbox, days)
    LOGGER.info("Requesting %s %04d-%02d, days %s-%s (this may queue for several minutes)...",
                DATASET, year, month, days[0], days[-1])
    client.retrieve(DATASET, request, str(target))
    files = _unzip_if_needed(target)

    manifest.write_text(json.dumps({
        "dataset": DATASET,
        "request": request,
        "files": [f.name for f in files],
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "size_bytes": sum(f.stat().st_size for f in files),
        "source": "Copernicus Climate Data Store",
        "citation": "Hersbach et al. (2020), ERA5 hourly data on single levels, C3S CDS.",
    }, indent=2))

    LOGGER.info("Wrote %d file(s) (%.1f MB total) and manifest.",
                len(files), sum(f.stat().st_size for f in files) / 1e6)
    return files


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Download ERA5 single-level data month by month.")
    p.add_argument("--start", required=True, help="YYYY-MM or YYYY-MM-DD (inclusive)")
    p.add_argument("--end", required=True, help="YYYY-MM or YYYY-MM-DD (inclusive)")
    p.add_argument("--bbox", nargs=4, type=float, default=[72.0, 21.0, 89.0, 32.0],
                   metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    p.add_argument("--outdir", default="data/raw/meteorology/era5")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")

    start_date = parse_boundary(args.start, is_end=False)
    end_date = parse_boundary(args.end, is_end=True)
    if start_date > end_date:
        LOGGER.error("--start %s is after --end %s", start_date, end_date)
        return 1

    client = cdsapi.Client()
    outdir = Path(args.outdir)
    months = month_range(start_date, end_date)
    LOGGER.info("Will retrieve %d month(s) into %s (day range %s to %s)",
                len(months), outdir, start_date, end_date)

    failures = []
    for year, month in months:
        days = days_for_month(year, month, start_date, end_date)
        try:
            download_month(client, year, month, days, tuple(args.bbox), outdir, args.overwrite)
        except Exception as exc:                       # noqa: BLE001
            LOGGER.error("Failed %04d-%02d: %s", year, month, exc)
            failures.append((year, month))

    if failures:
        LOGGER.error("Failed months: %s — rerun the same command, completed months are skipped.",
                     failures)
        return 1
    LOGGER.info("All months retrieved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
