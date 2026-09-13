"""
s5p_reader.py — Read, inspect, quality-filter and grid Sentinel-5P (TROPOMI) L2 files.

Part of: Surface AQI and HCHO Hotspots over India.

Typical use
-----------
    # 1. Look at a file before trusting it
    python -m src.preprocessing.s5p_reader --input data/raw/tropomi/<file>.nc --inspect-only

    # 2. Filter, subset to the Indo-Gangetic Plain, grid, and save
    python -m src.preprocessing.s5p_reader \
        --input data/raw/tropomi/<file>.nc \
        --product hcho \
        --bbo 0.0x 72 21 89 32 \
        --resolution5 \
        --out-csv data/intermediate/hcho_points.csv \
        --out-nc  data/intermediate/hcho_grid.nc \
        --quicklook outputs/figures/hcho_quicklook.png
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset as NCDataset

LOGGER = logging.getLogger(__name__)

# --- Physical constants -------------------------------------------------------
AVOGADRO = 6.02214076e23                      # molecules per mole (exact, SI)
MOLM2_TO_MOLEC_CM2 = AVOGADRO / 1.0e4         # 6.02214076e19

# --- Product registry ---------------------------------------------------------
@dataclass(frozen=True)
class S5PProduct:
    key: str
    variable: str
    qa_min: float
    long_name: str


S5P_PRODUCTS: dict[str, S5PProduct] = {
    "no2":  S5PProduct("no2",  "nitrogendioxide_tropospheric_column",      0.75, "NO2 tropospheric column"),
    "hcho": S5PProduct("hcho", "formaldehyde_tropospheric_vertical_column", 0.50, "HCHO tropospheric column"),
    "co":   S5PProduct("co",   "carbonmonoxide_total_column",               0.50, "CO total column"),
    "so2":  S5PProduct("so2",  "sulfurdioxide_total_vertical_column",       0.50, "SO2 total column"),
    "o3":   S5PProduct("o3",   "ozone_total_vertical_column",               0.50, "O3 total column"),
}

# Useful auxiliary variables and the group they live in.
SUPPORT_VARS: dict[str, str] = {
    "cloud_fraction":      "PRODUCT/SUPPORT_DATA/DETAILED_RESULTS",
    "cloud_fraction_crb":  "PRODUCT/SUPPORT_DATA/DETAILED_RESULTS",
    "solar_zenith_angle":  "PRODUCT/SUPPORT_DATA/GEOLOCATIONS",
    "viewing_zenith_angle":"PRODUCT/SUPPORT_DATA/GEOLOCATIONS",
}

BBOX_INDIA = (68.0, 6.0, 98.0, 38.0)          # lon_min, lat_min, lon_max, lat_max
BBOX_IGP = (72.0, 21.0, 89.0, 32.0)


# =============================================================================
# 1. Inspection
# =============================================================================
def _walk_groups(group, prefix: str = "") -> Iterable[str]:
    """Yield the full path of every group in an open netCDF4 file."""
    yield prefix if prefix else "/"
    for name, sub in group.groups.items():
        yield from _walk_groups(sub, f"{prefix}/{name}")


def inspect_s5p_file(path: str | Path) -> dict:
    """
    Print a 'data card' for a Sentinel-5P L2 file and return its key facts.

    Run this on EVERY new product or processor version before writing analysis
    code. Variable names and attributes can change between processor versions.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")

    info: dict = {"path": str(path)}

    with NCDataset(path, "r") as root:
        print("=" * 72)
        print(f"FILE      : {path.name}")
        wanted = ("time_coverage_start", "time_coverage_end", "orbit",
                  "processor_version", "product_type", "institution")
        for attr in wanted:
            if attr in root.ncattrs():
                value = root.getncattr(attr)
                info[attr] = value
                print(f"{attr:<25}: {value}")
        print("\nGROUPS:")
        for gpath in _walk_groups(root):
            print(f"  {gpath}")

    ds = xr.open_dataset(path, group="PRODUCT")
    try:
        print("\nDIMENSIONS:")
        for dim, size in ds.sizes.items():
            print(f"  {dim:<20} {size}")

        print("\nVARIABLES IN /PRODUCT:")
        for name, var in ds.variables.items():
            units = var.attrs.get("units", "-")
            print(f"  {name:<45} {str(var.dims):<40} [{units}]")

        info["variables"] = list(ds.variables)
        info["dims"] = dict(ds.sizes)

        if "qa_value" in ds:
            qa = ds["qa_value"].values.ravel()
            qa = qa[np.isfinite(qa)]
            info["qa_stats"] = {
                "min": float(np.min(qa)), "max": float(np.max(qa)),
                "frac_ge_050": float(np.mean(qa >= 0.50)),
                "frac_ge_075": float(np.mean(qa >= 0.75)),
            }
            print("\nQA VALUE:")
            print(f"  range           : {info['qa_stats']['min']:.2f} – {info['qa_stats']['max']:.2f}")
            print(f"  fraction >= 0.50: {info['qa_stats']['frac_ge_050']:.1%}")
            print(f"  fraction >= 0.75: {info['qa_stats']['frac_ge_075']:.1%}")

        if "latitude" in ds and "longitude" in ds:
            lat, lon = ds["latitude"].values, ds["longitude"].values
            info["lat_range"] = (float(np.nanmin(lat)), float(np.nanmax(lat)))
            info["lon_range"] = (float(np.nanmin(lon)), float(np.nanmax(lon)))
            print("\nGEOGRAPHIC COVERAGE:")
            print(f"  latitude  : {info['lat_range'][0]:.2f} to {info['lat_range'][1]:.2f}")
            print(f"  longitude : {info['lon_range'][0]:.2f} to {info['lon_range'][1]:.2f}")
        print("=" * 72)
    finally:
        ds.close()

    return info


# =============================================================================
# 2. Reading and quality filtering
# =============================================================================
def _resolve_variable(ds: xr.Dataset, expected: str) -> str:
    """
    Return the main variable name, falling back to auto-detection if the
    expected name is absent (processor versions occasionally rename fields).
    """
    if expected in ds.variables:
        return expected
    candidates = [
        n for n, v in ds.variables.items()
        if v.attrs.get("units") == "mol m-2" and not n.endswith("_precision")
        if v.attrs.get("unit") == "mol m-2" and not n.endswith("_kernel")
    ]
    if len(candidates) == 1:
        LOGGER.warning("Expected variable '%s' not found; using '%s'", expected, candidates[0])
        return candidates[0]
    raise KeyError(
        f"Could not resolve main variable. Expected '{expected}'. "
        f"Candidates with units mol m-2: {candidates}. "
        f"Run --inspect-only and set --variable explicitly."
    )


def _observation_times(ds: xr.Dataset, shape: tuple, fallback: str | None) -> np.ndarray:
    """Per-pixel UTC timestamps, falling back to granule start time."""
    try:
        stamps = (ds["time"] + ds["delta_time"]).squeeze(drop=True)
        return np.broadcast_to(stamps.values.reshape(-1, 1), shape)
    except Exception as exc:                                # noqa: BLE001
        LOGGER.warning("Per-pixel time unavailable (%s); using granule start time.", exc)
        stamp = np.datetime64(fallback) if fallback else np.datetime64("NaT")
        return np.full(shape, stamp)


def read_s5p_l2(
    path: str | Path,
    product: str,
    qa_min: float | None = None,
    bbox: Sequence[float] | None = None,
    variable: str | None = None,
    support_vars: Sequence[str] = ("cloud_fraction", "solar_zenith_angle"),
) -> pd.DataFrame:
    """
    Read one Sentinel-5P L2 granule into a tidy, quality-filtered DataFrame.

    Parameters
    ----------
    path         : path to the .nc granule (never modified).
    product      : one of S5P_PRODUCTS ('no2', 'hcho', 'co', 'so2', 'o3').
    qa_min       : qa_value threshold; defaults to the product recommendation.
    bbox         : (lon_min, lat_min, lon_max, lat_max); None keeps the full swath.
    variable     : override the main variable name.
    support_vars : auxiliary variables to attach if present.

    Returns
    -------
    DataFrame with columns:
        time_utc, latitude, longitude, qa_value,
        <product>            main variable in mol m-2
        <product>_molec_cm2  the same in molecules cm-2
        <product>_precision  1-sigma retrieval uncertainty, mol m-2 (if present)
        plus any support variables found.
        Empty DataFrame if no pixel survives filtering (a normal outcome).
    """
    path = Path(path)
    if product not in S5P_PRODUCTS:
        raise ValueError(f"Unknown product '{product}'. Choose from {sorted(S5P_PRODUCTS)}")
    spec = S5P_PRODUCTS[product]
    qa_min = spec.qa_min if qa_min is None else float(qa_min)

    granule_start = None
    with NCDataset(path, "r") as root:
        if "time_coverage_start" in root.ncattrs():
            granule_start = root.getncattr("time_coverage_start")

    ds = xr.open_dataset(path, group="PRODUCT")            # mask_and_scale=True by default
    try:
        varname = variable or _resolve_variable(ds, spec.variable)
        values = ds[varname].squeeze(drop=True)
        lat = ds["latitude"].squeeze(drop=True)
        lon = ds["longitude"].squeeze(drop=True)
        qa = ds["qa_value"].squeeze(drop=True)

        v = values.values.astype("float64")
        la = lat.values.astype("float64")
        lo = lon.values.astype("float64")
        q = qa.values.astype("float64")

        mask = np.isfinite(v) & np.isfinite(la) & np.isfinite(lo) & (q >= qa_min)
        n_total = v.size
        n_qa = int(mask.sum())

        if bbox is not None:
            lon_min, lat_min, lon_max, lat_max = map(float, bbox)
            mask &= (lo >= lon_min) & (lo <= lon_max) & (la >= lat_min) & (la <= lat_max)

        n_kept = int(mask.sum())
        LOGGER.info(
            "%s | %s: %d pixels -> %d after qa>=%.2f -> %d after bbox (%.2f%% kept)",
            path.name, product, n_total, n_qa, qa_min, n_kept, 100.0 * n_kept / max(n_total, 1),
        )
        if n_kept == 0:
            LOGGER.warning("No pixels survived. Orbit may not intersect the bbox, or QA is too strict.")
            return pd.DataFrame()

        times = _observation_times(ds, v.shape, granule_start)

        data = {
            "time_utc": times[mask],
            "latitude": la[mask],
            "longitude": lo[mask],
            "qa_value": q[mask],
            product: v[mask],
            f"{product}_molec_cm2": v[mask] * MOLM2_TO_MOLEC_CM2,
        }

        precision_name = f"{varname}_precision"
        if precision_name in ds.variables:
            data[f"{product}_precision"] = ds[precision_name].squeeze(drop=True).values.astype("float64")[mask]

        df = pd.DataFrame(data)
    finally:
        ds.close()

    for name in support_vars:
        group = SUPPORT_VARS.get(name)
        if group is None:
            LOGGER.warning("No known group for support variable '%s'; skipped.", name)
            continue
        try:
            with xr.open_dataset(path, group=group) as sds:
                if name not in sds.variables:
                    LOGGER.info("Support variable '%s' absent in this product; skipped.", name)
                    continue
                df[name] = sds[name].squeeze(drop=True).values.astype("float64")[mask]
        except (OSError, KeyError) as exc:
            LOGGER.info("Could not read '%s' from %s (%s); skipped.", name, group, exc)

    return df


# =============================================================================
# 3. Gridding (simple area binning, L2 -> regular grid)
# =============================================================================
def grid_swath(
    df: pd.DataFrame,
    value_col: str,
    bbox: Sequence[float],
    resolution: float = 0.05,
) -> xr.Dataset:
    """
    Bin scattered swath pixels onto a regular lat/lon grid.

    Returns a Dataset with 'mean' (cell average) and 'count' (pixels per cell).
    The count layer is not optional: a mean built from one pixel is not the same
    result as a mean built from forty, and every map must be read alongside it.
    """
    if df.empty:
        raise ValueError("Cannot grid an empty DataFrame.")
    if value_col not in df.columns:
        raise KeyError(f"'{value_col}' not in DataFrame. Available: {list(df.columns)}")

    lon_min, lat_min, lon_max, lat_max = map(float, bbox)
    lon_edges = np.arange(lon_min, lon_max + resolution, resolution)
    lat_edges = np.arange(lat_min, lat_max + resolution, resolution)

    counts, _, _ = np.histogram2d(df["latitude"], df["longitude"], bins=[lat_edges, lon_edges])
    sums, _, _ = np.histogram2d(
        df["latitude"], df["longitude"], bins=[lat_edges, lon_edges], weights=df[value_col]
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(counts > 0, sums / counts, np.nan)

    lat_centres = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lon_centres = 0.5 * (lon_edges[:-1] + lon_edges[1:])

    out = xr.Dataset(
        data_vars={
            "mean": (("latitude", "longitude"), means),
            "count": (("latitude", "longitude"), counts.astype("int32")),
        },
        coords={"latitude": lat_centres, "longitude": lon_centres},
        attrs={
            "source_variable": value_col,
            "resolution_deg": resolution,
            "n_pixels_used": int(len(df)),
            "note": "Simple bin average of L2 swath pixels; no area weighting.",
        },
    )
    LOGGER.info(
        "Gridded %d pixels onto %d x %d cells; %.1f%% of cells populated.",
        len(df), len(lat_centres), len(lon_centres),
        100.0 * float((counts > 0).mean()),
    )
    return out


def quicklook(grid: xr.Dataset, out_path: str | Path, title: str = "") -> Path:
    """Save a fast diagnostic PNG. Not a publication figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    mesh = ax.pcolormesh(grid["longitude"], grid["latitude"], grid["mean"], shading="auto")
    fig.colorbar(mesh, ax=ax, label=grid.attrs.get("source_variable", "value"))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(title or grid.attrs.get("source_variable", ""))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    LOGGER.info("Quicklook written to %s", out_path)
    return out_path


# =============================================================================
# 4. CLI
# =============================================================================
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read and grid a Sentinel-5P L2 granule.")
    parser.add_argument("--input", required=True, help="Path to the .nc granule (read-only).")
    parser.add_argument("--product", choices=sorted(S5P_PRODUCTS), help="Product key.")
    parser.add_argument("--variable", default=None, help="Override the main variable name.")
    parser.add_argument("--qa-min", type=float, default=None, help="Override qa_value threshold.")
    parser.add_argument("--bbox", nargs=4, type=float, default=list(BBOX_INDIA),
                        metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    parser.add_argument("--resolution", type=float, default=0.05, help="Grid size in degrees.")
    parser.add_argument("--out-csv", default=None, help="Where to write filtered pixels.")
    parser.add_argument("--out-nc", default=None, help="Where to write the gridded NetCDF.")
    parser.add_argument("--quicklook", default=None, help="Where to write a diagnostic PNG.")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )

    if args.inspect_only:
        inspect_s5p_file(args.input)
        return 0

    if not args.product:
        parser.error("--product is required unless --inspect-only is set.")

    df = read_s5p_l2(args.input, args.product, qa_min=args.qa_min,
                     bbox=args.bbox, variable=args.variable)
    if df.empty:
        LOGGER.warning("Nothing to write.")
        return 1

    col = f"{args.product}_molec_cm2"
    LOGGER.info("Summary of %s: median=%.3e  p05=%.3e  p95=%.3e molec cm-2",
                col, df[col].median(), df[col].quantile(0.05), df[col].quantile(0.95))

    if args.out_csv:
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False)
        LOGGER.info("Wrote %d rows to %s", len(df), args.out_csv)

    if args.out_nc or args.quicklook:
        grid = grid_swath(df, col, args.bbox, args.resolution)
        if args.out_nc:
            Path(args.out_nc).parent.mkdir(parents=True, exist_ok=True)
            grid.to_netcdf(args.out_nc)
            LOGGER.info("Wrote grid to %s", args.out_nc)
        if args.quicklook:
            quicklook(grid, args.quicklook, title=f"{S5P_PRODUCTS[args.product].long_name} (molec cm-2)")

    return 0


if __name__ == "__main__":
    sys.exit(main())