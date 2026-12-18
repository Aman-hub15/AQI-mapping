# Surface AQI and HCHO Hotspots over India

Satellite-derived surface air quality index over India, and formaldehyde
hotspot detection during biomass-burning periods.

Two scientific systems sharing one data infrastructure:

| | **Objective 1 — Surface AQI** | **Objective 2 — HCHO hotspots** |
|---|---|---|
| Problem type | supervised regression / statistical downscaling | unsupervised anomaly detection + statistical association |
| Ground truth | yes (CPCB stations) | **none** — India has no operational HCHO network |
| Unit of analysis | station × day, then grid cell × day | grid cell × month/season |
| Key quantity | surface concentration (µg/m³) | column density (molec/cm²), used as-is |
| Temporal need | highest resolution (daily) | highest signal-to-noise (composites) |
| Validation | quantitative (RMSE, R², bias vs held-out stations) | method agreement, sensitivity, physical plausibility |
| Main risk | **data leakage** → fake accuracy | **confounding** → fake causation |

Note the tension: Objective 1 needs day-to-day variability, Objective 2 requires
averaging. This is why they are separate pipelines rather than one.

---

## Quick start

```bash
# 1. Environment
conda env create -f environment.yml
conda activate aqi

# 2. Verify the install
python tests/test_environment.py

# 3. Edit and validate the one file you must create by hand
#    (data/raw/cpcb/stations.csv ships as a template — verify every coordinate)
python -m src.validation.check_stations --stations data/raw/cpcb/stations.csv
#    Do not proceed until this prints PASSED.

# 4. Register for every service (see "Accounts" below) — MOSDAC takes longest

# 5. Run the Tier 0 smoke test end to end (one afternoon)
make tier0
```

---

## Repository layout

```
surface_aqi_project/
├── config/
│   └── project_config.yaml        single source of truth for every parameter
├── data/
│   ├── raw/                       NEVER MODIFIED. Downloads + .json manifests
│   │   ├── cpcb/                  CCR exports + stations.csv + download_log.csv
│   │   ├── tropomi/               L2 granules (verification only, ~10 files)
│   │   ├── insat3d/               MOSDAC HDF5 (optional)
│   │   ├── fire/                  FIRMS CSV (raw / clean / grid / station)
│   │   ├── meteorology/era5/      monthly NetCDF + manifests
│   │   └── gee/                   downloaded Earth Engine exports
│   ├── intermediate/              per-dataset QC output, gridded rasters
│   └── processed/                 cpcb_daily, era5_station_daily, master_*
├── docs/
│   └── schema.md                  column-by-column units and conventions
├── gee/
│   ├── 01_hcho_monthly.js         Objective 2 gridded composites
│   └── 02_station_extraction.js   Objective 1 training features
├── notebooks/                     exploration only — logic lives in src/
├── outputs/
│   ├── eda/                       13 diagnostic CSVs + key_numbers.md
│   ├── figures/                   publication figures
│   ├── maps/                      AQI and hotspot maps
│   ├── models/<target>/           comparison tables, OOF predictions, .joblib
│   └── tables/                    report tables
├── src/
│   ├── utils/                     config, logging, manifests
│   ├── data_acquisition/          era5_download, firms_download, gee_extract
│   ├── preprocessing/             s5p_reader, cpcb_clean, era5_process
│   ├── collocation/               build_master
│   ├── features/                  engineer, leakage_check
│   ├── eda/                       distributions, missingness, relationships,
│   │                              collinearity, figures, run_eda
│   ├── models/                    splitters, metrics, baselines, zoo, train,
│   │                              interpret
│   └── validation/                check_stations, run_gate
└── tests/
```

**Why raw is immutable.** Every QC step writes new files. If a filter turns out
to be wrong, you re-run it; you do not re-download 90 GB. Each raw file carries a
`.json` manifest with the exact request, the access date, the size and a SHA-256,
which is what turns "I downloaded some ERA5" into a defensible methods section.

---

# PART 1 — DATA ACQUISITION

## 1.1 The tier strategy

Do not download everything at once. Three nested tiers for three purposes:

| Tier | Period | Days | Purpose | When |
|---|---|---|---|---|
| **0 — smoke test** | 1–7 Nov 2023 | 7 | prove every script runs end to end | **first** |
| **1 — MVP** | 1 Oct 2023 – 31 Jan 2024 | 123 | build and validate the pipeline | second |
| **2 — full study** | 1 Jan 2022 – 31 Dec 2024 | 1096 | final results, interannual comparison | after Tier 1 works |

**Do not skip Tier 0.** Seven days costs about two hours of downloading and
catches every structural bug — a wrong bounding box, a date-dtype mismatch, a
bad `station_id`, a dead GEE source. Finding the same bug after 18 hours of
manual CPCB downloading costs a week.

**Why Tier 1 is Oct–Jan.** It contains the stubble-burning peak (late Oct to mid
Nov), the winter pollution maximum (Dec–Jan boundary-layer collapse), minimal
cloud, both objectives' signals in one download, and a calendar-year boundary
that forces you to handle year rollover early.

**Why Tier 2 is three years.** One year gives one sample of each season, which
is not a climatology. Three years supports interannual hotspot comparison,
accumulates enough monsoon retrievals to say something, and allows holding out a
full year as a test set.

### Volume and time

| Dataset | Tier 0 | Tier 1 | Tier 2 |
|---|---|---|---|
| GEE station CSV | <1 MB | ~2 MB | ~18 MB |
| GEE gridded GeoTIFF | ~5 MB | ~80 MB | ~700 MB |
| ERA5 (IGP box) | ~20 MB | ~350 MB | ~3 GB |
| CPCB 15-min CSV | ~5 MB | ~90 MB | ~800 MB |
| FIRMS VIIRS CSV | <1 MB | ~15 MB | ~120 MB |
| TROPOMI L2 (verification) | ~4 GB | ~4 GB | ~4 GB |
| **Total** | **~4 GB** | **~5 GB** | **~15 GB** |

| Task | Tier 0 | Tier 1 | Tier 2 |
|---|---|---|---|
| CPCB manual downloads | 1 h | **12–18 h** | 100 h+ |
| ERA5 (queue, unattended) | 30 min | 3–6 h | 1–2 days |
| GEE exports (unattended) | 15 min | 1–2 h | 6–12 h |
| FIRMS | 10 min | 30 min | 2 h |

**CPCB is the bottleneck by an order of magnitude.** Start Tier 1 CPCB downloads
in the background while you build and test everything else on Tier 0.

For Tier 2, hand-downloading 26 stations × 3 years is not realistic. The
sensible option: **run Objective 2 over three years and Objective 1 over the
123-day MVP**, and state that asymmetry in the methodology. Objective 2 needs no
CPCB data at all — only TROPOMI, fire and ERA5, all scriptable.

## 1.2 Accounts — register on day one

| Service | For | Delay | URL |
|---|---|---|---|
| Google Earth Engine | all satellite data | hours | `code.earthengine.google.com` |
| Copernicus CDS | ERA5 | minutes | `cds.climate.copernicus.eu` |
| NASA Earthdata | FIRMS MAP_KEY | minutes | `firms.modaps.eosdis.nasa.gov/api/` |
| Copernicus Data Space | TROPOMI L2 granules | minutes | `dataspace.copernicus.eu` |
| **MOSDAC** | INSAT-3D AOD | **days** | `mosdac.gov.in` |
| CPCB CCR | ground observations | none | `app.cpcbccr.com/ccr/` |

**CDS has a trap.** After registering you must open the *ERA5 hourly data on
single levels* dataset page and **accept the licence**. API requests fail with
403 until you do, and the error message is not obvious.

```
~/.cdsapirc
    url: https://cds.climate.copernicus.eu/api
    key: <your-personal-access-token>

shell
    export FIRMS_MAP_KEY="your_key_here"      # never commit a key
```

## 1.3 Dataset reference

| Dataset | Source | Variables | Units | Resolution | Access | Essential? |
|---|---|---|---|---|---|---|
| TROPOMI NO₂ | `COPERNICUS/S5P/OFFL/L3_NO2` | `tropospheric_NO2_column_number_density` | mol/m² | 5.5×3.5 km | GEE | **yes** |
| TROPOMI HCHO | `..._L3_HCHO` | `tropospheric_HCHO_column_number_density` | mol/m² | 5.5×3.5 km | GEE | **yes** (Obj 2) |
| TROPOMI CO | `..._L3_CO` | `CO_column_number_density` | mol/m² | 7×5.5 km | GEE | **yes** |
| TROPOMI SO₂ | `..._L3_SO2` | `SO2_column_number_density` | mol/m² | 5.5×3.5 km | GEE | optional, weak |
| TROPOMI O₃ | `..._L3_O3` | — | — | — | — | **skip** |
| MODIS MAIAC AOD | `MODIS/061/MCD19A2_GRANULES` | `Optical_Depth_055` | unitless | 1 km | GEE | **yes** |
| INSAT-3D AOD | MOSDAC | AOD | unitless | 4 km | HDF5 order | optional |
| CPCB CAAQMS | CCR portal | 7 pollutants | µg/m³, CO mg/m³ | point, 15 min | manual | **yes** (Obj 1) |
| ERA5 | CDS | 8 variables | SI | 0.25°, hourly | `cdsapi` | **yes** |
| VIIRS fire | FIRMS | lat, lon, FRP, confidence, type | MW | 375 m | HTTP API | **yes** (Obj 2) |

### Scale factors and conversions — memorise these

```
mol/m² → molec/cm² :  × 6.02214076e19
MAIAC AOD          :  × 0.001          (raw 1216 → 1.216)
ERA5 tp            :  × 1000           (m → mm)
ERA5 ssrd          :  ÷ 3600           (J/m² → W/m²)
1 Dobson Unit      :  4.4615e-4 mol/m²
```

### Order-of-magnitude sanity anchors

These catch a broken pipeline in five seconds.

| Product | Clean | Polluted / IGP |
|---|---|---|
| NO₂ tropospheric column | 1–3 ×10¹⁵ molec/cm² | 5×10¹⁵ – 4×10¹⁶ |
| HCHO tropospheric column | 2–5 ×10¹⁵ | 1 – 2.5×10¹⁶ |
| CO total column | ~1.8×10¹⁸ | 3 – 5×10¹⁸ |
| AOD 550 nm | 0.1–0.3 | 0.4–2.5 |
| BLH daily mean | — | 400–1100 m |

If HCHO shows 10¹⁹, you converted twice. If it shows 10⁻⁴ and you expected
molec/cm², you did not convert at all. If AOD shows 1216, the scale factor is
missing; if 0.0012, it was applied twice.

### What NOT to download

| Dataset | Why not |
|---|---|
| TROPOMI O₃ | total column, ~90% stratospheric; tropospheric product is ~20°S–20°N only |
| TROPOMI L2 for the full period | terabytes, no benefit over GEE L3 |
| MERRA-2, IMDAA (now) | redundant with ERA5; add only as a sensitivity test |
| MODIS fire as primary | 1 km misses the small agricultural fires VIIRS 375 m detects |
| All ~550 CPCB stations | download cost is prohibitive; 26 well-chosen stations suffice |
| ERA5 pressure levels | you need surface + BLH; pressure levels multiply volume ~30× |
| CAMS / composition reanalysis | would make it a model-vs-model study, not observational |

## 1.4 CPCB — the hard one

No public bulk historical API. Route: `app.cpcbccr.com/ccr/` → CAAQM dashboard →
**Advance Search** → State → City → Station → parameters → **15-minute** →
date range.

**Download 15-minute data, not the portal's hourly or daily averages.** The
portal aggregates do not pass the same representativeness checks and you cannot
audit how they treated missing hours. A portal daily mean built from four valid
hours looks identical to one built from twenty-four; your `_n_hours` column,
computed from 15-minute data, distinguishes them.

**Request limit is about one week per station per request.**

```
requests ≈ ceil(123 days / 7) × 26 stations = 18 × 26 = 468
```

**Download station by station, not week by week.** Complete all 18 weeks for
PB001 before starting PB002. If you run out of time you then have complete
records for some stations rather than fragments of all of them.

### Filename convention — enforced by code

```
<station_id>_<ShortName>_<YYYYMMDD>_<YYYYMMDD>.csv
PB001_Ludhiana_20231001_20231007.csv
```

`cpcb_clean.process_directory` takes the station id as `f.stem.split("_")[0]`.
The part before the first underscore **must** match `stations.csv` exactly.
Using the whole stem would fragment each station into 18 separate ids and
quietly destroy every downstream join.

### Anatomy of a CCR export

```
Central Pollution Control Board
Station Name : Anand Vihar, Delhi - DPCC
City : Delhi
Period : 01-10-2023 to 07-10-2023

From Date,To Date,PM2.5 (ug/m3),PM10 (ug/m3),NO2 (ug/m3),CO (mg/m3),Ozone (ug/m3)
01-10-2023 00:00,01-10-2023 00:15,86.4,201.3,44.2,1.12,18.7
01-10-2023 00:15,01-10-2023 00:30,88.1,205.0,None,1.09,17.9
01-10-2023 00:30,01-10-2023 00:45,-999,198.2,45.6,1.15,NA
```

Six structural traps, all handled by `read_cpcb_file`:

1. **The preamble length varies** — 6 lines, 10 lines, sometimes a blank in the
   middle. The header row is *located* by searching for a date column, not
   assumed at a fixed line.
2. **Two date columns.** `From Date` is the start of the interval — use it.
   `To Date` would shift every reading by 15 minutes.
3. **Day-first dates.** `01-10-2023` is 1 October. `pd.to_datetime` defaults to
   month-first and would silently relabel your whole October as January.
4. **CO is mg/m³**, everything else µg/m³.
5. **Null tokens vary within one file**: `None`, `NA`, `-`, empty, `-999`.
6. **Column names vary across stations**: `Ozone (ug/m3)` vs `O3 (ug/m3)`,
   `PM2.5 (ug/m3)` vs `PM2.5(ug/m3)`.

## 1.5 Station selection

Apply in order:

1. Inside the MVP box (lat 21–32, lon 72–89)
2. Operational for the whole window — a station commissioned in December is
   useless for an October study
3. Reports PM2.5 plus at least two other pollutants
4. **Geographic spread.** Delhi has dozens of stations within a few satellite
   pixels. Twenty of them give you twenty highly correlated rows per day and one
   effective location. Take three or four, spend the rest elsewhere.
5. **At least three stations well outside the IGP** — they test whether the
   model generalises spatially rather than memorising the IGP.

Target: ~26 stations, max 4 per city, ≥ 8 metro groups.

## 1.6 Acquisition commands

```bash
# ERA5 — one file per month, skips what already exists, writes manifests
python -m src.data_acquisition.era5_download \
    --start 2023-10 --end 2024-01 --bbox 72 21 89 32 \
    --outdir data/raw/meteorology/era5

# FIRMS VIIRS — 10-day chunks, type==0 filter, IST date conversion
python -m src.data_acquisition.firms_download \
    --map-key "$FIRMS_MAP_KEY" --source VIIRS_SNPP_SP \
    --bbox 72 21 89 32 --start 2023-10-01 --end 2024-01-31 \
    --stations data/raw/cpcb/stations.csv --outdir data/raw/fire

# GEE station features — run three times for the radius sensitivity test
for R in 5000 10000 25000; do
  python -m src.data_acquisition.gee_extract \
      --project ee-your-project --stations data/raw/cpcb/stations.csv \
      --start 2023-10-01 --days 123 --radius $R --folder gee_exports --monitor
done

# GEE gridded composites: paste gee/01_hcho_monthly.js into the Code Editor
```

`gee_extract` runs a **source audit** first: one `getInfo()` per collection
reporting how many images it contributes. A source returning zero produces a
fully masked band, Earth Engine drops the property, and the column vanishes from
the CSV — a failure that otherwise surfaces three phases later as a mysterious
`n=0` correlation.

---

# PART 2 — THE DATA PIPELINE

## 2.1 Objective 1

```
[TROPOMI NO2/CO]  [MODIS/INSAT AOD]  [CPCB 15-min]  [ERA5 hourly]
       |                  |                |             |
       +------------------+-------+--------+-------------+
                                  |
        (1) ACQUISITION — versioned, logged, immutable raw store
                                  |
        (2) QUALITY CONTROL — per-dataset rules, never in place
                                  |
        (3) TEMPORAL COLLOCATION — align to a common IST day
                                  |
        (4) SPATIAL COLLOCATION — satellite/met grids -> station points
                                  |
        (5) MASTER TABLE — one row = station x date
                                  |
        (6) EDA — distributions, missingness, seasonality, physics checks
                                  |
        (7) FEATURE ENGINEERING — cyclic time, lags, ratios
                                  |
        (8) MODEL HIERARCHY — mean -> climatology -> linear -> trees
                                  |
        (9) VALIDATION — grouped + temporal CV, per-pollutant, per-season
                                  |
       (10) GRID INFERENCE — same features rebuilt on a 0.05-0.1 deg grid
                                  |
       (11) AQI ENGINE — CPCB sub-indices -> AQI -> dominant pollutant
                                  |
       (12) MAPS + UNCERTAINTY LAYER
```

## 2.2 Objective 2

```
[TROPOMI HCHO]     [VIIRS/MODIS fire]     [ERA5 wind/met]
      |                     |                     |
  QC + subset        confidence + type==0    u,v,blh,t2m,tp
      |                     |                     |
  Grid to a common 0.05-0.1 deg grid; daily -> weekly -> monthly
                            |
   (1) HCHO COMPOSITES (daily/8-day/monthly/seasonal) + obs counts
                            |
   (2) BURNING PERIOD IDENTIFICATION (fire time series, thresholds)
                            |
   (3) CLIMATOLOGY + ANOMALY FIELD (HCHO minus its own seasonal baseline)
                            |
   (4) HOTSPOT DETECTION
         Method 1: robust statistical threshold (median + k*MAD, percentiles)
         Method 2: spatial clustering (DBSCAN/HDBSCAN) or Getis-Ord Gi*
         Method 3: persistence (exceedance frequency across days/seasons)
                            |
   (5) METHOD INTERCOMPARISON — agreement map, threshold sensitivity
                            |
   (6) FIRE-HCHO STATISTICS — Pearson/Spearman, lag 0..N, PARTIAL correlation
                            |
   (7) TRANSPORT ANALYSIS — wind vectors, upwind/downwind composites
                            |
   (8) SOURCE vs DOWNWIND ATTRIBUTION (with explicit uncertainty)
                            |
   (9) FINAL HOTSPOT MAPS: event / seasonal / persistent
```

**Block 3 is the one most people skip and the one that saves the project.**
Raw HCHO vs fire gives you a seasonality-driven correlation; *anomalies* give
you something arguable. HCHO over India has four sources — biogenic isoprene
oxidation (temperature-driven), biomass burning, anthropogenic VOCs, and
background methane oxidation. Fires and biogenic emissions both peak in
warm/dry periods, so raw correlation is inflated by shared seasonality. Block
6's partial correlation controlling for temperature and BLH is what separates a
project report from a defensible result.

## 2.3 Execution order

```bash
# PHASE 3b — per-dataset processing
python -m src.preprocessing.cpcb_clean \
    --indir data/raw/cpcb --out data/processed/cpcb_daily.csv
python -m src.preprocessing.era5_process \
    --era5-dir data/raw/meteorology/era5 \
    --stations data/raw/cpcb/stations.csv \
    --out data/processed/era5_station_daily.csv

# PHASE 4 — collocation, then features (TWO steps, do not skip the second)
python -m src.collocation.build_master \
    --cpcb data/processed/cpcb_daily.csv \
    --era5 data/processed/era5_station_daily.csv \
    --satellite data/raw/gee/satellite_features_stations_daily_r10000m.csv \
    --fire data/raw/fire/fire_station_features_2023-10-01_2024-01-31.csv \
    --stations data/raw/cpcb/stations.csv \
    --out data/processed/master_station_day.csv

python -m src.features.engineer \
    --master data/processed/master_station_day.csv \
    --out data/processed/master_features.csv

# PHASE 5 — EDA
python -m src.eda.run_eda --master data/processed/master_features.csv

# GATE — must be OPEN before Phase 6
python -m src.validation.run_gate \
    --master data/processed/master_features.csv --tier 1

# PHASE 6 — modelling
python -m src.models.train --target pm25 --scheme grouped --log-target
python -m src.models.train --target pm25 --scheme temporal --log-target
python -m src.models.train --target pm25 --scheme spatiotemporal --log-target
```

**`build_master` and `engineer` are two separate steps.** Everything after
Phase 4 reads `master_features.csv`, not `master_station_day.csv`. Pointing the
gate or the EDA at the wrong file produces `n=0` failures that look like data
problems but are file problems; `run_gate` now refuses to run on an
un-engineered table and names the fix.

## 2.4 Collocation design

**Spatial: radius mean for satellite, nearest for ERA5.**

The satellite's information content is a 5.5 × 3.5 km area, so an area average
is the honest match, and averaging *n* approximately independent pixels reduces
retrieval noise as ~√n. Larger radii reduce noise but increase
representativeness error, so there is an optimum — found empirically by
exporting at 5, 10 and 25 km and comparing correlation with the ground label.

ERA5 at 0.25° is genuinely smooth at that scale, so nearest-neighbour is
adequate. BLH is the exception near coastlines and terrain.

**Representativeness error sets a ceiling on R².** A roadside monitor sits 20 m
from a bus depot; its NO₂ is genuinely higher than the 5.5 × 3.5 km average
around it. Neither instrument is wrong — they measure different things. Published
satellite-to-surface PM2.5 models report cross-validated R² of roughly 0.6–0.85.
**If you report 0.95, you have leakage, not skill.**

**Temporal: predict the AQI-day statistic, but compute the overpass window too.**

The target must be the 24-h mean / max-8h, because that is what the AQI is
defined on; a model trained on overpass-window concentrations would produce
something that is not an AQI. But the overpass window is computed as well,
because `corr(pm25, pm25_overpass)²` is the **honest ceiling** on what a single
~13:30 snapshot can constrain. Typical result: r ≈ 0.87, so R² ceiling ≈ 0.76,
with the daily mean about 1.3× the afternoon mean.

Distances use exact chord geometry on the unit sphere, never degrees. At 30°N
one degree of longitude is ~96 km while one degree of latitude is ~111 km, so a
"0.1 degree box" is 14% narrower than it is tall.

---

# PART 3 — DATA CLEANING

## 3.1 CPCB quality control — six rules

Applied by `cpcb_clean.quality_control`. **QC masks values, it does not drop
rows**: the timestamp grid stays intact, which is what makes the later
resampling and completeness counts correct.

| # | Rule | Justification |
|---|---|---|
| 1 | drop duplicate timestamps | overlapping weekly downloads double-weight those hours |
| 2 | remove 999, 9999, −999, −9999 | logger sentinels; one 9999 shifts a daily PM2.5 mean by ~400 µg/m³ |
| 3 | remove negatives | a concentration cannot be negative |
| 4 | **remove exact zeros** | a continuous analyser averaging 15 min never outputs exactly 0.00; an exact zero means "logger offline" |
| 5 | remove above physical ceilings | PM2.5 > 1500, PM10 > 3000 etc. |
| 6 | remove stuck-sensor runs | ≥ 12 identical consecutive records = 3 hours of bit-identical output |

**Ceilings are deliberately generous.** Delhi genuinely exceeds 900 µg/m³ PM2.5
during severe winter episodes. A ceiling of 500 would delete your most
scientifically interesting days. The purpose is catching order-of-magnitude
faults, not smoothing the distribution. **Do not tighten them to make a model
fit better** — that is data manipulation, and extreme events are exactly what an
AQI product must predict.

**`stuck_run` counts records, not hours.** 12 for 15-minute data, 6 for hourly.
Pass `--stuck-run 6` if you fed it hourly data.

### Reading the QC log

```
QC pm25 : 412/2688 removed (sentinel 0, negative 3, zero 288, ceiling 0, stuck 121)
```

| Dominant rule | Meaning | Action |
|---|---|---|
| zeros | analyser goes offline frequently | common, tolerable; check surviving completeness |
| stuck | instrument or logger faulty | candidate for exclusion |
| ceiling > 0 | investigate manually | before trusting anything from that station |
| total > ~20% | | drop the station from the MVP |

## 3.2 AQI averaging mathematics

| Pollutant group | Statistic | Formula |
|---|---|---|
| PM2.5, PM10, NO₂, SO₂, NH₃ | 24-hour mean | mean over the IST day, ≥ 16 valid hours |
| CO, O₃ | max 8-hour rolling mean | max over the day of the 8-hour means |

The second exists because CO and O₃ health effects are tied to shorter
exposures, and because ozone has a strong afternoon peak that a 24-hour mean
would flatten out of existence.

Worked example — ozone 06:00–17:00 IST (µg/m³):

| Hour | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O₃ | 20 | 28 | 41 | 60 | 82 | 101 | 118 | 130 | 126 | 108 | 84 | 55 |

The rolling 8-hour mean is first defined at hour 13:

- ending 13:00 → 72.5
- ending 14:00 → 85.75
- ending 15:00 → 95.75
- ending 16:00 → **101.1** ← the daily max 8-h mean
- ending 17:00 → 100.5

Note this is well below the instantaneous peak of 130. Using the peak would
systematically overstate the ozone sub-index.

**The completeness thresholds are the mechanism that stops a "daily mean" built
from three night-time hours entering the training set.** `_n_hours` is retained
so you can test in Phase 6 whether restricting to days with 20+ valid hours
reduces error — you cannot run that test if you discarded the count.

**`dropna(how="all")`, not `how="any"`.** A day with valid PM2.5 but missing O₃
is still a usable training row for the PM2.5 model. `how="any"` would silently
reduce the dataset to the intersection of all pollutants, often less than half.

## 3.3 Satellite quality control

| Product | Variable | Recommended `qa_value` |
|---|---|---|
| NO₂ | `nitrogendioxide_tropospheric_column` | **> 0.75** |
| HCHO | `formaldehyde_tropospheric_vertical_column` | **> 0.50** |
| CO | `carbonmonoxide_total_column` | **> 0.50** |
| SO₂ | `sulfurdioxide_total_vertical_column` | **> 0.50** |

Two things to internalise:

**`qa_value` is a composite score**, built from cloud fraction, surface albedo,
snow/ice, sun glint, geometry, saturation and retrieval convergence. Raising the
threshold removes several problems at once, and it removes **more data in the
monsoon than in winter** — missing data is not random.

**GEE has already applied these filters.** Earth Engine's L3 collections filter
at 0.75 for tropospheric NO₂ and 0.50 for other products (0.80 for AER_AI);
**O₃ is not filtered**. Do not filter twice. The thresholds above apply only to
local Level-2 granules read with `s5p_reader.py`.

**Negative HCHO is legitimate and must not be clipped.** TROPOMI HCHO is
retrieved by differential absorption against a reference; over clean regions the
true signal is comparable to retrieval noise, so individual pixels can be
negative. Clipping introduces a positive bias in every subsequent average. On a
10 km radius mean over tens of pixels, negatives become rare by construction —
that absence is expected, not evidence of clipping.

## 3.4 Fire filtering — `type == 0` is the critical line

| `type` | Meaning |
|---|---|
| 0 | presumed vegetation fire ← **keep only this** |
| 1 | active volcano |
| 2 | other static land source (gas flares, steel plants, brick kilns) |
| 3 | offshore |

Type 2 sources burn continuously, year after year. Left in, your
persistence-based hotspot detection will identify refineries as India's most
persistent "fire hotspots" and your fire–HCHO correlation will be contaminated
by an industrial signal that is not biomass burning at all. **In a report about
biomass burning, that is a disqualifying error.**

Confidence filtering (`l`/`n`/`h` for VIIRS, 0–100 for MODIS) is a **choice with
consequences**: rerun your key results with `l` and `h` in Phase 12 and report
whether conclusions change.

**`str.zfill(4)` on `acq_time` is essential.** FIRMS stores 01:30 as the integer
`130`; without padding, `"2023-11-05 130"` fails to parse or parses as 13:00.

## 3.5 The fill asymmetry — the single most important rule

| Absence means | Correct fill |
|---|---|
| satellite column absent on a day | **NaN** — the atmosphere was not observed |
| fire detections absent in a cell-day | **0** — the region was observed, no fire found |

Filling a satellite column with zero tells the model "there was no NO₂ that
day", which is false and corrupts training. Leaving fire as NaN discards every
genuine zero-fire day, which is most of the record.

## 3.6 Missingness is not random

Satellite missingness is MAR at best and MNAR in practice. Cloud blocks
retrieval, and cloudy days differ systematically from clear days — wet
deposition, different boundary layer, different photochemistry.

Your model is trained only on clear days and applied only on clear days, so the
product is a **clear-sky AQI**, not an all-weather AQI. `eda_missingness.py`
tests this formally. The usual IGP result:

```
no2_col missingness is INFORMATIVE: pm25 median 142.0 when observed vs
118.5 when missing (d=0.31, p=2.4e-05). Report this as a limitation.
```

Satellite data is *more* available on high-pollution days, because winter
episodes coincide with clear, stagnant conditions. Arguably helpful for an AQI
product, but it must be quantified and stated.

## 3.7 Leakage — five types

| Type | Mechanism | Detection | Fix |
|---|---|---|---|
| **temporal** | a feature uses future information | grep for `center=True`, `bfill` | causal features only |
| **spatial** | train and test share near-duplicate stations | `check_station_clustering` | group by `metro_group` |
| **target** | a feature derived from the label | `check_label_leakage` | features from satellite/met/fire only |
| **preprocessing** | scaler/imputer fitted on all data | `fit_transform` outside a Pipeline | fit inside CV folds |
| **duplicate** | same station-day twice | `df.duplicated([...])` | deduplicate in the join |

Spatial is the dangerous one. Delhi contributes several stations inside a handful
of satellite pixels; a random split lets the model score well by memorising
"Delhi in November is high", and it will then fail completely over Madhya
Pradesh — which is the entire use case.

**Causal temporal features:**

```python
# ❌ leakage: a centred 3-day mean at day d uses day d+1
df["x_roll3"] = df["x"].rolling(3, center=True).mean()

# ❌ leakage: without groupby, shift(1) at station B's first row
#    returns station A's last value
df["x_lag1"] = df["x"].shift(1)

# ✅ causal, grouped, and gap-aware (see engineer.add_lag_features)
prev = df.groupby("station_id")["_date_dt"].shift(1)
valid = (df["_date_dt"] - prev).dt.days <= 2
df["x_lag1"] = df.groupby("station_id")["x"].shift(1).where(valid)
```

The gap guard matters: without it, `shift(1)` across a data gap returns whatever
row happens to precede the current one, which may be weeks earlier.

---

# PART 4 — STORAGE AND REPRODUCIBILITY

## 4.1 Three-layer storage

| Layer | Path | Rule |
|---|---|---|
| **raw** | `data/raw/` | immutable. Downloads + `.json` manifests. Git-ignored. |
| **intermediate** | `data/intermediate/` | per-dataset QC output, gridded rasters. Regenerable. |
| **processed** | `data/processed/` | analysis-ready tables. Regenerable from raw + code. |

Everything except `raw/` is reproducible by re-running code. `raw/` is the only
thing you cannot regenerate, which is why it is never modified and always
manifested.

## 4.2 Manifests

Every raw download gets `<file>.json` beside it:

```json
{
  "target": "era5_single_levels_202310.nc",
  "dataset": "reanalysis-era5-single-levels",
  "source": "Copernicus Climate Data Store",
  "request": { "variable": ["2m_temperature", "..."], "area": [32, 72, 21, 89] },
  "downloaded_utc": "2026-12-02T18:14:22+00:00",
  "size_bytes": 148312064,
  "sha256": "...",
  "citation": "Hersbach et al. (2020) ..."
}
```

`src/utils/manifest.py` writes and verifies these. `verify_manifest()` re-hashes
a file and detects corruption.

## 4.3 Files you create by hand

Exactly three. Everything else is downloaded or generated.

| # | File | Rows | Time | Blocks |
|---|---|---|---|---|
| 1 | `data/raw/cpcb/stations.csv` | 20–30 | 1–2 h | **everything** — four modules read it |
| 2 | `data/raw/cpcb/download_log.csv` | ~468 | 2 min each | provenance defensibility |
| 3 | `config/project_config.yaml` | ~40 lines | 20 min | reproducibility |

Plus `docs/schema.md` as living documentation.

### stations.csv

| Column | Required | Validation |
|---|---|---|
| `station_id` | **yes** | unique, `XX###`, **never change once assigned** |
| `cpcb_station_name` | **yes** | copy-paste the exact portal string |
| `city` | **yes** | |
| `latitude`, `longitude` | **yes** | 6–38 / 68–98, **4+ decimals** |
| `metro_group` | recommended | the CV grouping key |
| `state`, `station_type`, `agency`, `pollutants`, `notes` | no | |

**Verify every coordinate.** Paste `lat,lon` into a map and confirm it lands in
the right city — this catches transposition immediately, since `77.3160,28.6469`
lands in Kazakhstan. Four decimals is ~11 m; two decimals is ~1.1 km (tolerable
against a 5.5 km pixel); **one decimal is ~11 km and is not acceptable.**

`src/validation/check_stations.py` automates eight checks including a
transposition detector and exact chord-distance proximity search. **Run it until
it prints PASSED before downloading anything** — every download is keyed to a
`station_id`, and fixing an id afterwards means renaming hundreds of files.

## 4.4 Git

`.gitignore` excludes `data/`, `outputs/`, `*.nc`, `*.h5`, `*.tif`, `*.joblib`,
`.cdsapirc` and `*.key`. Code and config are tracked; data and derived artefacts
are not. The repository stays small and clonable; the data is reproducible from
the manifests.

```bash
conda env export --no-builds > environment.yml   # commit this
```

## 4.5 Reproducibility rules

1. Raw data is never modified
2. Every raw file has a manifest
3. Every parameter lives in `project_config.yaml`, not in a script
4. Random seed 42 everywhere randomness appears
5. Every filtering step logs its before/after counts
6. Paths are relative, resolved from `project_root()`
7. Notebooks explore; `src/` holds the logic
8. Three manual files are version-controlled and validated

---

# PART 5 — THE VALIDATION GATE

Four gates, all green before any model is trained:

| Gate | Checks | Blocking |
|---|---|---|
| **G1 config** | config parses, seed set, stations unique and in-India, ≥ 8 groups | yes |
| **G2 units** | every median in its plausible range, PM2.5 ≤ PM10, CO in mg/m³ | yes |
| **G3 master** | row count for tier, no duplicates, required columns exist and are non-null, fire zero-filled, ERA5 ~100% | yes |
| **G4 science** | `aod_over_blh` vs `pm25` ≥ 0.45, BLH improves on raw AOD by ≥ 0.08, `no2_col` vs `no2` ≥ 0.35, BLH vs PM2.5 negative | tier ≥ 1 only |

```bash
python -m src.validation.run_gate --master data/processed/master_features.csv --tier 1
```

**Gate 4 is skipped at tier 0** because scientific validity is not evaluable on
seven days. At n ≈ 170 the detection threshold for a correlation is

```
r_crit ≈ 1.96 / sqrt(n) ≈ 0.15
```

and the boundary-layer trapping mechanism is a December–January phenomenon. A
weak BLH correlation on one November week is not a finding either way.

## The three numbers to record before modelling

`run_eda.py` writes `outputs/eda/key_numbers.md`:

1. **Group-mean baseline R²** (station × month) — the bar your model must
   **beat**, under a grouped split where station identity is unavailable
2. **Temporal mismatch ceiling R²** — the cap your model must **not exceed**;
   above it means leakage
3. **Core physical correlation** — `r(aod_over_blh, pm25)` vs `r(aod_055, pm25)`;
   the improvement is the justification for the BLH feature

Recording them *before* modelling is what stops you rationalising a result
afterwards.

## If a Gate 4 check fails

These are scientific, not mechanical, so the response is diagnostic.

**`aod_over_blh` does not beat raw AOD.** In order: confirm `blh_daily` is in
metres with a plausible diurnal range; confirm the station extraction picked the
nearest cell; try `blh_overpass` and `blh_min` instead of the daily mean, since
the relevant mixing depth may not be the average; try `aod_rh_corrected`. If none
helps, **report the negative result** — it is a legitimate finding that ERA5 BLH
at 0.25° does not resolve the relevant variability, and it argues for IMDAA at
12 km.

**`no2_col` vs `no2` is weak.** Test all three radii. Restrict to days with high
`no2_col_count`. Exclude traffic-type stations, whose representativeness error is
largest. Confirm your column is tropospheric rather than total.

**Fire–HCHO correlation is weak.** Expected at daily resolution, because HCHO
retrieval noise dominates. Aggregate to 3-day or weekly composites and retest.
Restrict to Punjab/Haryana cells and to October–November. If it appears only in
composites, **that is your finding**, and it dictates that Objective 2 operates
on composites.

A documented negative result with a physical explanation is a stronger
contribution than a positive one you cannot defend.

---

# PART 6 — MODELLING NOTES

## Splitting

| Split | Tests | Verdict |
|---|---|---|
| random | nothing useful | **never use** |
| temporal | extrapolation to unseen dates at known stations | secondary |
| **grouped spatial** | prediction at a city never seen | **primary — the use case** |
| spatio-temporal | both | strictest; the conservative number |

An **embargo** of 3 days is inserted at every temporal boundary, because a
31 December training row and a 1 January test row are strongly correlated and
`*_lag1`/`*_lag2` features straddle the boundary explicitly.

## Missing data decides the algorithm

Satellite columns are 40–60% missing.

| Strategy | Consequence |
|---|---|
| drop incomplete rows | training set falls to ~40%, becomes clear-sky-only |
| impute | median imputation destroys the signal you are modelling |
| **native NaN handling** | model learns a default direction per split ← **use this** |

`HistGradientBoostingRegressor`, XGBoost and LightGBM handle NaN natively.
Random Forest, Extra Trees and SVR are wrapped with an imputer inside the
pipeline. Missingness indicator features are added because Phase 5 shows
missingness is informative *and* they are available at grid inference time.

## Metrics

**R² and r² are not the same.** R² penalises bias and scale; Pearson r² does
not. A model predicting exactly half the truth has r = 1.0 and R² deeply
negative. Report both — the gap is your systematic error.

**Pool out-of-fold predictions before computing R².** Averaging per-fold R²
gives a more flattering number, because each fold is measured against its own
variance.

## Expected out-of-fold R²

| Target | Primary predictor | Expected | Note |
|---|---|---|---|
| `pm25` | `aod_over_blh` | 0.55–0.75 | flagship result |
| `pm10` | `aod_over_blh` | 0.45–0.65 | coarse mode less AOD-correlated |
| `no2` | `no2_col_over_blh` | 0.45–0.65 | steep urban gradients hurt |
| `co` | `co_col` | 0.35–0.55 | column is free-troposphere-weighted |
| `o3` | **none** | 0.40–0.60 | t2m, ssrd, NO₂, HCHO — a photochemistry emulator |
| `so2` | `so2_col` (weak) | 0.15–0.35 | retrieval noise dominates; report honestly |

## The Phase 7 gate

`interpret.physical_consistency_check(model, X, "blh_daily")` must show a
**decreasing** partial dependence. A model with good R² that predicts *higher*
PM2.5 under a *deeper* boundary layer has learned a spurious correlation and will
fail catastrophically where you cannot validate it. **Do not generate maps from
such a model.**

## Deep learning — the honest case for deferring

Criteria for revisiting, all of which must hold:

```
[ ] training rows > 10,000  (needs Tier 2: 3 years and/or 60+ stations)
[ ] gradient boosting properly tuned and plateaued
[ ] satellite completeness > 70% on the subset used (for LSTM)
[ ] spatial patches exported and shown to add signal (for CNN)
[ ] a specific hypothesis about what the architecture captures that trees
    cannot — not "it is more advanced"
```

At ~2,000 rows and 60 features, the established result on tabular data is that
gradient-boosted trees outperform neural networks below roughly 10,000 samples.
An LSTM needs regular contiguous sequences, and imputing the 40–60% missing
predictor to supply them creates an artefact the LSTM will happily learn. A CNN
needs patches rather than radius means — about 1000× the data volume.

`--include-mlp` adds a small MLP so the comparison table is complete and it can
lose fairly. **A documented decision not to use a method, with criteria, is
stronger than an undertrained CNN-LSTM scoring worse than a random forest.**

---

# Known limitations to state in the report

1. **Column ≠ surface.** TROPOMI measures a vertical column; the AQI concerns
   the bottom ~100 m. The mapping depends on the vertical profile, which is why
   BLH is a mandatory input.
2. **Temporal mismatch is structural.** One ~13:30 snapshot per day, at the time
   when the boundary layer is deepest and pollution most diluted, used to predict
   a 24-hour statistic. Quantified by the ceiling number.
3. **Clear-sky bias.** Retrievals fail under cloud; cloudy days differ
   systematically. The product is a clear-sky AQI.
4. **Representativeness error.** A 5.5 × 3.5 km pixel versus a monitor 20 m from
   a bus depot. Sets a hard ceiling on R² that is not the model's fault.
5. **CPCB AQI needs PM10.** The National AQI requires ≥ 3 sub-indices with at
   least one of PM2.5/PM10. PM10 frequently drives winter IGP AQI, so it is
   modelled. NH₃ is dropped with justification or taken from ground data only.
6. **No usable satellite O₃.** Total column is ~90% stratospheric; the
   tropospheric product is restricted to roughly 20°S–20°N. Surface O₃ is
   modelled from photochemical proxies.
7. **SO₂ and HCHO have poor single-pixel SNR.** SO₂ is the weakest sub-index;
   HCHO hotspot detection must operate on composites.
8. **Fire counts are a lower bound.** Cloud and smoke suppress detections during
   the most intense burning, only two overpasses per satellite per day, and
   reporting suggests burning in northwest India has shifted later in the
   afternoon in recent years.
9. **Regression to the mean.** Models under-predict high values. Since AQI
   categories are threshold-defined, this means systematically under-reporting
   "Severe" days — quantified by `by_concentration.csv`.
10. **Correlation is not causation.** Fire–HCHO association is confounded by
    shared seasonality with biogenic emissions; partial correlation controlling
    for temperature and BLH is the minimum defensible treatment.

---

# Phase status

```
[~] Phase 0  — Setup and accounts
[~] Phase 1  — Programming foundations
[x] Phase 2  — Dataset familiarisation
[~] Phase 3  — Data acquisition (Tier 0 -> Tier 1 -> Tier 2)
[x] Phase 4  — Collocation and master table
[x] Phase 5  — EDA
[x] Phase 6  — Surface pollutant modelling
[ ] Phase 7  — AQI engine and spatial maps
[ ] Phase 8  — HCHO processing
[ ] Phase 9  — Hotspot detection
[ ] Phase 10 — Transport analysis
[ ] Phase 11 — Deep learning (deferred, criteria defined)
[ ] Phase 12 — Final validation
[ ] Phase 13 — Report
```

---

# Citations

- **TROPOMI** — Veefkind, J.P. et al. (2012). TROPOMI on the ESA Sentinel-5
  Precursor. *Remote Sensing of Environment* 120, 70–83.
- **ERA5** — Hersbach, H. et al. (2020). The ERA5 global reanalysis. *QJRMS*
  146, 1999–2049.
- **MAIAC** — Lyapustin, A. et al. (2018). MODIS Collection 6 MAIAC algorithm.
  *AMT* 11, 5741–5765.
- **VIIRS fire** — Schroeder, W. et al. (2014). The New VIIRS 375 m active fire
  detection data product. *Remote Sensing of Environment* 143, 85–96.
- **Earth Engine** — Gorelick, N. et al. (2017). Google Earth Engine.
  *Remote Sensing of Environment* 202, 18–27.
- **CPCB** — Central Pollution Control Board, Government of India. National Air
  Quality Index methodology.

Verify the CPCB AQI breakpoints against the authoritative CPCB publication
before implementing the AQI engine in Phase 7. **Do not invent breakpoints.**
