# Surface AQI and HCHO Hotspots over India

Satellite-derived surface air quality index over India, and formaldehyde hotspot
detection during biomass-burning periods.

![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/status-research%20code-0a6e78)
![Tests](https://img.shields.io/badge/tests-39%20passing-4a9d5f)
![AQI](https://img.shields.io/badge/CPCB%20AQI-validated%20against%20published%20values-4a9d5f)
![License](https://img.shields.io/badge/license-see%20below-lightgrey)

Two scientific systems sharing one data infrastructure:

| | **Objective 1 — Surface AQI** | **Objective 2 — HCHO hotspots** |
|---|---|---|
| Problem | supervised regression / statistical downscaling | unsupervised anomaly detection + statistical association |
| Ground truth | yes, ~26 CPCB CAAQMS stations | **none** — no operational HCHO network in India |
| Unit of analysis | station × day, then grid cell × day | grid cell × month |
| Temporal need | highest resolution (daily) | highest signal-to-noise (composites) |
| Validation | RMSE, R², bias on held-out stations | method agreement, threshold sensitivity |
| Main failure mode | data leakage → fake accuracy | confounding → fake causation |

Objective 1 needs day-to-day variability so it must never average. Objective 2
needs compositing to lift formaldehyde above its retrieval noise so it must
average. That tension is why these are separate pipelines.

---

## The core problem in one picture

TROPOMI measures a **vertical column**: total molecules from the ground to the
top of the atmosphere. The AQI concerns the bottom ~100 m. The bridge between
them is the depth of the layer the pollution is mixed through:

```
C_surface  ≈  Ω / H_BL

Ω  = boundary-layer column burden   (the satellite measures this)
H  = boundary layer height          (ERA5 supplies this)
```

An identical satellite reading can mean 360 µg/m³ under a 200 m winter
inversion or 36 µg/m³ under a 2000 m summer mixed layer. This is why boundary
layer height is a mandatory model input rather than an optional covariate, and
why ERA5 comes through the CDS API — `blh` is absent from both ERA5-Land and
Earth Engine's ERA5 collection.

Measured on real Tier 0 data: `r(aod_over_blh, pm25) = 0.561`, against a
detection threshold of 0.15 at that sample size.

---

## Quick start

```bash
git clone <your-repo-url> && cd surface_aqi_project
conda env create -f environment.yml && conda activate aqi

# 1. Verify the install
python tests/test_environment.py

# 2. Validate the one file you must create by hand
python -m src.validation.check_stations --stations data/raw/cpcb/stations.csv
#    Do not download anything until this prints PASSED.

# 3. Run both pipelines on synthetic data, today, before any real data arrives
python tests/make_synthetic_data.py        # Objective 1
make TIER=1 master features eda gate
python tests/make_synthetic_hcho.py        # Objective 2, with a planted hotspot
```

The synthetic fixtures exist so that when the real data lands you are debugging
**data**, not code. CPCB downloading alone is 12–18 hours of manual work.

```bash
make help     # every pipeline target, in order
```

---

## Repository structure

```
surface_aqi_project/
├── config/project_config.yaml     single source of truth for every parameter
├── data/
│   ├── raw/                       NEVER MODIFIED. Downloads + .json manifests
│   ├── intermediate/              per-dataset QC output, gridded rasters
│   └── processed/                 analysis-ready tables
├── gee/                           Earth Engine scripts (JavaScript)
├── src/
│   ├── utils/                     config, logging, provenance manifests
│   ├── data_acquisition/          ERA5 (CDS), FIRMS, Earth Engine export
│   ├── preprocessing/             S5P L2 reader, CPCB QC, ERA5 derivation
│   ├── collocation/               the master station-day table
│   ├── features/                  causal feature engineering, leakage audit
│   ├── eda/                       13 diagnostics + 7 figures
│   ├── models/                    splitters, metrics, baselines, zoo, interpret
│   ├── aqi/                       CPCB breakpoints + AQI engine
│   ├── mapping/                   grid inference and publication maps
│   ├── hcho_hotspots/            composites, detection, fire stats, transport
│   ├── validation/                station check, gates, final validation
│   └── report/                    figures and assembled report
└── tests/                         39 tests + two synthetic data generators
```

Raw data is immutable and every raw file carries a `.json` manifest with the
exact request, access date, size and SHA-256. Everything else regenerates from
raw plus code.

---

## Pipelines

<details>
<summary><b>Objective 1 — column to surface, then surface to index</b></summary>

```
[TROPOMI NO2/CO]  [MODIS AOD]  [CPCB 15-min]  [ERA5]  [VIIRS fire]
        └──────────────┴────────────┴───────────┴──────────┘
                              ↓
        QC → collocate (10 km radius mean, join on IST date)
                              ↓
        master table: station × date, causal lags, no leakage
                              ↓
        grouped cross-validation, models with native NaN support
                              ↓
        [PHYSICS GATE: ∂C/∂H must be negative, or no map]
                              ↓
        grid inference (0.1°, India-masked, same feature code path)
                              ↓
        CPCB AQI engine → daily maps + availability layer
```

Two decisions carry the weight:

**NaN versus 0.** An unobserved satellite column stays `NaN` because the
atmosphere was not seen. An absent fire detection becomes `0` because the region
*was* observed and nothing was found. Reversing either corrupts training.

**Same feature code path.** Grid features are built by the identical module
training used. Otherwise the model meets a distribution it never saw and the
maps are wrong in a way no validation statistic reveals.

</details>

<details>
<summary><b>Objective 2 — composite, de-confound, detect three ways</b></summary>

```
[TROPOMI HCHO]              [VIIRS fire]        [ERA5 wind/t2m]
       ↓                          │                    │
  composite monthly + count       │                    │
       ├──────────────┐           │                    │
       ↓              ↓           │                    │
 SPATIAL anomaly   TEMPORAL anomaly│                   │
 (vs neighbours)   (vs own baseline)                   │
       ↓                    └──────┴────────────────────┤
  detect 3 ways:                                        ↓
   1 median + k·MAD                     confound cascade: raw → anomaly
   2 spatial clustering                 → partial (control t2m, blh)
   3 persistence                        + lag analysis, upwind/downwind
   agreement = confidence
```

**The fork is the whole design.** Detection needs the *spatial* anomaly; the
fire correlation needs the *temporal* one. Sending either down the wrong branch
breaks the objective — see [Traps](#traps-that-produce-plausible-output).

</details>

---

## Data sources

| Source | Product | Variables | Native resolution | Access |
|---|---|---|---|---|
| Sentinel-5P / TROPOMI | OFFL L3 via GEE | NO₂, HCHO, CO columns | 5.5 × 3.5 km (CO 7 × 5.5) | Earth Engine |
| MODIS | MCD19A2 MAIAC | AOD 550 nm | 1 km | Earth Engine |
| CPCB CAAQMS | CCR portal, 15-minute | PM2.5, PM10, NO₂, SO₂, CO, O₃, NH₃ | point | manual download |
| ERA5 | single levels | t2m, d2m, sp, u10, v10, **blh**, tp, ssrd | 0.25°, hourly | CDS API |
| VIIRS | FIRMS SNPP standard | active fire, FRP | 375 m | FIRMS API |

**Deliberately excluded.** TROPOMI O₃ is a total column of which ~90% is
stratospheric, and the tropospheric product covers roughly 20°S–20°N, excluding
most of India. Surface ozone is modelled from photochemical proxies instead.

**Unit conventions that bite.** CO is reported in mg/m³ while everything else is
µg/m³. `mol/m² × 6.022e19 = molec/cm²`. MAIAC AOD carries a 0.001 scale factor.
Sanity anchors: if HCHO reads 1e19 you converted twice; if AOD reads 1216 the
scale factor is missing.

---

## Validation

```bash
python tests/test_aqi.py        # 21 tests — the AQI engine
python tests/test_pipeline.py   # 18 tests — QC, lags, splits, leakage
```

### The AQI engine is validated against CPCB's own published numbers

These are external ground truth, not self-consistency checks. CPCB
documentation states the PM2.5 sub-index is 51 at 31 µg/m³, 100 at 60, and 75
at 45:

| Input | Engine output | CPCB published |
|---|---|---|
| PM2.5 = 31 µg/m³ | 51.00 | 51 |
| PM2.5 = 60 µg/m³ | 100.00 | 100 |
| PM2.5 = 45 µg/m³ | 74.66 → **75** | 75 |

The third value is the decisive one: it pins the band edges at **31/51**, not
30/50. With the wrong edges you get 74.1.

### Detection validated against a planted hotspot

Objective 2 has no ground truth, so `tests/make_synthetic_hcho.py` builds data
with a biogenic seasonal cycle everywhere (the confounder) and a burning
enhancement only in a Punjab/Haryana box during Oct–Nov (the real signal):

| Method | Cells | Inside true box | In Oct–Nov |
|---|---|---|---|
| Statistical (robust MAD, k=3) | 508 | 85.6% | 85.8% |
| After spatial clustering | 432 | **100%** | 100% |
| Confirmed by all three methods | 108 | **100%** | — |

Largest cluster centroid (30.75°N, 75.38°E) against a planted truth of ~30.8°N,
75.4°E. The statistical threshold alone admitted 14% false positives and
clustering rejected exactly those — the three-method design working as intended.

### Two hard gates

`src/validation/run_gate.py` checks config, units, master table and science
before any model is trained. `predict_grid.py` refuses to produce a map from a
model whose boundary-layer partial dependence is positive, because a model that
predicts *higher* surface concentration under a *deeper* mixed layer has learned
an artefact and will fail precisely where it cannot be validated.

---

## Traps that produce plausible output

Three of these were found by integration-testing against data with a known
answer planted in it. None raises an error.

<details>
<summary><b>1. A recurring source is absorbed into its own climatology</b></summary>

Punjab burns every October, so October's per-cell baseline over Punjab already
contains the burning. Subtracting it removes the signal along with the
seasonality.

| Quantity | Inside burning box | Outside |
|---|---|---|
| October climatology | 1.71e16 | 9.00e15 |
| October *temporal* anomaly | ≈0 — absorbed | ≈0 |
| October *spatial* anomaly | 8.01e15 — recovered | −7.4e13 |

Detection accuracy inside the true box fell from 86% to **4%** on the temporal
anomaly. Fixed with two anomaly fields, each used for its own job.

</details>

<details>
<summary><b>2. De-seasonalising destroys the association you are measuring</b></summary>

The same absorption hits the fire correlation. Against synthetic data where
Punjab and Haryana carry a *known* burning signal:

| Statistic | Punjab | Haryana | Verdict |
|---|---|---|---|
| r on raw HCHO | 0.715 | 0.482 | inflated by the biogenic cycle |
| r on temporal anomaly | 0.038 | −0.010 | signal destroyed |
| partial r on anomaly | 0.008 | 0.002 | signal destroyed |
| **partial r on raw** | **0.814** | **0.855** | confound removed, signal kept |

The pipeline would have reported "no association with burning". The biogenic
confound is *temperature-driven*, so regressing out `t2m` removes it
specifically, without touching a burning signal that is not a function of
temperature.

</details>

<details>
<summary><b>3. A completeness check that masked 100% of cells</b></summary>

The Earth Engine script outputs *already-monthly* composites. Resampling those
monthly gives one input period per cell, so a minimum of eight observations
masked every cell in the grid — silently, logging `0.0% retained`. Now
thresholds on the satellite's own retrieval count, detects the pre-composited
case, and raises an explicit error when everything is masked.

</details>

<details>
<summary><b>4. Missingness is not random, so the product is clear-sky only</b></summary>

Tested on real data: PM2.5 median 142 µg/m³ on days with a satellite
observation against 118.5 on days without. Winter episodes coincide with clear,
stagnant conditions, so the training set is enriched in polluted days. What this
builds is a **clear-sky AQI**, and that belongs in the report.

</details>

<details>
<summary><b>5. Extremes are under-predicted, and the AQI is threshold-defined</b></summary>

The slope of predicted on observed falls below one in the top quartile. Because
AQI categories are defined at thresholds, this means systematically
under-reporting the most severe days — the error with the greatest practical
consequence. Reported by concentration quartile, with a dangerous-undercall rate.

</details>

---

## Known limitations

Structural properties of the measurement system, not defects of the
implementation. Each bounds how the product may be used.

1. **Column ≠ surface.** The mapping depends on the vertical profile.
2. **Temporal mismatch.** One ~13:30 overpass, when the layer is deepest and
   pollution most dilute, used to predict a 24-hour statistic. Quantified as an
   explicit R² ceiling.
3. **Clear-sky bias.** Trained and applied only on days with a retrieval.
4. **Representativeness error.** A 5.5 × 3.5 km pixel against a monitor 20 m
   from a bus depot. Caps achievable R² regardless of model choice.
5. **Regression to the mean.** Extremes under-predicted.
6. **No usable satellite ozone.** Surface O₃ rests on photochemical proxies.
7. **SO₂ and HCHO have poor single-pixel SNR** over most of India.
8. **Fire counts are a lower bound.** Cloud and smoke suppress detection during
   the most intense burning; two overpasses per satellite per day.
9. **Correlation is not causation.** Partial correlation controlling for
   temperature and boundary layer height is the minimum defensible treatment.
10. **Single-level wind.** ERA5 10 m wind, while plumes often travel aloft.
11. **Climatology length.** With one year, an "anomaly" is a departure from that
    year, not from a climatological norm. Three years is the honest minimum.

---

## Documentation

| Document | Contents |
|---|---|
| [`README_PHASES_1_6.md`](README_PHASES_1_6.md) | Acquisition, pipeline, cleaning, storage, modelling |
| [`README_PHASES_7_13.md`](README_PHASES_7_13.md) | AQI, maps, HCHO, hotspots, transport, validation, report |
| [`docs/schema.md`](docs/schema.md) | Every column, its units and fill conventions |
| [`docs/VERIFICATION.md`](docs/VERIFICATION.md) | What was run for Phases 1–6 |
| [`docs/VERIFICATION_PHASES_7_13.md`](docs/VERIFICATION_PHASES_7_13.md) | What was run for Phases 7–13, and the bugs it caught |
| [`config/project_config.yaml`](config/project_config.yaml) | Every parameter, with its rationale |

---

## Reproducibility

1. Raw data is never modified
2. Every raw file carries a `.json` manifest
3. Every parameter lives in `project_config.yaml`, not in a script
4. Random seed 42 fixed wherever randomness appears
5. Every filtering step logs its before/after counts
6. Paths resolve relative to the repository root
7. Notebooks explore; `src/` holds the logic

```bash
conda env export --no-builds > environment.yml   # commit after any change
```

---

## Status

Code for all 13 phases is written and tested. What remains is data, and the
critical path runs through CPCB's manual download portal.

Not yet exercised end to end: `predict_grid.py` and `make_maps.py` need trained
models plus gridded Earth Engine exports, which do not exist until the MVP runs
with real data. Their guard rails compile clean and are unit-tested, but map
production itself is unverified — run it on a single date first and confirm the
physics gate passes before trusting any map.

---

## Citations

- Veefkind, J.P. et al. (2012). TROPOMI on the ESA Sentinel-5 Precursor.
  *Remote Sensing of Environment* **120**, 70–83.
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. *QJRMS* **146**,
  1999–2049.
- Lyapustin, A. et al. (2018). MODIS Collection 6 MAIAC algorithm.
  *Atmospheric Measurement Techniques* **11**, 5741–5765.
- Schroeder, W. et al. (2014). The New VIIRS 375 m active fire detection data
  product. *Remote Sensing of Environment* **143**, 85–96.
- Gorelick, N. et al. (2017). Google Earth Engine. *Remote Sensing of
  Environment* **202**, 18–27.
- Central Pollution Control Board (2014). *National Air Quality Index*.
  CPCB / IIT Kanpur Expert Group, Ministry of Environment, Forest and Climate
  Change, Government of India.

---

## License

**No license has been chosen yet.** Without one, default copyright applies and
nobody may reuse the code. Add a `LICENSE` file before making the repository
public — MIT or BSD-3-Clause are the usual choices for research code.

**Data is licensed separately from this code**, and none of it is redistributed
here:

| Data | Terms |
|---|---|
| Copernicus Sentinel-5P, ERA5 | Copernicus licence — free use with attribution |
| NASA MODIS, VIIRS/FIRMS | generally open; cite the products |
| CPCB CAAQMS | Central Pollution Control Board terms — check before redistributing |

Check each provider's current terms before republishing any derived dataset.
Any India boundary used in the maps represents disputed regions in a particular
way; state which boundary source you used in figure captions.
