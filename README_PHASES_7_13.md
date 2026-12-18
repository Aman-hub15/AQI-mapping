# Phases 7–13 — AQI mapping, HCHO hotspots, validation, report

Companion to `README.md` (Phases 1–6). This covers everything from the
trained model to the finished report.

| Phase | What it produces | Entry point |
|---|---|---|
| **7** | CPCB AQI engine + daily spatial maps | `src/aqi/`, `src/mapping/` |
| **8** | HCHO composites, climatology, anomalies | `src/hcho_hotspots/hcho_process.py` |
| **9** | Hotspot detection by three methods | `src/hcho_hotspots/hotspot_detect.py` |
| **10** | Fire–HCHO association + transport | `fire_hcho_stats.py`, `transport.py` |
| **11** | Deep learning, gated on criteria | `src/models/deep_learning.py` |
| **12** | Uncertainty, category skill, reproducibility | `src/validation/final_validation.py` |
| **13** | Publication figures + assembled report | `src/report/` |

---

## Quick start

```bash
# Verify the AQI engine against CPCB's own published numbers
python tests/test_aqi.py                    # 21 tests

# Exercise Phases 8-10 end to end on synthetic data with a KNOWN hotspot
python tests/make_synthetic_hcho.py
python -m src.hcho_hotspots.hcho_process --input-dir data/intermediate --freq monthly
python -m src.hcho_hotspots.hotspot_detect \
    --anomalies data/intermediate/hcho_spatial_anomalies_monthly.nc
```

---

# PHASE 7 — AQI AND MAPS

## 7.1 The breakpoints are not negotiable

`src/aqi/breakpoints.py` carries the CPCB National AQI table with its sources
cited inline. **Do not edit it to make a result look better** — these are
published statutory health breakpoints, not tunable parameters.

Sources, all verified:

- CPCB, *About National Air Quality Index* (`cpcb.gov.in`)
- CPCB, *National Air Quality Index (AQI) Calculator* — the official spreadsheet
- CPCB / IIT Kanpur, *National Air Quality Index*, October 2014 Expert Group report
- Arthapedia (Indian Economic Service, GoI) — the worked sub-index values

| Pollutant | 0–50 | 51–100 | 101–200 | 201–300 | 301–400 | 401–500 |
|---|---|---|---|---|---|---|
| PM2.5 | 0–30 | 31–60 | 61–90 | 91–120 | 121–250 | 251–380 |
| PM10 | 0–50 | 51–100 | 101–250 | 251–350 | 351–430 | 431–510 |
| NO₂ | 0–40 | 41–80 | 81–180 | 181–280 | 281–400 | 401–520 |
| SO₂ | 0–40 | 41–80 | 81–380 | 381–800 | 801–1600 | 1601–2620 |
| **CO** | 0–1 | 1.1–2 | 2.1–10 | 10.1–17 | 17.1–34 | 34.1–50 |
| O₃ | 0–50 | 51–100 | 101–168 | 169–208 | 209–748 | 749–1000 |
| NH₃ | 0–200 | 201–400 | 401–800 | 801–1200 | 1201–1800 | 1801–2400 |
| Pb | 0–0.5 | 0.6–1 | 1.1–2 | 2.1–3 | 3.1–3.5 | 3.6–4 |

**CO is in mg/m³. Everything else is µg/m³.** `assert_units()` raises if a CO
value exceeds 80, because passing CO in µg/m³ otherwise returns a sub-index of
500 on every row, forever, silently.

### Note the band edges: 31, not 30

The second band starts at **31** with an index of **51**, not 30/50. This
matters. CPCB's own documentation states the PM2.5 sub-index is 75 at
45 µg/m³:

```
51 + (100 - 51)/(60 - 31) × (45 - 31) = 51 + 23.66 = 74.66  →  75   ✓
50 + (100 - 50)/(60 - 30) × (45 - 30) = 50 + 25.00 = 75.00  →  75   ✗ coincidence
```

At other concentrations the two diverge, so the test suite pins all three of
CPCB's published values to fix the edges.

## 7.2 The three rules the engine enforces

**Linear interpolation within the band:**

```
I_p = (I_HI - I_LO) / (BP_HI - BP_LO) × (C_p - BP_LO) + I_LO
```

**AQI is the MAXIMUM of sub-indices, not an average.** This is what makes it
protective: if one pollutant is Poor, the AQI is Poor even if the other seven
are benign. The dominant pollutant is the argmax.

**Minimum data: ≥ 3 pollutants, at least one of PM2.5 or PM10.** This is why
PM10 must be modelled in Phase 6 and cannot be skipped — without PM2.5 or
PM10 there is no valid AQI at all. `compute_aqi` returns `aqi=None` with a
stated reason when the rule fails, but still returns the individual
sub-indices, which is what CPCB does.

## 7.3 Grid inference — the central risk of this phase

> Grid features **must** be built by the same code path as training features.
> If training used a 10 km radius mean and inference uses a raw 0.01° pixel,
> the model sees a different distribution than it was trained on, and the maps
> are biased in a way **no validation statistic will reveal.**

`src/mapping/grid.py` therefore reuses `src.features.engineer` directly, and
`verify_feature_parity()` refuses to predict when more than 35% of the
training features are absent from the grid.

**Resolution.** 0.1° (~11 km) is the honest default: coarser than the TROPOMI
native 5.5 × 3.5 km, so it does not imply detail the data lacks, and it keeps
an all-India day to ~100k cells. Going finer than native manufactures the
illusion of resolution.

**India masking is not cosmetic.** Without it every map shows predictions over
Pakistan, Nepal and the Arabian Sea, where the model was never trained. Supply
`--india-shapefile`; state which boundary source you used in captions, since
any India boundary represents disputed regions in a particular way.

## 7.4 Two gates before any map is produced

**The physics gate.** Every model is checked with
`interpret.physical_consistency_check` on `blh_daily`. Deeper mixing must mean
lower surface concentration. A model that predicts the opposite has learned an
artefact and will fail precisely where you cannot validate it, so
`predict_grid` refuses to map it.

**The feature parity gate**, above.

## 7.5 Every map carries its availability layer

A map with no gaps shown is a lie about a cloudy day. So:

- cells with ≤ 25% of satellite inputs observed are **hatched**, not blanked —
  the prediction exists (meteorology was available) but rests on little
  satellite information
- `map_confidence` publishes the availability layer as its own figure
- captions state the **native** resolution, not the grid resolution
- the AQI map uses a **discrete** colourbar in CPCB category colours, because
  the AQI is a categorical health message; a continuous ramp actively hinders
  telling Poor from Very poor

`confidence` is **availability**, not a prediction interval. The real interval
comes in Phase 12.

```bash
python -m src.mapping.grid --date 2023-11-05 --bbox 72 21 89 32 --resolution 0.1 \
    --era5-dir data/raw/meteorology/era5 --satellite-dir data/intermediate/gee_grids \
    --fire-grid data/raw/fire/fire_grid_0.1deg_2023-10-01_2024-01-31.csv \
    --india-shapefile data/raw/boundaries/india.shp

python -m src.mapping.predict_grid --grid data/intermediate/grid_features_20231105.csv \
    --pollutants pm25 pm10 no2 co o3 --write-raster

python -m src.mapping.make_maps --predictions outputs/maps/grid_predictions_20231105.csv
```

---

# PHASE 8 — HCHO PROCESSING

## 8.1 Two anomaly fields, and using the wrong one breaks the objective

This is the most important thing in Phases 8–10, and it was found by testing
against a planted hotspot rather than by reasoning.

**A recurring seasonal source is absorbed into its own climatology.** Punjab
burns every October, so October's per-cell baseline over Punjab already
contains the burning enhancement. Measured on synthetic data:

| Quantity | Inside burning box | Outside |
|---|---|---|
| October climatology | 1.71e16 molec/cm² | 9.00e15 |
| October **temporal** anomaly | ~0 — absorbed | ~0 |
| October **spatial** anomaly | 8.01e15 — recovered | −7.4e13 |

So the two fields answer different questions and **both** are needed:

| Field | Question | Use for |
|---|---|---|
| **Temporal** anomaly | "unusual for *this cell* at this time of year" | removing shared seasonality before a correlation |
| **Spatial** anomaly | "unusual compared with *its surroundings* right now" | **hotspot detection** of a recurring source |

Using the temporal anomaly for detection drops cells found inside the true
burning box from 86% to **4%**. The CLI writes both files; use
`hcho_spatial_anomalies_*.nc` for `hotspot_detect`.

## 8.2 Compositing is mandatory, and negatives must survive

A single-day TROPOMI HCHO pixel has signal comparable to its retrieval noise
over most of India. **Negative retrievals are legitimate and must not be
clipped** — clipping biases every subsequent composite upward. On a 10 km
radius mean over tens of pixels, negatives become rare by construction, so
their absence there is expected rather than evidence of clipping.

Minimum observation counts: 1 daily, 3 weekly, 8 monthly, 20 seasonal. The
count layer is written beside every composite and is **not optional** — a
"monthly mean" from two orbits is noise.

**A trap this code now handles:** if you feed it already-monthly GEE grids,
`n_obs` counts *periods*, not retrievals, so a `min_obs` of 8 would mask every
cell. It now prefers the satellite's own `retrieval_count`, detects the
already-composited case, and logs an explicit error if everything is masked.

## 8.3 One year is not a climatology

With a single year, an "anomaly" is a departure from *that year*, not from a
climatological norm. The code warns below three years. Say so in the report.

---

# PHASE 9 — HOTSPOT DETECTION

## 9.1 Method agreement replaces the test set

There is no HCHO ground truth, so validation is **methodological**: if three
methods resting on different assumptions agree, and the regions align with
known burning geography, the result is credible. **Where they disagree is
itself the finding.**

| Method | Assumption | What it uniquely catches |
|---|---|---|
| **1. Robust threshold** (median + k·MAD) | hotspots are a minority | extreme values |
| **2. Spatial clustering** (DBSCAN/HDBSCAN) | a real hotspot is *contiguous* | rejects salt-and-pepper retrieval noise |
| **3. Persistence** | a source exceeds *repeatedly* | separates a source from a passing plume |
| 4. Getis-Ord Gi\* (optional) | formal spatial randomness test | significance without a threshold |

**Why MAD and not mean + k·σ:** the mean and standard deviation are themselves
inflated by the hotspots you are trying to find, which raises the threshold
and hides them. The MAD resists up to 50% contamination. For a normal
distribution σ ≈ 1.4826 × MAD, so `k` stays comparable to a sigma multiple.

**Why eps is in kilometres:** DBSCAN uses the haversine metric with
`eps_km / 6371`, so the neighbourhood is physical. At 30 °N a degree of
longitude is ~96 km against ~111 km for latitude, so a degree-based eps would
be 14% narrower than it is tall.

Validated against the planted hotspot: the statistical threshold alone
admitted 14% false positives and **clustering rejected exactly those**, taking
precision to 100%.

## 9.2 The discipline that replaces a test set

Every threshold is chosen **before** checking whether it gives a pretty
answer, and `threshold_sensitivity()` reports the hotspot count across
k = 2.0–4.0, percentiles 90–99, and persistence fractions 0.3–0.7.

**Publish that table.** A hotspot surviving k = 2.0 through 4.0 is robust; one
appearing only at the loosest threshold is not a finding.

---

# PHASE 10 — FIRE–HCHO AND TRANSPORT

## 10.1 Which statistic to believe

HCHO over India has four sources: biogenic isoprene oxidation
(temperature-driven, the big one), biomass burning, anthropogenic VOCs, and
background methane oxidation. **Fires and biogenic emission both peak in warm,
dry conditions**, so temperature drives both.

Measured against synthetic data with a *known* burning signal in
Punjab/Haryana:

| Statistic | Punjab | Haryana | Verdict |
|---|---|---|---|
| r on raw HCHO | 0.715 | 0.482 | inflated by the biogenic cycle |
| r on temporal anomaly | 0.038 | −0.010 | **signal destroyed** |
| partial r on anomaly | 0.008 | 0.002 | **signal destroyed** |
| **partial r on RAW** | **0.814** | **0.855** | ← **the headline** |

The de-seasonalised versions report ~0 for regions where burning demonstrably
dominates. Reading that as "no association with burning" would be flatly
wrong — and that is what the pipeline did before this was caught.

**Why partial-on-raw is correct:** the biogenic confound is
*temperature-driven*, so regressing out `t2m` removes it **specifically**,
without touching the burning signal, which is not a function of temperature.
That is the point of a partial correlation rather than a blanket
de-seasonalisation.

The full cascade is still reported, because it is the evidence the confound was
handled.

## 10.2 Effective sample size

Daily HCHO and fire series are strongly autocorrelated, so the nominal n
overstates the information content:

```
n_eff = n × (1 − r1x·r1y) / (1 + r1x·r1y)
```

Demonstrated: two independent random walks of n = 60 give `n_eff = 11.8` — 20%
of n. Using the nominal n would overstate significance roughly fivefold. Every
correlation reports both the nominal and the adjusted p.

## 10.3 Negative lags are the control

A correlation peaking at a **negative** lag means HCHO led the fire and cannot
have been caused by it — it signals a shared seasonal driver that survived.
`lag_correlation` labels every lag and warns when the peak lands there. A flat,
symmetric lag profile means seasonality, not causation.

## 10.4 What the transport analysis can and cannot say

**Can:** is HCHO systematically higher downwind than upwind of a fire region,
on the same days? The upwind box is its own control — same season, same
synoptic state, same instrument.

**Cannot:** which fire produced which molecule. That needs a Lagrangian model.

Three things kept distinct, as the brief requires:

| Label | Meaning |
|---|---|
| `SOURCE` | high HCHO with fire in the cell's own neighbourhood |
| `TRANSPORT (candidate)` | no local fire, but fire upwind — **deliberately hedged** |
| `LOCAL` | no local and no upwind fire — urban/industrial VOCs or biogenic |

A **paired** test is used (t-test plus Wilcoxon), because each period
contributes one upwind and one downwind value under the same conditions, so
pairing removes exactly the between-period variance that would swamp the
signal. Trust the Wilcoxon at small n.

**Two stated limitations:** ERA5 10 m wind is the *surface* wind while plumes
often travel in or above the mixed layer, which biases apparent travel
distance low; and periods with mean wind below 1 m/s are skipped, because the
upwind and downwind boxes would overlap.

`hysplit_roadmap()` returns the optional trajectory extension as text, ready
for the future-work section.

---

# PHASE 11 — DEEP LEARNING, GATED

The brief says not to recommend deep learning merely because it is more
complex. This module **refuses to run** until five criteria are met, and names
the one that failed.

| # | Criterion | Why |
|---|---|---|
| 1 | > 10,000 training rows | gradient-boosted trees match or beat neural nets below ~10k on tabular data. At ~2–3k an MLP overfits — a sample-size problem, not a tuning problem |
| 2 | Gradient boosting tuned and plateaued | otherwise "deep learning won" may mean "the baseline was untuned" |
| 3 | Satellite completeness > 70% (LSTM) | an LSTM needs contiguous sequences; at 40–60% missingness you impute the predictor you are exploiting, and the model learns the imputation |
| 4 | Spatial patches exported (CNN) | ~1000× the data volume and a new GEE export; must be shown to add signal first |
| 5 | A specific hypothesis | "it is more advanced" is not one |

```bash
python -m src.models.deep_learning --target pm25 --check-only
```

Writes `deep_learning_gate.json` either way, so the decision is documented.
`train_mlp` uses the **same** CV splitter as the trees — comparing a network
under a random split against a tree under a grouped split would flatter the
network by exactly the leakage the grouped split exists to remove.

---

# PHASE 12 — FINAL VALIDATION

## 12.1 A real prediction interval

Phase 7's confidence map is availability, not an interval. Here quantile
gradient boosting fits the 5th, 50th and 95th conditional percentiles under
the same grouped CV, so the interval is out-of-fold.

Quantile loss (pinball) estimates the conditional quantile **directly** rather
than assuming Gaussian residuals — which matters because PM2.5 residuals are
right-skewed and heteroscedastic. The spread at 300 µg/m³ is far larger than
at 40, so a constant ±1.96σ band would be wrong at both ends.

**Coverage is then verified, including by quartile.** A nominal 90% interval
that actually contains 62% is worse than no interval, because it misleads.
Report the **empirical** figure: nominal coverage is a claim, empirical
coverage is a measurement.

## 12.2 AQI category skill

R² on concentration is not what the product communicates — a category is. So:

- exact-category accuracy
- **within-one-category** accuracy (the practically useful figure)
- **Cohen's kappa**, chance-corrected, because raw accuracy flatters when one
  category dominates, and in the IGP winter "Very poor" does
- the **dangerous-undercall rate**: true Severe reported below Very poor. This
  is the error with real consequences and belongs in the abstract

## 12.3 Reproducibility

Checks the things that actually break reproduction: a pinned environment, raw
manifests, a fixed seed, committed code, a recorded config.

---

# PHASE 13 — REPORT

```bash
python -m src.report.make_figures --target pm25
python -m src.report.build_report --target pm25
```

`build_report` reads the artefacts and fills in the numbers, so the methods
section is generated from what **ran** rather than from memory.

It will not write your discussion or conclusions. It assembles the facts and
inserts the limitations the code knows are true. A generated discussion would
be worth nothing in a viva.

### Figure conventions applied throughout

- axis units always stated — a concentration without a unit is not a result
- a **1:1 line** on every scatter, because a regression line alone hides bias
- the **slope printed**, because a slope below 1 is the regression-to-the-mean
  an AQI product must disclose
- n on every panel
- no figure implies more resolution than the data has

The **confound cascade** figure is the single most important one for
Objective 2: it shows how much of the apparent fire–HCHO relationship was
seasonality and how much was meteorology.

---

# Running order

```bash
# ---- Objective 1 ----
python tests/test_aqi.py
python -m src.mapping.grid --date 2023-11-05 ...
python -m src.mapping.predict_grid --grid data/intermediate/grid_features_20231105.csv
python -m src.mapping.make_maps --predictions outputs/maps/grid_predictions_20231105.csv

# ---- Objective 2 ----
python -m src.hcho_hotspots.hcho_process --input-dir data/intermediate/gee_grids --freq monthly
python -m src.hcho_hotspots.hotspot_detect \
    --anomalies data/intermediate/hcho_spatial_anomalies_monthly.nc      # SPATIAL
python -m src.hcho_hotspots.fire_hcho_stats \
    --anomalies data/intermediate/hcho_anomalies_monthly.nc \            # TEMPORAL
    --fire-grid data/raw/fire/fire_grid_0.1deg_2023-10-01_2024-01-31.csv
python -m src.hcho_hotspots.transport \
    --anomalies data/intermediate/hcho_anomalies_monthly.nc \
    --fire-grid data/raw/fire/fire_grid_0.1deg_2023-10-01_2024-01-31.csv

# ---- Closing out ----
python -m src.models.deep_learning --target pm25 --check-only
python -m src.validation.final_validation --target pm25
python -m src.report.make_figures --target pm25
python -m src.report.build_report --target pm25
```

Note the two different anomaly files: **spatial** for detection, **temporal**
for the correlation. That is not a typo — see 8.1.

---

# Scope tiers

| | Minimum viable | Strong final-year | Publication-level |
|---|---|---|---|
| Domain | IGP box | all India | all India |
| Period | 123 days | 1 year | 3 years (2022–24) |
| AQI pollutants | PM2.5, NO₂ | + PM10, CO, O₃ | + SO₂ with honest weak results |
| Maps | a few dates | daily, full window | daily + seasonal + uncertainty |
| Hotspots | one method | three + agreement | + Getis-Ord, interannual |
| Fire–HCHO | lag-0 raw | + anomaly + partial | + HYSPLIT trajectories |
| Uncertainty | availability layer | quantile intervals | + calibration by quartile |
| AOD | MODIS MAIAC | + INSAT-3D comparison | INSAT-3D diurnal sampling |

**A realistic split for one person:** run Objective 2 over three years (it
needs no CPCB data and is fully scriptable) and Objective 1 over the 123-day
MVP, then state the period asymmetry in the methodology. Hand-downloading
26 stations × 3 years of CPCB is not feasible.

---

# Verification

`docs/VERIFICATION_PHASES_7_13.md` records what was actually run: 21 AQI
tests against CPCB's published values, 18 pipeline tests, the detection
validation against a planted hotspot, and the three bugs found and fixed.

**What is not verified:** `predict_grid` and `make_maps` need trained models
plus gridded GEE exports, which do not exist until Tier 1 runs with real data.
Their guard rails compile clean but the end-to-end map production has not been
exercised. Run it on a single date first and confirm the physics gate passes
before trusting any map.
