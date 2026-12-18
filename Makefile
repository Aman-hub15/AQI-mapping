# Makefile - the canonical pipeline order.
#
# Edit the variables below, then run targets in order. Every target names the
# script it calls, so the Makefile doubles as executable documentation.
#
#   make help        list targets
#   make check       validate stations.csv + environment
#   make tier0       Tier 0 smoke-test processing chain
#   make pipeline    full processing chain (assumes data is downloaded)
#   make models      train pm25 under all three CV schemes

# ---- EDIT THESE ------------------------------------------------------
EE_PROJECT   ?= ee-your-project
START        ?= 2023-10-01
END          ?= 2024-01-31
START_MONTH  ?= 2023-10
END_MONTH    ?= 2024-01
DAYS         ?= 123
TIER         ?= 1
BBOX         ?= 72 21 89 32
RADIUS       ?= 10000
TARGET       ?= pm25

# ---- Derived paths ---------------------------------------------------
PY        := python
STATIONS  := data/raw/cpcb/stations.csv
CPCB      := data/processed/cpcb_daily.csv
ERA5      := data/processed/era5_station_daily.csv
SAT       := data/raw/gee/satellite_features_stations_daily_r$(RADIUS)m.csv
FIRE      := data/raw/fire/fire_station_features_$(START)_$(END).csv
MASTER    := data/processed/master_station_day.csv
FEATURES  := data/processed/master_features.csv

.PHONY: help check env stations test download-era5 download-fire download-gee \
        clean-cpcb process-era5 master features eda gate models tier0 pipeline \
        clean-outputs

help:
	@echo "Surface AQI / HCHO project - pipeline targets"
	@echo ""
	@echo "  SETUP"
	@echo "    make env             create the conda environment"
	@echo "    make check           verify environment + stations.csv"
	@echo "    make test            run unit tests (no data needed)"
	@echo ""
	@echo "  ACQUISITION (needs accounts; see README Part 1)"
	@echo "    make download-era5   ERA5 via CDS API"
	@echo "    make download-fire   VIIRS via FIRMS (needs FIRMS_MAP_KEY)"
	@echo "    make download-gee    start the GEE station export"
	@echo "    CPCB is MANUAL - see README section 1.4"
	@echo ""
	@echo "  PIPELINE"
	@echo "    make clean-cpcb      QC + AQI-compliant daily aggregation"
	@echo "    make process-era5    derive RH/wind, IST days, station extract"
	@echo "    make master          join all four sources"
	@echo "    make features        engineer causal features  <-- do not skip"
	@echo "    make eda             13 diagnostics + 7 figures + key_numbers.md"
	@echo "    make gate            validation gate (TIER=$(TIER))"
	@echo "    make models          train $(TARGET), all three CV schemes"
	@echo ""
	@echo "  PHASES 7-13"
	@echo "    make test-aqi        21 AQI tests vs CPCB published values"
	@echo "    make synth-hcho      synthetic HCHO/fire/ERA5 with a known hotspot"
	@echo "    make objective1      grid -> predict -> maps"
	@echo "    make objective2      hcho -> hotspots -> fire-stats -> transport"
	@echo "    make dl-gate         deep-learning criteria check"
	@echo "    make validate        intervals, category skill, reproducibility"
	@echo "    make figures report  publication figures + assembled report"
	@echo "    make phase7-13       all of the above"
	@echo ""
	@echo "  COMPOSITE"
	@echo "    make tier0           TIER=0 processing chain"
	@echo "    make pipeline        full chain from downloaded data"

env:
	conda env create -f environment.yml

test:
	$(PY) tests/test_pipeline.py

stations:
	$(PY) -m src.validation.check_stations --stations $(STATIONS)

check:
	$(PY) tests/test_environment.py
	$(PY) -m src.validation.check_stations --stations $(STATIONS)

# ---- Acquisition -----------------------------------------------------
download-era5:
	$(PY) -m src.data_acquisition.era5_download \
	    --start $(START_MONTH) --end $(END_MONTH) --bbox $(BBOX) \
	    --outdir data/raw/meteorology/era5

download-fire:
	@test -n "$$FIRMS_MAP_KEY" || (echo "ERROR: export FIRMS_MAP_KEY first"; exit 1)
	$(PY) -m src.data_acquisition.firms_download \
	    --map-key "$$FIRMS_MAP_KEY" --source VIIRS_SNPP_SP \
	    --bbox $(BBOX) --start $(START) --end $(END) \
	    --stations $(STATIONS) --outdir data/raw/fire

download-gee:
	$(PY) -m src.data_acquisition.gee_extract \
	    --project $(EE_PROJECT) --stations $(STATIONS) \
	    --start $(START) --days $(DAYS) --radius $(RADIUS) \
	    --bbox $(BBOX) --folder gee_exports --monitor
	@echo ""
	@echo "Download the CSV from your Drive folder into data/raw/gee/ ,"
	@echo "named: satellite_features_stations_daily_r$(RADIUS)m.csv"

# ---- Pipeline --------------------------------------------------------
clean-cpcb:
	$(PY) -m src.preprocessing.cpcb_clean --indir data/raw/cpcb --out $(CPCB)

process-era5:
	$(PY) -m src.preprocessing.era5_process \
	    --era5-dir data/raw/meteorology/era5 --stations $(STATIONS) --out $(ERA5)

master:
	$(PY) -m src.collocation.build_master \
	    --cpcb $(CPCB) --era5 $(ERA5) --satellite $(SAT) --fire $(FIRE) \
	    --stations $(STATIONS) --out $(MASTER)

features:
	$(PY) -m src.features.engineer --master $(MASTER) --out $(FEATURES)

eda:
	$(PY) -m src.eda.run_eda --master $(FEATURES) --stations $(STATIONS) \
	    --outdir outputs/eda --figdir outputs/figures

gate:
	$(PY) -m src.validation.run_gate --master $(FEATURES) \
	    --stations $(STATIONS) --config config/project_config.yaml --tier $(TIER)

models:
	$(PY) -m src.models.train --master $(FEATURES) --target $(TARGET) \
	    --scheme grouped --log-target
	$(PY) -m src.models.train --master $(FEATURES) --target $(TARGET) \
	    --scheme temporal --log-target
	$(PY) -m src.models.train --master $(FEATURES) --target $(TARGET) \
	    --scheme spatiotemporal --log-target

# ---- Composite -------------------------------------------------------
tier0:
	$(MAKE) TIER=0 clean-cpcb process-era5 master features eda gate

pipeline: clean-cpcb process-era5 master features eda gate
	@echo ""
	@echo "Pipeline complete. If the gate is OPEN, run: make models"

clean-outputs:
	rm -rf outputs/eda/* outputs/figures/* outputs/models/*
	@echo "Outputs cleared. Raw and processed data untouched."

# =====================================================================
# PHASES 7-13
# =====================================================================
MAPDATE ?= 2023-11-05
RES     ?= 0.1
FREQ    ?= monthly
FIREGRID?= data/raw/fire/fire_grid_0.1deg_$(START)_$(END).csv
GEEGRIDS?= data/intermediate/gee_grids
SHP     ?=

.PHONY: test-aqi grid predict maps hcho hotspots fire-stats transport \
        dl-gate validate figures report objective1 objective2 phase7-13 synth-hcho

test-aqi:
	$(PY) tests/test_aqi.py

synth-hcho:
	$(PY) tests/make_synthetic_hcho.py

# ---- Phase 7: AQI and maps ----
grid:
	$(PY) -m src.mapping.grid --date $(MAPDATE) --bbox $(BBOX) \
	    --resolution $(RES) --era5-dir data/raw/meteorology/era5 \
	    --satellite-dir $(GEEGRIDS) --fire-grid $(FIREGRID) \
	    $(if $(SHP),--india-shapefile $(SHP),)

predict:
	$(PY) -m src.mapping.predict_grid \
	    --grid data/intermediate/grid_features_$(subst -,,$(MAPDATE)).csv \
	    --models-dir outputs/models --pollutants pm25 pm10 no2 co o3 \
	    --resolution $(RES) --write-raster

maps:
	$(PY) -m src.mapping.make_maps \
	    --predictions outputs/maps/grid_predictions_$(subst -,,$(MAPDATE)).csv \
	    --outdir outputs/figures --stations $(STATIONS) --resolution $(RES)

# ---- Phases 8-10: HCHO ----
hcho:
	$(PY) -m src.hcho_hotspots.hcho_process --input-dir $(GEEGRIDS) \
	    --out-dir data/intermediate --freq $(FREQ)

# NOTE: detection uses the SPATIAL anomaly; the temporal one absorbs a
# recurring source into its own climatology. See README_PHASES_7_13.md 8.1
hotspots:
	$(PY) -m src.hcho_hotspots.hotspot_detect \
	    --anomalies data/intermediate/hcho_spatial_anomalies_$(FREQ).nc \
	    --var hcho_spatial_anomaly --outdir outputs/hcho

# NOTE: the correlation uses the TEMPORAL anomaly for the cascade, and
# reports partial-on-RAW as the defensible statistic.
fire-stats:
	$(PY) -m src.hcho_hotspots.fire_hcho_stats \
	    --anomalies data/intermediate/hcho_anomalies_$(FREQ).nc \
	    --fire-grid $(FIREGRID) --era5-dir data/raw/meteorology/era5 \
	    --outdir outputs/hcho

transport:
	$(PY) -m src.hcho_hotspots.transport \
	    --anomalies data/intermediate/hcho_anomalies_$(FREQ).nc \
	    --era5-dir data/raw/meteorology/era5 --fire-grid $(FIREGRID) \
	    --outdir outputs/hcho --figdir outputs/figures

# ---- Phases 11-13 ----
dl-gate:
	$(PY) -m src.models.deep_learning --master $(FEATURES) \
	    --target $(TARGET) --check-only

validate:
	$(PY) -m src.validation.final_validation --master $(FEATURES) \
	    --models-dir outputs/models --target $(TARGET) --outdir outputs/report

figures:
	$(PY) -m src.report.make_figures --models-dir outputs/models \
	    --target $(TARGET) --outdir outputs/figures

report:
	$(PY) -m src.report.build_report --target $(TARGET) --outdir outputs/report

# ---- Composites ----
objective1: grid predict maps
objective2: hcho hotspots fire-stats transport
phase7-13: test-aqi objective1 objective2 dl-gate validate figures report
	@echo ""
	@echo "Phases 7-13 complete. Report at outputs/report/report_$(TARGET).md"
