# Landslide Susceptibility Mapping — Sindhupalchok, Nepal

## Problem statement

Sindhupalchok district in Nepal sits in the steep, tectonically active Middle
Hills of the Himalaya and is repeatedly hit by landslides — triggered by the
monsoon, steepened further by the 2015 Gorkha earthquake, and made more
consequential by roads, settlements, and farmland packed into narrow valleys.
Knowing *where* a landslide is likely before the monsoon arrives is more
useful than surveying damage after it happens.

This project builds a **landslide susceptibility map**: for every 30 m pixel
in Sindhupalchok, estimate the probability that the terrain, land cover, and
climate at that location make it prone to landsliding. It does this by:

1. assembling terrain/environmental predictor layers from public data,
2. aligning them all to one common grid,
3. training classifiers against an existing published susceptibility layer
   (used here as ground truth), and
4. comparing model outputs against that ground truth and against each other.

## Study area

- **District**: Sindhupalchok, Bagmati Province, Nepal
- **Boundary**: pulled live from OpenStreetMap via `osmnx`/Nominatim
  (`data.ipynb`), not a static shapefile
- **CRS / resolution**: EPSG:4326, 30 m — dictated by the Copernicus GLO-30
  DEM, which every other layer is aligned to
- **Grid size**: ~2312 × 2198 pixels (~62 km × 65 km bounding box)

## Data sources

| Layer | Source | Notes |
|---|---|---|
| Boundary | OpenStreetMap (Nominatim, `osmnx`) | admin boundary polygon for "Sindhupalchok" |
| DEM | Copernicus GLO-30 (`COPERNICUS/DEM/GLO30`) | mosaicked, clipped to boundary |
| Slope / aspect / hillshade | derived from DEM via `ee.Algorithms.Terrain` | Earth Engine, see pitfall below |
| NDVI | Sentinel-2 SR (`COPERNICUS/S2_SR_HARMONIZED`), 2023 median composite | `(B8-B4)/(B8+B4)` |
| Land cover | ESA WorldCover v200 (2021) | categorical, 8 classes present in study area |
| Rainfall | CHIRPS Daily, 2015–2024 | summed and averaged to mean annual rainfall, native ~5.5 km resolution |
| Roads / rivers | OpenStreetMap (`osmnx`) | rasterized to distance-to-nearest-feature layers, see below |
| Ground-truth susceptibility | METEOR landslide susceptibility dataset ([Zenodo record 8307964](https://zenodo.org/records/8307964)) | continuous 0–1 score, thresholded at 0.5 for the binary training target |

Everything except the ground-truth raster is pulled through Google Earth
Engine and OpenStreetMap in `data.ipynb`; the ground-truth raster is a manual
download (see `README.md`).

## Pipeline (run in this order)

### 1. `data.ipynb` — acquisition
Authenticates Earth Engine, geocodes the district boundary, pulls the DEM and
derives slope/aspect/hillshade from it, builds NDVI from a cloud-filtered
Sentinel-2 composite, clips ESA WorldCover, computes mean annual rainfall
from CHIRPS, and pulls OSM roads/rivers. Exports every raster to `data/raw/`
and writes `config.json`.

### 2. `preprocessing.ipynb` — alignment
The DEM export becomes the reference grid. Every other raster is reprojected
and resampled onto that exact grid (`align_to_reference`), landcover with
nearest-neighbor (it's categorical), everything else bilinear. The published
susceptibility raster is reprojected, clipped to the boundary, and
thresholded at 0.5 to create a binary landslide/no-landslide target. Terrain
routing (flow direction, flow accumulation, TWI) is computed from the filled
DEM using `pysheds`. The OSM roads/rivers vector layers are rasterized and
run through a Euclidean distance transform (in a metric CRS, then aligned
onto the reference grid) to produce `distance_to_road.tif` and
`distance_to_river.tif` — both are anthropogenic/geomorphic landslide
predictors (road cuts and river toe erosion destabilize slopes) that were
otherwise sitting unused as vector files. Outputs land in `data/final/`
(aligned predictors) and `data/processed/` (DEM-adjacent derivatives +
ground truth).

### 3. `eda.ipynb` — exploratory analysis
Loads every processed/final layer and reports summary statistics, per-layer
histograms, spatial maps, a Pearson correlation matrix between continuous
predictors, and the land cover class distribution — a sanity check before
anything gets trained on the data.

### 4. `modeling.ipynb` — training
Stacks 12 predictors (slope, aspect, hillshade, NDVI, rainfall, landcover,
distance to nearest road, distance to nearest river, filled DEM, flow
accumulation, TWI, flow direction) into a feature matrix,
masks to pixels where every predictor and the target are valid, balances
and samples the classes, then trains and grid-searches Random Forest,
XGBoost, and Logistic Regression. Each model is scored (accuracy, AUC,
precision, recall, F1), saved to `models/`, and used to predict a full-area
susceptibility probability map (`data/processed/susceptibility_prediction_*.tif`).

### 5. `visualization.ipynb` — comparison
Lays the ground-truth susceptibility map and every model's predicted map
side by side for visual comparison.

`ground_truth.ipynb` is earlier, exploratory scratch work on the raw METEOR
raster (CRS/bounds inspection, an early clip attempt) that preprocessing.ipynb
now does properly — kept for reference, not part of the run order above.

## A real pitfall worth knowing about

`ee.Algorithms.Terrain()` (used for slope/aspect/hillshade) computes
correctly only if its input DEM is already pinned to a concrete
projection/scale. Reprojecting the DEM *after* running `Terrain()` on it
looks like it should work but doesn't — Earth Engine had already evaluated
the algorithm against an ambiguous default grid and returned an empty image,
which exports as a raster that is **exactly 0 everywhere**, not obviously
broken until you check the numbers. The fix lives in `data.ipynb`:

```python
dem = load_dem(roi_ee).reproject(crs="EPSG:4326", scale=30)   # pin before Terrain()
terrain = ee.Algorithms.Terrain(dem)
```

`preprocessing.ipynb`'s `align_to_reference()` also NaN-fills its output
buffer instead of zero-filling it, and prints raw min/max/mean for every
input before aligning it — so a repeat of this class of bug shows up as a
loud `⚠️ constant raster` warning instead of silently propagating as
plausible-looking zeros.

## Repository layout

```
landslide_susceptibility/
├── data.ipynb            # acquisition (Earth Engine + OSM)
├── preprocessing.ipynb    # alignment, routing, ground-truth prep
├── eda.ipynb              # exploratory analysis + plots
├── ground_truth.ipynb     # exploratory scratch work on the raw METEOR raster
├── modeling.ipynb         # training, evaluation, prediction maps
├── visualization.ipynb    # ground truth vs. model comparison
├── config.json            # study area metadata written by data.ipynb
├── data/
│   ├── raw/                # GEE/OSM exports + downloaded susceptibility.tif
│   ├── processed/          # DEM derivatives, ground truth, prediction maps
│   └── final/               # aligned predictor rasters
└── models/                # trained model .pkl files + comparison CSV
```

## Running it

Needs `ee`, `geemap`, `osmnx`, `rasterio`, `geopandas`, `pysheds`, and the
usual `scikit-learn`/`xgboost`/`pandas`/`matplotlib` stack, plus an
authenticated Earth Engine account (`ee.Authenticate()` opens a browser
OAuth flow — can't be scripted headlessly). Also requires the ground-truth
raster from [Zenodo record 8307964](https://zenodo.org/records/8307964) at
`data/raw/susceptibility.tif` (see `README.md`).

Run notebooks in the order above. `data.ipynb`'s Earth Engine exports are
the slow, network-bound step; everything after it runs on local files.
