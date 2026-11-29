# 🌊 Real-Time Flash Flood & Emergency Rerouting Engine

**UN SDG 11 — Sustainable Cities and Communities**

A production-oriented Python prototype that builds a hydrology-aware digital twin of an urban street network, simulates flash-flood accumulation during extreme rainfall, and compares three routing strategies in real time:

1. **Standard shortest route** — a conventional GPS route that ignores water and can lead a driver into a flooded underpass.
2. **Flood-safe commuter route** — strongly penalizes water above 5 cm and blocks roads deeper than 15 cm.
3. **Emergency ambulance route** — balances speed with a high-clearance limit of 25 cm and an emergency speed factor.

The default map is the **Al Majaz / Buhaira Corniche** area of **Sharjah, UAE**. Any geocodable city or neighbourhood can be entered in the sidebar.

---

## 1. What it does

- Ingests the drivable street graph from **OpenStreetMap** with **OSMnx**.
- Caches the enriched graph as GraphML under `data/cache/` for fast restarts.
- Assigns a realistic elevation and drainage-risk score to every node:
  - **Open-Elevation API** when online.
  - Deterministic, spatially coherent **synthetic DEM** fallback when offline or rate-limited.
  - Underpasses, coastal proximity, local depressions and low DEM percentiles increase risk.
- Classifies roads as:
  - **Dry**: depth < 5 cm
  - **Caution / SUV-passable**: 5–20 cm
  - **Flooded / impassable**: > 20 cm
- Simulates rainfall runoff with:
  - rainfall intensity (0–100 mm/hr) and storm duration,
  - impervious-road runoff coefficients,
  - elevation-ordered upstream flow accumulation,
  - road slope shedding,
  - lane-aware storm-sewer capacity,
  - depression storage and underpass ponding.
- Runs a custom **A\*** search for each routing profile.
- Detects **isolated strongly-connected zones** that no hospital can reach at the 25 cm ambulance threshold.
- Renders an interactive dark-mode **Folium** command map with:
  - color-coded flooded roads,
  - hospital markers,
  - origin/destination markers,
  - side-by-side route polylines,
  - isolated-zone hulls and node overlays.
- Shows KPIs:
  - Passable Network %,
  - Total Flooded km,
  - Route ETA comparison,
  - Network Risk Score.
- Exports flooded-road, route-comparison and scenario-summary CSVs.

---

## 2. Project structure

```text
.
├── app.py                 # Streamlit dashboard, map rendering, KPI cards, exports
├── config.py              # Hydraulic, traffic, colour and UI constants
├── graph_engine.py        # OSM ingestion, cache, synthetic fallback, DEM, hospitals
├── flood_sim.py           # Rainfall-runoff, drainage, ponding, classification
├── router.py              # Custom A*, profile costs, isolated-zone analysis
├── requirements.txt
├── README.md
├── data/
│   └── cache/             # GraphML + JSON sidecars (created on first run)
└── tests/
    ├── test_flood_sim.py
    ├── test_graph_engine.py
    └── test_router.py
```

The runtime modules are intentionally decoupled:

- `graph_engine.py` knows about OSM and terrain but not about routing.
- `flood_sim.py` knows about hydraulics but not about Streamlit.
- `router.py` knows about routing but receives water depths as a plain result object.
- `app.py` orchestrates and renders.

This makes the hydraulic and routing algorithms testable without a browser.

---

## 3. Quick start

### Prerequisites

- Python **3.10+** (tested on Python 3.14)
- Internet access for the first live OSM download and optional Open-Elevation query
- Windows, macOS or Linux

### Install

```bash
cd 2026-11-26-act-as-a-senior-geospatial-6c74446d

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Run

```bash
streamlit run app.py
```

Open the URL printed by Streamlit, normally <http://localhost:8501>.

On the first run, the app:

1. Geocodes the place name.
2. Downloads the drivable OSM graph.
3. Tries Open-Elevation, then falls back to the synthetic DEM if needed.
4. Finds hospitals/clinics and snaps them to the graph.
5. Saves a GraphML cache and a JSON sidecar under `data/cache/`.

Subsequent launches load the cache in a few seconds.

### Offline / demo mode

If OSM or Open-Elevation cannot be reached, the app **does not crash**. It builds a deterministic synthetic Sharjah-style grid with arterial roads, residential streets, a pump‑dependent underpass, hospitals and a synthetic DEM. The UI clearly labels the fallback source.

To force fully offline operation (no network calls at all), set:

```bash
FLOOD_OFFLINE=1 streamlit run app.py
```

### Basemap credentials

The dashboard uses the CARTO Dark Matter basemap. It ships with a default
CARTO tile key. To use your own CARTO account, set these environment
variables before launching (an empty value falls back to the public key-less
tiles):

```bash
# Windows (PowerShell)
$env:CARTO_USER="your_user"; $env:CARTO_KEY="your_key"
# macOS / Linux
CARTO_USER=your_user CARTO_KEY=your_key streamlit run app.py
```

To force a cache refresh after changing the radius or city:

```text
Sidebar → ↻ Refresh network cache
```

### Any city

Enter a place name in **City / neighbourhood**, for example:

- `Al Majaz, Sharjah, United Arab Emirates`
- `Dubai Marina, Dubai, United Arab Emirates`
- `Khan el Khalili, Cairo, Egypt`
- `Colaba, Mumbai, India`
- `HafenCity, Hamburg, Germany`

The analysis radius slider (800–5000 m) controls the size of the graph. Larger radii download more data and take longer on a cold start.

---

## 4. How the model works

### 4.1 Graph and terrain

Each OSM node gets:

- `elevation_m` — Open-Elevation or synthetic DEM.
- `terrain_risk` — weighted combination of low elevation percentile, coastal proximity, underpass exposure and local depression.
- `is_underpass`, `coastal_proximity`, `local_depression`.

Each edge gets:

- `length`, `highway`, `lanes`, `road_width_m`, `speed_kph`.
- `travel_time_s` and `free_flow_time_s`.
- `grade_pct` from node elevations.
- `drainage_capacity_mm_hr` from road class, lanes, slope and tunnel penalty.
- `depression_storage_mm`, `low_point_risk`, `runoff_coefficient`.

Road classes are normalized to a known set (`motorway`, `trunk`, `primary`, `secondary`, `tertiary`, `residential`, `service`, `living_street`, `unclassified`, `track` and their `_link` variants). Unknown OSM classes fall back to `unclassified`.

### 4.2 Synthetic DEM fallback

The synthetic DEM is deterministic for a given place and centre. It combines:

- a west-to-east coastal rise,
- smoothed low-frequency terrain roughness,
- an urban bowl,
- explicit low pockets,
- a small deterministic ripple to avoid perfectly flat slopes.

It is sampled with SciPy's `RegularGridInterpolator`. It is not a survey DEM; it is a reproducible offline analogue designed to create meaningful drainage patterns.

### 4.3 Rainfall-runoff and ponding

For rainfall intensity `i` (mm/hr) and duration `d` (minutes):

```text
total_rain_mm = i × d / 60
direct_runoff_mm = total_rain_mm × runoff_coefficient
upstream_ratio = upstream_area / road_surface_area
upstream_boost = 0.38 × ln(1 + upstream_ratio)
gross_mm = direct_runoff_mm × (1 + upstream_boost)
drainage_mm = capacity_mm_hr × (d / 60) × 0.75
slope_shed_mm = min(35, slope_pct × 7)
depth_cm = max(0, gross_mm − drainage_mm − slope_shed_mm − storage_mm) / 10
```

Low-point risk and underpass exposure increase retained depth. Depressions are detected as local minima in an elevation-ordered flow DAG. A fraction of the upstream runoff ponds in the sink and is overlaid on adjacent low-lying roads.

### 4.4 Routing profiles

| Profile | Water ≤5 cm | 5–15 cm | 15–20 cm | 20–25 cm | >25 cm |
|---|---|---|---|---|---|
| Standard | free flow | free flow | free flow | free flow | free flow |
| Commuter | free flow | strong penalty | blocked | blocked | blocked |
| Ambulance | free flow | mild penalty | mild penalty | moderate penalty | blocked |

The A\* heuristic is straight-line distance divided by the graph's maximum speed and the profile speed factor, preserving admissibility. The cost includes a low-point hazard aversion term. Standard ETA is free-flow travel time; commuter and ambulance ETAs add physically motivated water slowdowns.

### 4.5 Isolated zones

1. Build a directed subgraph containing only edges with depth ≤ 25 cm.
2. Compute strongly-connected components with NetworkX.
3. Multi-source BFS from all hospital nodes.
4. Flag components with at least two nodes that no hospital can reach.
5. Highlight them on the map and report their nearest hospital and centroid distance.

---

## 5. Dashboard guide

### Sidebar

- **City / neighbourhood** — any geocodable place.
- **Analysis radius** — graph size.
- **Try Open-Elevation API** — disable for a fully deterministic synthetic DEM.
- **Refresh network cache** — re-download and re-enrich.
- **Rainfall intensity** — 0–100 mm/hr.
- **Storm duration** — 15–240 minutes.
- **Origin / Destination** — Sharjah presets or `Map-selected point`.
- **Map click sets** — choose whether the next map click moves the origin or destination.
- **Emergency department** — used for hospital accessibility and optional ambulance-to-hospital route.
- **Show dry streets** — reduce visual clutter.
- **Highlight isolated zones** — overlay isolated components.
- **Show ambulance route to hospital** — white dashed response route.

### Map

- Dark CARTO basemap with OSM attribution.
- Green/amber/red road segments for Dry / Caution / Flooded.
- Blue dashed = standard GPS route.
- Green dotted = flood-safe commuter route.
- Red solid = ambulance route.
- White dashed = optional ambulance-to-hospital route.
- Green `A` marker = origin, blue `B` marker = destination.
- Red `+` markers = hospitals/clinics.
- Orange hulls/points = isolated zones.
- Hover over roads for depth, capacity, road class and underpass status.

### KPIs

- **Passable Network %** — share of road kilometres at or below 20 cm.
- **Total Flooded km** — kilometres above 20 cm, plus primary/trunk subset.
- **Route ETA comparison** — standard vs commuter vs ambulance.
- **Network Risk Score** — 0–100 weighted index of flooded fraction, caution fraction, maximum depth, rainfall intensity and critical-road flooding.

### Exports

- Flooded roads CSV (all physical segments, depth, category, capacity, slope, upstream area).
- Route comparison CSV.
- Scenario summary CSV with origin, destination, hospital and isolation statistics.

---

## 6. Testing

Run the test suite:

```bash
pytest -q
```

The tests use a small synthetic graph and do not require network access. They cover:

- deterministic graph enrichment,
- hydraulic threshold classification,
- dry/wet scenario behaviour,
- A\* standard vs commuter vs ambulance constraints,
- isolated-zone detection,
- fallback graph construction.

---

## 7. Reproducibility and performance

- GraphML cache keys include place, radius, network type and cache version.
- The synthetic DEM is seeded from the place name and centre.
- All hydraulic calculations are deterministic.
- A 2,000-node graph typically simulates and routes in well under a second on a laptop.
- The first live OSM download is the slowest step; subsequent launches use the cache.
- Open-Elevation queries are batched and capped at 900 nodes; larger graphs are sampled and nearest-neighbour interpolated.

---

## 8. Data sources and attribution

- **Street network**: © OpenStreetMap contributors, ODbL.
- **Basemap**: CARTO Dark Matter, © OpenStreetMap contributors, © CARTO.
- **Elevation**: [Open-Elevation](https://open-elevation.com/) when available.
- **Hospital fallback coordinates**: approximate Sharjah emergency-care landmarks, snapped to the nearest routable node. They are only used when OSM hospital features are unavailable.
- **Synthetic DEM**: generated by this project; not a survey product.

---

## 9. Limitations and production notes

This is a decision-support prototype, not a certified flood-warning or dispatch system.

It does **not** currently model:

- full 2-D shallow-water hydrodynamics,
- rainfall radar nowcasting or gauge assimilation,
- tide/surge or wave overtopping,
- bridge scour or structural failure,
- traffic demand, congestion and signal optimisation,
- pedestrian or transit evacuation,
- real-time vehicle GPS feeds.

For operational deployment, connect the same interfaces to:

- a calibrated DEM / LiDAR terrain model,
- a storm-sewer GIS and outfall capacity model,
- real-time rainfall radar and SCADA pump telemetry,
- hospital capacity and ambulance availability,
- official emergency closures and incident feeds,
- a proper 2-D hydraulic solver for critical underpasses.

**Never use this prototype as the sole authority for emergency routing.** Validate against civil-defence, municipality and hospital plans.

---

## 10. License and attribution

Code in this repository is provided for research, demonstration and SDG 11 capacity-building. OSM-derived data remains subject to the OpenStreetMap ODbL and attribution requirements. Verify the license of any third-party data before operational use.
