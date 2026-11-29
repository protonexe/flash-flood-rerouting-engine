# Contributing to the Flash Flood Rerouting Engine

This is a research and demonstration prototype. Contributions are welcome for:

- Documentation improvements
- Test coverage expansion
- Model calibration and validation studies
- Integration with real-time data feeds (rainfall radar, gauge networks)
- Deployment and production engineering

**Note:** This code does not replace certified flood warning systems. Any shipping code must be reviewed against official emergency-response procedures and validated with local topographic and hydrologic data.

---

## Local Development

### Prerequisites

- Python 3.10 or newer
- Git
- An OSM-capable internet connection for live data (optional; synthetic fallback works offline)

### Quick Start (Automated Launcher)

**Windows:**
```bash
# Double-click run.bat, or from a terminal:
run.bat
```

**macOS / Linux:**
```bash
# Make executable and run:
chmod +x run.sh
./run.sh
```

### Manual Start

```bash
# Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run app.py
```

### Run Tests

```bash
pytest -v
```

---

## Testing Philosophy

The model intentionally uses **synthetic data** for reproducibility and reliability. All tests:

1. Run without network access (no live OSM or Open-Elevation calls)
2. Produce deterministic results on each execution
3. Cover edge cases (empty graphs, extreme rainfall, complete blockages)

### Adding Tests

Tests should use `build_synthetic_graph()` to create a small unit graph. Avoid direct HTTP calls in tests — import a fixture function instead.

Example:

```python
def test_my_feature(enriched_graph):
    G = enriched_graph
    # Your test logic here
    assert result is not None
```

The `enriched_graph` fixture in `tests/test_flood_sim.py` demonstrates the recommended pattern.

---

## Model Customization

### Hydraulic Parameters (config.py)

All hydraulic defaults are tunable in [config.py:8-41](config.py:8-41):

- Rainfall coefficient (road runoff behavior)
- Drainage efficiency (90% by default)
- Depth thresholds (5 cm dry / 20 cm caution / 25 cm ambulance)
- Relative weights in the risk score

To calibrate to a specific city, run scenarios with the observed rainfall record and adjust these parameters to reproduce the documented flood extents.

### Routing Profiles (config.py:69-100)

The `PROFILES` dictionary defines three routing behaviors. To add a new profile:

1. Add a key to `PROFILES` with your profile name
2. Customize `ignore_water`, `hazard_aversion`, `max_depth_cm`, `caution_cm`, `speed_factor`, and `dash_array`
3. Use `a_star_route()` with your new key in the dashboard

Example profile:

```python
"rescue":
    {
        "ignore_water": False,
        "hazard_aversion": 5.0,
        "max_depth_cm": 30.0,
        "caution_cm": 10.0,
        "speed_factor": 1.2,
        "dash_array": "10 5",
        "label": "Rescue vehicle",
        "short_label": "Rescue",
        "color": "#ffd700",
    }
```

---

## Architecture Notes

### Module Independence

The core stack is designed for modular testing without a browser:

- `graph_engine.py` — OSM and ground truth (terrain, hospitals)
- `flood_sim.py` — Hydrology and classification
- `router.py` — Pathfinding and component analysis
- `app.py` — UI orchestration (can be run headless)

To test hydraulics without a map, import only `flood_sim`:

```python
from flood_sim import simulate_flood
G = build_synthetic_graph(...)
flood = simulate_flood(G, 55, 90)
print(flood.risk_score)
```

---

## Performance Expectations

| Graph size | Description | Sim + Route time |
|------------|-------------|------------------|
| ~2,000 nodes | Large urban area (e.g., Dubai Marina) | < 2 sec |
| ~500 nodes | Smaller neighbourhood (Sharjah Al Majaz) | < 0.6 sec |
| ~100 nodes | Synthetic test fixture | < 0.2 sec |

If simulation time exceeds a few seconds for a 2,000-node graph, check disk I/O or increase the `graph_cache_size_mb` constant in [config.py:45](config.py:45).

---

## Limitations and Future Work

For production purposes, consider integrating:

- ** calibrated terrain model** (LiDAR or high-resolution DEM)
- **real-time rainfall radar** or gauge assimilation via MQTT/webhook
- ** storm-sewer GIS** for sewer capacity constraints
- ** 2-D shallow-water solver** (e.g., SURGO, FDLE) for critical culverts/bridges
- ** ambulance fleet telemetry** for optimized dispatch
- ** governor traffic signals** aware of flood hazards

---

## Data Attribution

**Street network**: © OpenStreetMap contributors, ODbL. Include attribution in any display.

**Elevation**: Open-Elevation (when used); otherwise synthetic. Do not attribute synthetic DEM to any external source.

**Hospitals**: Sharjah emergency-care presets are approximate landmarks. Replace with OSM or local authority data for operational use.

---

## Reporting Issues

When filing an issue, include:

1. A minimal runnable example and reproduction steps
2. Expected vs observed behavior
3. Python version, OS, and any error stack traces
4. Whether you're using live OSM synthetic fallback or offline mode

If you can provide a GraphML dump (compressed) with a reproducible scenario, that greatly speeds debugging.