"""Central configuration for the flash-flood rerouting prototype.

All tunable hydraulic, traffic and interface constants live here so that the
simulation can be calibrated without touching the algorithms.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

APP_TITLE = "Sharjah Flash Flood & Emergency Rerouting Engine"
APP_ICON = "🌊"
DEFAULT_PLACE = "Al Majaz, Sharjah, United Arab Emirates"
DEFAULT_CENTER = (25.3230, 55.3830)  # Al Majaz / Buhaira Corniche
DEFAULT_RADIUS_M = 2400
DEFAULT_NETWORK_TYPE = "drive"

DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_DIR = DATA_DIR / "cache"
CACHE_VERSION = "v1"

# Classification thresholds (cm), exactly as specified in the brief.
DRY_MAX_CM = 5.0
CAUTION_MAX_CM = 20.0
ABSOLUTE_MAX_DEPTH_CM = 150.0

# Runoff and hydraulic assumptions.
NODE_LOCAL_AREA_M2 = 120.0
DEFAULT_LANES = 2
LANE_WIDTH_M = 3.25
SHOULDER_WIDTH_M = 1.5
MIN_ROAD_WIDTH_M = 5.0
DRAINAGE_SYSTEM_EFFICIENCY = 0.75
BASE_DEPRESSION_STORAGE_MM = 2.0
PONDING_DELIVERY_FACTOR = 0.35
MAX_POND_DEPTH_CM = 120.0

# Synthetic terrain / deterministic fallback.
SYNTHETIC_DEM_GRID = 112
SYNTHETIC_DEM_SEED_SALT = "sdg11-flash-flood-sharjah-v1"
OPEN_ELEVATION_URL = "https://api.open-elevation.com/api/v1/lookup"
OPEN_ELEVATION_MAX_NODES = 900
OPEN_ELEVATION_BATCH = 100
OPEN_ELEVATION_TIMEOUT_S = 10
HTTP_USER_AGENT = "sdg11-flood-rerouter/1.0 (research prototype; contact: geospatial@example.org)"

# Speed defaults (km/h). OSM maxspeed wins when it can be parsed.
HIGHWAY_SPEED_KPH: dict[str, float] = {
    "motorway": 100.0,
    "motorway_link": 55.0,
    "trunk": 80.0,
    "trunk_link": 50.0,
    "primary": 60.0,
    "primary_link": 40.0,
    "secondary": 50.0,
    "secondary_link": 35.0,
    "tertiary": 40.0,
    "tertiary_link": 30.0,
    "residential": 30.0,
    "living_street": 20.0,
    "service": 15.0,
    "unclassified": 30.0,
    "road": 30.0,
    "track": 15.0,
}

# Nominal storm-sewer / drainage capacity (mm/hr) before lane and slope
# adjustments. Tunnels are deliberately low because they depend on pumps.
HIGHWAY_DRAINAGE_MM_HR: dict[str, float] = {
    "motorway": 96.0,
    "motorway_link": 74.0,
    "trunk": 88.0,
    "trunk_link": 66.0,
    "primary": 72.0,
    "primary_link": 56.0,
    "secondary": 62.0,
    "secondary_link": 48.0,
    "tertiary": 54.0,
    "tertiary_link": 42.0,
    "residential": 38.0,
    "living_street": 28.0,
    "service": 22.0,
    "unclassified": 30.0,
    "road": 30.0,
    "track": 14.0,
}

DEFAULT_SPEED_KPH = 30.0
DEFAULT_DRAINAGE_MM_HR = 30.0

# Named points of interest around Al Majaz. They are also useful as
# deterministic trip presets when OSM data is available.
DEFAULT_POIS: tuple[dict[str, object], ...] = (
    {"name": "Al Khan Lagoon", "lat": 25.3095, "lon": 55.3688},
    {"name": "Buhaira Corniche", "lat": 25.3167, "lon": 55.3818},
    {"name": "Al Majaz Waterfront", "lat": 25.3227, "lon": 55.3827},
    {"name": "Al Majaz Park", "lat": 25.3262, "lon": 55.3794},
    {"name": "Sharjah Central Souq", "lat": 25.3268, "lon": 55.3896},
    {"name": "Al Qasimia", "lat": 25.3225, "lon": 55.3928},
    {"name": "Sharjah City Centre", "lat": 25.3268, "lon": 55.3954},
    {"name": "Al Noor Island", "lat": 25.3180, "lon": 55.3790},
)

# Emergency-care anchors used only when the OSM hospital query is unavailable
# or returns nothing. Coordinates are approximate landmarks, then snapped to
# the nearest routable node.
FALLBACK_HOSPITALS: tuple[dict[str, object], ...] = (
    {"name": "Al Qassimi Hospital", "lat": 25.3196, "lon": 55.4049},
    {"name": "Kuwait Hospital Sharjah", "lat": 25.3572, "lon": 55.3839},
    {"name": "Zulekha Hospital Sharjah", "lat": 25.3031, "lon": 55.3858},
    {"name": "Al Zahra Hospital Sharjah", "lat": 25.3035, "lon": 55.3926},
    {"name": "University Hospital Sharjah", "lat": 25.3067, "lon": 55.4650},
)

DEFAULT_ORIGIN_NAME = "Al Khan Lagoon"
DEFAULT_DESTINATION_NAME = "Sharjah Central Souq"

# Map / dashboard palette.
COLOR_DRY = "#3fb950"
COLOR_CAUTION = "#f2cc60"
COLOR_FLOODED = "#f85149"
COLOR_STANDARD = "#58a6ff"
COLOR_COMMUTER = "#3fb950"
COLOR_AMBULANCE = "#ff7b72"
COLOR_ISOLATED = "#ff9e64"
COLOR_DRY_ROAD = "#3b4654"
COLOR_BACKGROUND = "#0b1118"
COLOR_PANEL = "#121b25"
COLOR_TEXT = "#e6edf3"
COLOR_MUTED = "#8b98a5"


@dataclass(frozen=True)
class RouteProfile:
    """Behaviour of one routing persona.

    ``max_depth_cm`` is a hard constraint. ``caution_cm`` starts the
    depth-dependent penalty. ``speed_factor`` models expected driving speed
    (ambulances can proceed faster under lights and sirens).
    """

    key: str
    label: str
    short_label: str
    color: str
    max_depth_cm: float | None
    caution_cm: float
    speed_factor: float
    hazard_aversion: float
    ignore_water: bool = False
    dash_array: str | None = None


PROFILES: dict[str, RouteProfile] = {
    "standard": RouteProfile(
        key="standard",
        label="Standard shortest route (GPS baseline)",
        short_label="Standard",
        color=COLOR_STANDARD,
        max_depth_cm=None,
        caution_cm=0.0,
        speed_factor=1.0,
        hazard_aversion=0.0,
        ignore_water=True,
        dash_array="9 7",
    ),
    "commuter": RouteProfile(
        key="commuter",
        label="Flood-safe commuter route",
        short_label="Commuter",
        color=COLOR_COMMUTER,
        max_depth_cm=15.0,
        caution_cm=5.0,
        speed_factor=0.95,
        hazard_aversion=1.5,
        dash_array="2 6",
    ),
    "ambulance": RouteProfile(
        key="ambulance",
        label="Emergency ambulance route",
        short_label="Ambulance",
        color=COLOR_AMBULANCE,
        max_depth_cm=25.0,
        caution_cm=5.0,
        speed_factor=1.15,
        hazard_aversion=0.35,
    ),
}


CSS = f"""
<style>
    .stApp {{
        background:
            radial-gradient(circle at 12% 0%, rgba(31, 111, 235, 0.12), transparent 34rem),
            radial-gradient(circle at 88% 12%, rgba(248, 81, 73, 0.10), transparent 32rem),
            {COLOR_BACKGROUND};
        color: {COLOR_TEXT};
    }}
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0d151e 0%, #0a1017 100%);
        border-right: 1px solid rgba(139, 152, 165, 0.18);
    }}
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] label {{
        color: {COLOR_TEXT};
    }}
    .block-container {{ padding-top: 1.4rem; padding-bottom: 2.4rem; max-width: 1600px; }}
    h1, h2, h3 {{ letter-spacing: -0.02em; }}
    .hero {{
        border: 1px solid rgba(88, 166, 255, 0.20);
        background: linear-gradient(135deg, rgba(18, 27, 37, 0.96), rgba(11, 17, 24, 0.96));
        border-radius: 18px;
        padding: 1.25rem 1.4rem 1.15rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 18px 48px rgba(0, 0, 0, 0.28);
    }}
    .hero .eyebrow {{
        color: #58a6ff; text-transform: uppercase; letter-spacing: .16em;
        font-size: .72rem; font-weight: 700; margin-bottom: .35rem;
    }}
    .hero h1 {{ font-size: 2.05rem; margin: 0 0 .4rem 0; color: {COLOR_TEXT}; }}
    .hero p {{ color: {COLOR_MUTED}; margin: 0; max-width: 1000px; line-height: 1.55; }}
    .badge {{
        display: inline-flex; align-items: center; gap: .35rem;
        border: 1px solid rgba(139, 152, 165, .25); border-radius: 999px;
        padding: .2rem .62rem; margin: .35rem .35rem 0 0;
        color: #b8c4d0; font-size: .72rem; background: rgba(255,255,255,.025);
    }}
    .badge-live {{ border-color: rgba(63,185,80,.45); color: #7ee787; }}
    .badge-warn {{ border-color: rgba(242,204,96,.45); color: #f2cc60; }}
    .kpi-grid {{
        display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: .75rem; margin: .4rem 0 1rem 0;
    }}
    @media (max-width: 1000px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0,1fr)); }} }}
    .kpi {{
        border: 1px solid rgba(139,152,165,.18); border-radius: 14px;
        background: linear-gradient(160deg, rgba(18,27,37,.96), rgba(14,21,30,.96));
        padding: .85rem .95rem; min-height: 96px;
    }}
    .kpi .label {{ color: {COLOR_MUTED}; font-size: .72rem; text-transform: uppercase; letter-spacing: .09em; }}
    .kpi .value {{ color: {COLOR_TEXT}; font-size: 1.55rem; font-weight: 750; line-height: 1.15; margin-top: .3rem; }}
    .kpi .hint {{ color: {COLOR_MUTED}; font-size: .72rem; margin-top: .2rem; }}
    .kpi.good .value {{ color: #7ee787; }}
    .kpi.warn .value {{ color: #f2cc60; }}
    .kpi.bad .value {{ color: #ff7b72; }}
    .kpi.info .value {{ color: #79c0ff; }}
    .section-title {{
        margin: .8rem 0 .45rem 0; font-size: .78rem; color: {COLOR_MUTED};
        letter-spacing: .12em; text-transform: uppercase; font-weight: 700;
    }}
    .route-chip {{
        display: inline-flex; align-items: center; gap: .4rem; padding: .22rem .55rem;
        border-radius: 999px; font-size: .72rem; border: 1px solid rgba(139,152,165,.25);
        margin-right: .3rem; color: #c9d1d9;
    }}
    .dot {{ width: .55rem; height: .55rem; border-radius: 999px; display: inline-block; }}
    .stButton > button, .stDownloadButton > button {{
        border-radius: 10px; border: 1px solid rgba(88,166,255,.35);
        background: rgba(88,166,255,.08); color: #cae8ff;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        border-color: rgba(88,166,255,.7); background: rgba(88,166,255,.16);
    }}
    [data-testid="stDataFrame"] {{ border: 1px solid rgba(139,152,165,.18); border-radius: 12px; }}
    details {{ border-color: rgba(139,152,165,.18) !important; }}
    .small-muted {{ color: {COLOR_MUTED}; font-size: .76rem; line-height: 1.5; }}
    .legend-row {{ display:flex; gap:1rem; flex-wrap:wrap; margin:.2rem 0 .8rem 0; }}
    .legend-item {{ display:flex; align-items:center; gap:.4rem; color:#b8c4d0; font-size:.78rem; }}
    .legend-swatch {{ width: 1.15rem; height: .35rem; border-radius: 999px; display:inline-block; }}
</style>
"""
