"""Streamlit command dashboard for the flash-flood rerouting engine."""

from __future__ import annotations

import html
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

try:
    from shapely.geometry import MultiPoint
except Exception:  # pragma: no cover
    MultiPoint = None  # type: ignore[assignment]

from config import (
    APP_ICON,
    APP_TITLE,
    CAUTION_MAX_CM,
    COLOR_AMBULANCE,
    COLOR_CAUTION,
    COLOR_COMMUTER,
    COLOR_DRY,
    COLOR_DRY_ROAD,
    COLOR_FLOODED,
    COLOR_ISOLATED,
    COLOR_MUTED,
    COLOR_STANDARD,
    CSS,
    DEFAULT_PLACE,
    DEFAULT_RADIUS_M,
    DRY_MAX_CM,
    PROFILES,
)
from flood_sim import (
    FloodResult,
    category_label,
    classify_depth,
    flooded_edges_dataframe_rows,
    scenario_summary,
    simulate_flood,
)
from graph_engine import (
    GraphBundle,
    Hospital,
    bundle_diagnostics,
    default_trip,
    edge_coordinates,
    hospital_by_name,
    load_graph,
    nearest_hospital,
    nearest_node,
    node_latlon,
    points_within_bounds,
)
from router import (
    IsolationResult,
    RouteResult,
    analyze_isolation,
    route_all_profiles,
    route_comparison_summary,
    route_to_hospital,
)

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _cached_bundle(
    place: str,
    radius_m: int,
    use_elevation_api: bool,
    refresh_token: int,
) -> GraphBundle:
    return load_graph(
        place=place,
        radius_m=radius_m,
        use_elevation_api=use_elevation_api,
        force_refresh=refresh_token > 0,
    )


# ---------------------------------------------------------------------------
# Small presentation helpers
# ---------------------------------------------------------------------------


def _fmt(value: float | None, digits: int = 1, suffix: str = "") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{value:,.{digits}f}{suffix}"


def _safe(value: Any) -> str:
    return html.escape(str(value))


def _kpi(label: str, value: str, hint: str, css_class: str = "info") -> str:
    return (
        f'<div class="kpi {css_class}">'
        f'<div class="label">{_safe(label)}</div>'
        f'<div class="value">{value}</div>'
        f'<div class="hint">{_safe(hint)}</div>'
        f"</div>"
    )


def _route_chip(route: RouteResult) -> str:
    status = "route" if route.found else "no route"
    return (
        f'<span class="route-chip">'
        f'<span class="dot" style="background:{route.color}"></span>'
        f"{_safe(route.short_label)} · {_safe(status)}"
        f"</span>"
    )


def _source_badge(bundle: GraphBundle) -> str:
    if bundle.source == "osm-live":
        return '<span class="badge badge-live">● Live OpenStreetMap</span>'
    if bundle.source == "osm-cache":
        return '<span class="badge badge-live">● Cached OpenStreetMap</span>'
    return '<span class="badge badge-warn">● Synthetic offline fallback</span>'


def _elevation_badge(bundle: GraphBundle) -> str:
    label = "Open-Elevation" if bundle.elevation_source == "open-elevation" else "Synthetic DEM"
    return f'<span class="badge">⛰ {_safe(label)}</span>'


def _rain_badge(flood: FloodResult) -> str:
    return (
        f'<span class="badge">🌧 {flood.rainfall_mm_hr:.0f} mm/hr · '
        f"{flood.duration_min:.0f} min · {flood.total_rain_mm:.0f} mm total</span>"
    )


# ---------------------------------------------------------------------------
# Sidebar and state
# ---------------------------------------------------------------------------


st.sidebar.markdown("## 🛰 Control room")
st.sidebar.caption("City, storm and trip inputs. The dashboard recalculates on every change.")

place = st.sidebar.text_input(
    "City / neighbourhood",
    value=DEFAULT_PLACE,
    help="Any geocodable place name. Al Majaz / Buhaira Corniche is the default.",
)
radius_m = st.sidebar.slider(
    "Analysis radius (m)",
    min_value=800,
    max_value=5000,
    value=DEFAULT_RADIUS_M,
    step=100,
    help="Larger radii download more OSM data and take longer on a cold start.",
)
use_elevation_api = st.sidebar.toggle(
    "Try Open-Elevation API",
    value=True,
    help="If the API is offline or rate-limited, a deterministic synthetic DEM is used automatically.",
)

if "refresh_token" not in st.session_state:
    st.session_state.refresh_token = 0
if st.sidebar.button("↻ Refresh network cache", width="stretch"):
    st.session_state.refresh_token += 1
    st.session_state.pop("graph_key", None)
    st.rerun()

st.sidebar.divider()
st.sidebar.markdown("### 🌧 Storm scenario")
rainfall_mm_hr = st.sidebar.slider(
    "Rainfall intensity (mm/hr)",
    min_value=0,
    max_value=100,
    value=55,
    step=1,
    help="Design storm intensity. 55 mm/hr is an intense convective burst for the UAE.",
)
duration_min = st.sidebar.slider(
    "Storm duration (min)",
    min_value=15,
    max_value=240,
    value=90,
    step=15,
    help="Rainfall duration used to accumulate runoff and drainage removal.",
)

st.sidebar.divider()
st.sidebar.markdown("### 🚑 Trip planner")
st.sidebar.caption("Choose presets, or click anywhere on the map to move an endpoint.")

with st.sidebar:
    load_placeholder = st.empty()

try:
    with st.spinner("Loading street network, terrain and hospitals…"):
        bundle = _cached_bundle(
            place,
            int(radius_m),
            bool(use_elevation_api),
            int(st.session_state.refresh_token),
        )
except Exception as exc:
    st.error(
        "The network could not be loaded. Check the place name, your connection, "
        f"or the local cache. Details: {type(exc).__name__}: {exc}"
    )
    st.stop()

G = bundle.graph
graph_key = f"{bundle.place}|{bundle.radius_m}|{bundle.node_count}|{bundle.source}"
pois = points_within_bounds(
    [
        {"name": "Al Khan Lagoon", "lat": 25.3095, "lon": 55.3688},
        {"name": "Buhaira Corniche", "lat": 25.3167, "lon": 55.3818},
        {"name": "Al Majaz Waterfront", "lat": 25.3227, "lon": 55.3827},
        {"name": "Al Majaz Park", "lat": 25.3262, "lon": 55.3794},
        {"name": "Sharjah Central Souq", "lat": 25.3268, "lon": 55.3896},
        {"name": "Al Qasimia", "lat": 25.3225, "lon": 55.3928},
        {"name": "Sharjah City Centre", "lat": 25.3268, "lon": 55.3954},
        {"name": "Al Noor Island", "lat": 25.3180, "lon": 55.3790},
    ],
    bundle.bounds,
)
# If the default Sharjah presets are outside an arbitrary city, add two graph
# gateways so the trip planner always has usable options.
if len(pois) < 2:
    north, south, east, west = bundle.bounds
    west_node = nearest_node(G, (south + north) / 2.0, west + (east - west) * 0.2)
    east_node = nearest_node(G, (south + north) / 2.0, west + (east - west) * 0.8)
    w_lat, w_lon = node_latlon(G, west_node)
    e_lat, e_lon = node_latlon(G, east_node)
    pois = [
        {"name": "Western gateway", "lat": w_lat, "lon": w_lon},
        {"name": "Eastern gateway", "lat": e_lat, "lon": e_lon},
    ]
poi_names = [str(p["name"]) for p in pois]
poi_lookup = {str(p["name"]): p for p in pois}

if st.session_state.get("graph_key") != graph_key:
    default_origin, default_destination = default_trip(bundle)
    o_name = str(default_origin["name"])
    d_name = str(default_destination["name"])
    st.session_state.graph_key = graph_key
    st.session_state.origin_lat = float(default_origin["lat"])
    st.session_state.origin_lon = float(default_origin["lon"])
    st.session_state.destination_lat = float(default_destination["lat"])
    st.session_state.destination_lon = float(default_destination["lon"])
    st.session_state.origin_choice = o_name if o_name in poi_lookup else "Map-selected point"
    st.session_state.destination_choice = d_name if d_name in poi_lookup else "Map-selected point"
    st.session_state.hospital_name = nearest_hospital(
        bundle.hospitals,
        float(default_destination["lat"]),
        float(default_destination["lon"]),
    ).name
    st.session_state.last_click_id = None

# Apply a click from the previous map render before the endpoint widgets are
# instantiated. This is what lets the map act as a full coordinate picker.
pending_click = st.session_state.pop("pending_map_click", None)
if pending_click and pending_click.get("graph_key") == graph_key:
    click_mode = pending_click.get("mode", "Origin")
    click_lat = float(pending_click["lat"])
    click_lon = float(pending_click["lon"])
    snapped = nearest_node(G, click_lat, click_lon)
    snapped_lat, snapped_lon = node_latlon(G, snapped)
    if click_mode == "Origin":
        st.session_state.origin_lat = snapped_lat
        st.session_state.origin_lon = snapped_lon
        st.session_state.origin_choice = "Map-selected point"
    else:
        st.session_state.destination_lat = snapped_lat
        st.session_state.destination_lon = snapped_lon
        st.session_state.destination_choice = "Map-selected point"
        st.session_state.hospital_name = nearest_hospital(
            bundle.hospitals, snapped_lat, snapped_lon
        ).name

origin_options = poi_names + ["Map-selected point"]
destination_options = poi_names + ["Map-selected point"]
if st.session_state.get("origin_choice") not in origin_options:
    st.session_state.origin_choice = "Map-selected point"
if st.session_state.get("destination_choice") not in destination_options:
    st.session_state.destination_choice = "Map-selected point"


def _sync_origin() -> None:
    choice = st.session_state.get("origin_choice")
    point = poi_lookup.get(choice)
    if point:
        st.session_state.origin_lat = float(point["lat"])
        st.session_state.origin_lon = float(point["lon"])


def _sync_destination() -> None:
    choice = st.session_state.get("destination_choice")
    point = poi_lookup.get(choice)
    if point:
        st.session_state.destination_lat = float(point["lat"])
        st.session_state.destination_lon = float(point["lon"])


with st.sidebar:
    origin_choice = st.selectbox(
        "Origin",
        options=origin_options,
        key="origin_choice",
        on_change=_sync_origin,
    )
    destination_choice = st.selectbox(
        "Destination",
        options=destination_options,
        key="destination_choice",
        on_change=_sync_destination,
    )
    click_mode = st.radio(
        "Map click sets",
        options=["Origin", "Destination"],
        horizontal=True,
        help="Click the map once after choosing which endpoint to move.",
    )
    hospital_names = [h.name for h in bundle.hospitals]
    current_hospital = st.session_state.get("hospital_name")
    if current_hospital not in hospital_names:
        current_hospital = nearest_hospital(
            bundle.hospitals,
            float(st.session_state.destination_lat),
            float(st.session_state.destination_lon),
        ).name
        st.session_state.hospital_name = current_hospital
    hospital_name = st.selectbox(
        "Emergency department",
        options=hospital_names,
        key="hospital_name",
        help="Used for the hospital-accessibility / isolated-zone analysis.",
    )
    st.caption(
        f"Origin: {st.session_state.origin_lat:.5f}, {st.session_state.origin_lon:.5f}  \n"
        f"Destination: {st.session_state.destination_lat:.5f}, {st.session_state.destination_lon:.5f}"
    )
    show_dry = st.toggle("Show dry streets", value=True)
    show_isolation = st.toggle("Highlight isolated zones", value=True)
    show_hospital_route = st.toggle(
        "Show ambulance route to hospital",
        value=False,
        help="Adds a white dashed response route from the origin to the selected emergency department.",
    )

# Resolve endpoints and run the hydraulic + routing pipeline.
origin_node = nearest_node(
    G, float(st.session_state.origin_lat), float(st.session_state.origin_lon)
)
destination_node = nearest_node(
    G, float(st.session_state.destination_lat), float(st.session_state.destination_lon)
)
origin_lat, origin_lon = node_latlon(G, origin_node)
destination_lat, destination_lon = node_latlon(G, destination_node)
hospital = hospital_by_name(bundle.hospitals, hospital_name)

flood = simulate_flood(G, rainfall_mm_hr, duration_min)
routes = route_all_profiles(G, origin_node, destination_node, flood)
isolation = analyze_isolation(G, bundle.hospitals, flood, threshold_cm=25.0)
route_summary = route_comparison_summary(routes)
hospital_route = (
    route_to_hospital(G, origin_node, hospital, flood, profile_key="ambulance")
    if show_hospital_route
    else None
)
scenario = scenario_summary(flood)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------


source_text = {
    "osm-live": "Live OSM",
    "osm-cache": "Cached OSM",
    "synthetic": "Synthetic fallback",
}.get(bundle.source, bundle.source)
st.markdown(
    f"""
    <div class="hero">
        <div class="eyebrow">UN SDG 11 · Sustainable cities and communities</div>
        <h1>🌊 Real-Time Flash Flood &amp; Emergency Rerouting</h1>
        <p>
            A hydrology-aware digital twin for urban resilience. It ingests the drivable
            street graph, estimates rainfall runoff and ponding at DEM low points,
            and compares a normal GPS route with flood-safe commuter and high-clearance
            ambulance routes.
        </p>
        <div>
            <span class="badge">📍 {_safe(bundle.place)}</span>
            <span class="badge">🧭 {_safe(source_text)}</span>
            {_source_badge(bundle)}
            {_elevation_badge(bundle)}
            {_rain_badge(flood)}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if bundle.warnings:
    with st.expander("⚠ Data and fallback notices", expanded=bundle.is_synthetic):
        for warning in bundle.warnings:
            st.warning(warning)

# KPI cards.
passable_class = "good" if flood.passable_pct >= 85 else "warn" if flood.passable_pct >= 60 else "bad"
flood_class = "good" if flood.flooded_km < 2 else "warn" if flood.flooded_km < 8 else "bad"
risk_class = "good" if flood.risk_score < 30 else "warn" if flood.risk_score < 65 else "bad"

standard_route = routes["standard"]
commuter_route = routes["commuter"]
ambulance_route = routes["ambulance"]
if standard_route.found:
    eta_value = f"{standard_route.eta_min:.1f} min"
    if commuter_route.found:
        eta_hint = f"Standard · commuter {commuter_route.eta_min:.1f} min"
    else:
        eta_hint = "Standard · commuter route blocked"
else:
    eta_value = "No baseline"
    eta_hint = "Standard graph route unavailable"

st.markdown(
    '<div class="kpi-grid">'
    + _kpi(
        "Passable network",
        f"{flood.passable_pct:.1f}%",
        f"{flood.dry_km + flood.caution_km:,.1f} of {flood.total_km:,.1f} km ≤ {CAUTION_MAX_CM:.0f} cm",
        passable_class,
    )
    + _kpi(
        "Total flooded km",
        f"{flood.flooded_km:,.2f} km",
        f"{flood.critical_flooded_km:,.2f} km on primary/trunk roads",
        flood_class,
    )
    + _kpi(
        "Route ETA comparison",
        eta_value,
        eta_hint,
        "info",
    )
    + _kpi(
        "Network risk score",
        f"{flood.risk_score:.0f}/100",
        f"max depth {flood.max_depth_cm:.1f} cm · {flood.depression_count} ponding sinks",
        risk_class,
    )
    + "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    "".join(_route_chip(r) for r in (standard_route, commuter_route, ambulance_route)),
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Map construction
# ---------------------------------------------------------------------------


def _road_style(feature: dict[str, Any]) -> dict[str, Any]:
    category = feature.get("properties", {}).get("category", "dry")
    if category == "flooded":
        return {"color": COLOR_FLOODED, "weight": 6.0, "opacity": 0.95}
    if category == "caution":
        return {"color": COLOR_CAUTION, "weight": 4.2, "opacity": 0.85}
    return {"color": COLOR_DRY_ROAD, "weight": 2.2, "opacity": 0.42}


def _road_highlight(feature: dict[str, Any]) -> dict[str, Any]:
    return {"weight": 7.0, "opacity": 1.0, "color": "#ffffff"}


def _road_features(bundle: GraphBundle, flood: FloodResult, include_dry: bool) -> list[dict[str, Any]]:
    G = bundle.graph
    features: list[dict[str, Any]] = []
    category_order = {"dry": 0, "caution": 1, "flooded": 2}
    for edge in sorted(flood.physical_edges, key=lambda e: (category_order[e.category], e.depth_cm)):
        category = edge.category
        if category == "dry" and not include_dry:
            continue
        if not edge.edge_keys:
            continue
        u, v, key = edge.edge_keys[0]
        data = G.get_edge_data(u, v, key) or {}
        coords = edge_coordinates(G, u, v, data)
        if len(coords) < 2:
            continue
        # Folium GeoJSON follows RFC 7946: [longitude, latitude], unlike
        # folium.PolyLine which takes [latitude, longitude].
        geojson_coords = [[lon, lat] for lat, lon in coords]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "name": edge.name or "Unnamed road",
                    "highway": edge.highway,
                    "depth_cm": round(edge.depth_cm, 1),
                    "category": category_label(category),
                    "category_key": category,
                    "length_m": round(edge.length_m, 1),
                    "capacity_mm_hr": round(edge.capacity_mm_hr, 1),
                    "underpass": "yes" if edge.is_underpass else "no",
                },
                "geometry": {"type": "LineString", "coordinates": geojson_coords},
            }
        )
    return features


def _route_coords(G, route: RouteResult) -> list[list[float]]:
    coords: list[list[float]] = []
    for u, v, key in route.edges:
        data = G.get_edge_data(u, v, key) or G.get_edge_data(u, v, 0) or {}
        segment = edge_coordinates(G, u, v, data)
        if not segment:
            continue
        if coords and segment[0] == coords[-1]:
            coords.extend(segment[1:])
        else:
            coords.extend(segment)
    if not coords and route.nodes:
        lat, lon = node_latlon(G, route.nodes[0])
        coords = [[lat, lon]]
    return coords


def _endpoint_icon(label: str, background: str) -> folium.DivIcon:
    return folium.DivIcon(
        icon_size=(34, 34),
        icon_anchor=(17, 17),
        html=(
            f'<div style="width:32px;height:32px;border-radius:50%;'
            f"background:{background};border:2px solid white;color:#08111a;"
            f"display:flex;align-items:center;justify-content:center;"
            f'font-weight:800;font-size:14px;box-shadow:0 3px 12px rgba(0,0,0,.45)">{label}</div>'
        ),
    )


def _hospital_icon() -> folium.DivIcon:
    return folium.DivIcon(
        icon_size=(34, 34),
        icon_anchor=(17, 17),
        html=(
            '<div style="width:32px;height:32px;border-radius:8px;background:#f85149;'
            "border:2px solid #ffd7d3;color:white;display:flex;align-items:center;"
            "justify-content:center;font-weight:900;font-size:20px;"
            'box-shadow:0 3px 12px rgba(0,0,0,.5)">+</div>'
        ),
    )


def _legend_html() -> str:
    return f"""
    <div style="position: fixed; bottom: 26px; left: 26px; z-index: 9999;
                background: rgba(11,17,24,.94); color: #e6edf3;
                border: 1px solid rgba(139,152,165,.28); border-radius: 12px;
                padding: .75rem .85rem; font-family: Inter, system-ui, sans-serif;
                font-size: .72rem; line-height: 1.65; box-shadow: 0 8px 24px rgba(0,0,0,.45);">
        <div style="font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#8b98a5;margin-bottom:.25rem">Road state</div>
        <div><span style="display:inline-block;width:18px;height:5px;border-radius:4px;background:{COLOR_DRY_ROAD};margin-right:7px"></span>Dry &lt;5 cm</div>
        <div><span style="display:inline-block;width:18px;height:5px;border-radius:4px;background:{COLOR_CAUTION};margin-right:7px"></span>Caution 5–20 cm</div>
        <div><span style="display:inline-block;width:18px;height:5px;border-radius:4px;background:{COLOR_FLOODED};margin-right:7px"></span>Flooded &gt;20 cm</div>
        <div style="font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#8b98a5;margin:.45rem 0 .25rem">Routes</div>
        <div><span style="display:inline-block;width:18px;height:4px;border-radius:4px;background:{COLOR_STANDARD};margin-right:7px"></span>Standard GPS</div>
        <div><span style="display:inline-block;width:18px;height:4px;border-radius:4px;background:{COLOR_COMMUTER};margin-right:7px"></span>Commuter safe</div>
        <div><span style="display:inline-block;width:18px;height:4px;border-radius:4px;background:{COLOR_AMBULANCE};margin-right:7px"></span>Ambulance</div>
        <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:{COLOR_ISOLATED};margin-right:11px"></span>Isolated zone</div>
    </div>
    """


def build_map(
    bundle: GraphBundle,
    flood: FloodResult,
    routes: dict[str, RouteResult],
    isolation: IsolationResult,
    origin_node: int,
    destination_node: int,
    hospital: Hospital,
    hospital_route: RouteResult | None,
    include_dry: bool,
    include_isolation: bool,
) -> folium.Map:
    north, south, east, west = bundle.bounds
    m = folium.Map(
        location=[(north + south) / 2.0, (east + west) / 2.0],
        zoom_start=14,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )
    # CARTO basemap. Override credentials with the CARTO_USER / CARTO_KEY
    # environment variables if you have your own account.
    carto_user = os.environ.get("CARTO_USER", "cb1_4lrj").strip()
    carto_key = os.environ.get("CARTO_KEY", "1_162cf801d50f5f196ee274e2").strip()
    if carto_user and carto_key:
        tile_url = (
            f"https://{carto_user}:{carto_key}@basemaps.cartocdn.com/"
            "rastertiles/dark_all/{z}/{x}/{y}{r}.png"
        )
        tile_attr = f"&copy; {carto_user} &copy; CARTO"
    else:
        # Public, key-less CARTO Dark Matter tiles.
        tile_url = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
        tile_attr = "&copy; OpenStreetMap contributors &copy; CARTO"
    folium.TileLayer(
        tiles=tile_url,
        attr=tile_attr,
        name="CARTO Dark Matter",
        max_zoom=20,
        control=True,
    ).add_to(m)

    roads = folium.FeatureGroup(name="Road network / flood depth", show=True)
    features = _road_features(bundle, flood, include_dry=include_dry)
    if features:
        folium.GeoJson(
            {"type": "FeatureCollection", "features": features},
            name="Roads",
            style_function=_road_style,
            highlight_function=_road_highlight,
            tooltip=folium.GeoJsonTooltip(
                fields=["name", "highway", "depth_cm", "category", "capacity_mm_hr", "underpass"],
                aliases=["Road", "Class", "Depth (cm)", "State", "Drainage (mm/hr)", "Underpass"],
                sticky=False,
                labels=True,
            ),
        ).add_to(roads)
    roads.add_to(m)

    if include_isolation and isolation.zones:
        zone_layer = folium.FeatureGroup(name="Isolated zones (no hospital access)", show=True)
        for zone in isolation.zones[:10]:
            zone_points = []
            for node in zone.nodes[:500]:
                try:
                    lat, lon = node_latlon(bundle.graph, node)
                    zone_points.append((lat, lon))
                except Exception:
                    continue
            if MultiPoint is not None and len(zone_points) >= 3:
                try:
                    hull = MultiPoint(zone_points).convex_hull
                    if hull.geom_type == "Polygon":
                        hull_coords = [[lat, lon] for lat, lon in hull.exterior.coords]
                        folium.Polygon(
                            locations=hull_coords,
                            color=COLOR_ISOLATED,
                            weight=1.2,
                            fill=True,
                            fill_color=COLOR_ISOLATED,
                            fill_opacity=0.13,
                            tooltip=(
                                f"Isolated zone · {zone.size} nodes · nearest hospital "
                                f"{zone.nearest_hospital} ({zone.nearest_hospital_distance_km:.1f} km)"
                            ),
                        ).add_to(zone_layer)
                except Exception:
                    pass
            for lat, lon in zone_points[:350]:
                folium.CircleMarker(
                    location=[lat, lon],
                    radius=2.8,
                    color=COLOR_ISOLATED,
                    weight=0.8,
                    fill=True,
                    fill_color=COLOR_ISOLATED,
                    fill_opacity=0.30,
                    tooltip=f"Isolated node · nearest hospital {zone.nearest_hospital}",
                ).add_to(zone_layer)
        zone_layer.add_to(m)

    route_layer = folium.FeatureGroup(name="Routing comparison", show=True)
    for key in ("standard", "commuter", "ambulance"):
        route = routes.get(key)
        if not route or not route.found:
            continue
        coords = _route_coords(bundle.graph, route)
        if len(coords) < 2:
            continue
        profile = PROFILES[key]
        folium.PolyLine(
            locations=coords,
            color=route.color,
            weight=6.2 if key == "ambulance" else 5.4,
            opacity=0.92,
            dash_array=profile.dash_array,
            tooltip=(
                f"{route.short_label} · {route.distance_km:.2f} km · "
                f"{route.eta_min:.1f} min · max {route.max_depth_cm:.1f} cm"
            ),
            smooth_factor=0.4,
        ).add_to(route_layer)

    if hospital_route and hospital_route.found:
        coords = _route_coords(bundle.graph, hospital_route)
        if len(coords) >= 2:
            folium.PolyLine(
                locations=coords,
                color="#ffffff",
                weight=3.4,
                opacity=0.95,
                dash_array="4 7",
                tooltip=(
                    f"Ambulance → {hospital.name} · {hospital_route.distance_km:.2f} km · "
                    f"{hospital_route.eta_min:.1f} min"
                ),
            ).add_to(route_layer)
    route_layer.add_to(m)

    markers = folium.FeatureGroup(name="Trip endpoints and hospitals", show=True)
    folium.Marker(
        [origin_lat, origin_lon],
        tooltip=f"Origin · {st.session_state.origin_choice}",
        icon=_endpoint_icon("A", "#7ee787"),
    ).add_to(markers)
    folium.Marker(
        [destination_lat, destination_lon],
        tooltip=f"Destination · {st.session_state.destination_choice}",
        icon=_endpoint_icon("B", COLOR_STANDARD),
    ).add_to(markers)

    for candidate in bundle.hospitals:
        if candidate.node is None:
            continue
        folium.Marker(
            [candidate.lat, candidate.lon],
            tooltip=f"{candidate.name} · emergency department",
            icon=_hospital_icon(),
        ).add_to(markers)
    markers.add_to(m)

    folium.LayerControl(collapsed=True, position="topright").add_to(m)
    m.get_root().html.add_child(folium.Element(_legend_html()))
    try:
        m.fit_bounds([[south, west], [north, east]], padding=(18, 18))
    except Exception:
        pass
    return m


map_object = build_map(
    bundle,
    flood,
    routes,
    isolation,
    origin_node,
    destination_node,
    hospital,
    hospital_route,
    include_dry=show_dry,
    include_isolation=show_isolation,
)
map_state = st_folium(
    map_object,
    key="flood_command_map",
    height=690,
    use_container_width=True,
    returned_objects=["last_clicked"],
)

last_clicked = (map_state or {}).get("last_clicked")
if last_clicked and "lat" in last_clicked and "lng" in last_clicked:
    click_id = (
        round(float(last_clicked["lat"]), 7),
        round(float(last_clicked["lng"]), 7),
        click_mode,
    )
    if st.session_state.get("last_click_id") != click_id:
        st.session_state.last_click_id = click_id
        st.session_state.pending_map_click = {
            "lat": float(last_clicked["lat"]),
            "lon": float(last_clicked["lng"]),
            "mode": click_mode,
            "graph_key": graph_key,
        }
        st.rerun()


# ---------------------------------------------------------------------------
# Route intelligence, isolation, exports
# ---------------------------------------------------------------------------


st.markdown('<div class="section-title">Route intelligence</div>', unsafe_allow_html=True)
left, right = st.columns([1.15, 1.0], gap="large")

with left:
    route_rows = [routes[key].to_row() for key in ("standard", "commuter", "ambulance")]
    route_df = pd.DataFrame(route_rows)
    st.dataframe(
        route_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Distance (km)": st.column_config.NumberColumn(format="%.2f"),
            "ETA (min)": st.column_config.NumberColumn(format="%.1f"),
            "Max depth (cm)": st.column_config.NumberColumn(format="%.1f"),
            "Flooded km": st.column_config.NumberColumn(format="%.2f"),
            "Risk /100": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
        },
    )
    if standard_route.found and commuter_route.found:
        delta = commuter_route.eta_min - standard_route.eta_min
        st.caption(
            f"Flood-safe commuter detour costs **{delta:+.1f} min** versus the "
            f"water-blind baseline. Ambulance ETA: **{_fmt(ambulance_route.eta_min if ambulance_route.found else None, 1, ' min')}**."
        )
    elif not standard_route.found:
        st.warning(standard_route.reason)
    if not commuter_route.found:
        st.error(
            "The commuter profile found no continuous route under 15 cm. "
            "That is an actionable emergency-management signal: the origin/destination pair is cut off."
        )
    if not ambulance_route.found:
        st.error(
            "The ambulance profile found no route under 25 cm. Consider an alternative "
            "staging location or a boat/helicopter response."
        )
    if hospital_route is not None:
        if hospital_route.found:
            st.info(
                f"Ambulance route to **{hospital.name}**: "
                f"{hospital_route.distance_km:.2f} km · {hospital_route.eta_min:.1f} min · "
                f"max water {hospital_route.max_depth_cm:.1f} cm."
            )
        else:
            st.error(f"No ambulance route to {hospital.name}: {hospital_route.reason}")

with right:
    st.markdown(
        f"**Hospital accessibility** · threshold ≤ {isolation.threshold_cm:.0f} cm · "
        f"{isolation.reachable_node_pct:.1f}% of nodes reachable"
    )
    if isolation.zones:
        st.warning(
            f"{len(isolation.zones)} isolated strongly-connected zone(s) cannot be reached "
            f"from any hospital under the ambulance clearance threshold."
        )
        zone_df = pd.DataFrame([zone.to_row() for zone in isolation.zones[:12]])
        st.dataframe(zone_df, hide_index=True, width="stretch")
    else:
        st.success(
            "No isolated strongly-connected zone was detected. Every passable road "
            "component is reachable from at least one hospital at the 25 cm threshold."
        )
    st.caption(
        "Isolation is computed on the directed passable subgraph: edges deeper than "
        "25 cm are removed, strongly-connected components are found, and a component "
        "is isolated when no hospital can reach any of its nodes."
    )

st.markdown('<div class="section-title">Scenario diagnostics</div>', unsafe_allow_html=True)
diag_cols = st.columns(4)
diag_cols[0].metric("Graph nodes", f"{bundle.node_count:,}")
diag_cols[1].metric("Directed edges", f"{bundle.edge_count:,}")
diag_cols[2].metric("Total road km", f"{flood.total_km:,.1f}")
diag_cols[3].metric("Ponding sinks", f"{flood.depression_count:,}")

with st.expander("Export scenario data"):
    flooded_df = pd.DataFrame(flooded_edges_dataframe_rows(G, flood))
    route_export = pd.DataFrame(route_rows)
    scenario_export = pd.DataFrame(
        [
            {
                **scenario,
                "origin": f"{origin_lat:.6f},{origin_lon:.6f}",
                "destination": f"{destination_lat:.6f},{destination_lon:.6f}",
                "hospital": hospital.name,
                "isolated_zones": len(isolation.zones),
                "isolated_nodes": len(isolation.isolated_nodes),
                "reachable_node_pct": round(isolation.reachable_node_pct, 2),
            }
        ]
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "⬇ Flooded roads CSV",
            data=flooded_df.to_csv(index=False).encode("utf-8"),
            file_name=f"flooded_roads_{datetime.now(timezone.utc):%Y%m%dT%H%MZ}.csv",
            mime="text/csv",
            width="stretch",
        )
    with c2:
        st.download_button(
            "⬇ Route comparison CSV",
            data=route_export.to_csv(index=False).encode("utf-8"),
            file_name=f"route_comparison_{datetime.now(timezone.utc):%Y%m%dT%H%MZ}.csv",
            mime="text/csv",
            width="stretch",
        )
    with c3:
        st.download_button(
            "⬇ Scenario summary CSV",
            data=scenario_export.to_csv(index=False).encode("utf-8"),
            file_name=f"scenario_summary_{datetime.now(timezone.utc):%Y%m%dT%H%MZ}.csv",
            mime="text/csv",
            width="stretch",
        )
    st.dataframe(flooded_df.sort_values("depth_cm", ascending=False).head(40), hide_index=True, width="stretch")

with st.expander("How the hydraulic and routing model works"):
    st.markdown(
        f"""
        **1. Terrain and drainage.** Every node receives an elevation from Open-Elevation
        when available, otherwise from a deterministic synthetic DEM. Nodes are scored
        for low elevation, coastal proximity, underpass exposure and local depression.
        Edges inherit lane-aware drainage capacity, slope, depression storage and a
        low-point hazard score.

        **2. Rainfall-runoff.** For a storm of intensity *i* (mm/hr) and duration *d*
        (minutes), direct runoff on a road is *i·d/60·C* where *C*≈0.90 for asphalt.
        Runoff is accumulated downhill on an elevation-ordered DAG. Each edge's
        effective depth is:

        `depth = (gross_runoff − sewer_removal − slope_shedding − storage) / 10`

        with additional ponding at topographic sinks and underpasses. Depths are capped
        at {150:.0f} cm and classified as Dry (<5 cm), Caution (5–20 cm) and Flooded
        (>20 cm).

        **3. Routing.** A custom A* search uses a straight-line/max-speed heuristic and
        profile-specific edge costs. The standard profile ignores water completely; the
        commuter profile penalizes depths above 5 cm and blocks above 15 cm; the
        ambulance profile permits up to 25 cm with a smaller penalty and a 1.15×
        emergency speed factor.

        **4. Isolation.** A passable directed subgraph is built from edges ≤25 cm.
        Strongly-connected components that no hospital can reach are flagged as
        isolated zones.

        **Limitations.** This is a screening and demonstration prototype, not a
        calibrated 2-D flood model. It does not include real-time gauge assimilation,
        rainfall radar nowcasting, bridge scour, wave action, or traffic demand
        assignment. Treat outputs as decision support, never as the sole emergency
        routing authority.
        """
    )

with st.expander("Data source and reproducibility"):
    st.json(bundle_diagnostics(bundle))
    st.caption(
        "Map data © OpenStreetMap contributors. Elevation: Open-Elevation when online; "
        "deterministic synthetic DEM otherwise. The GraphML cache is stored under "
        "`data/cache/` and is reused on subsequent launches."
    )

st.caption(
    "Prototype for UN SDG 11 · Built with OSMnx, NetworkX, GeoPandas/Shapely, NumPy/SciPy, "
    "Streamlit and Folium. Verify against official emergency plans before operational use."
)
