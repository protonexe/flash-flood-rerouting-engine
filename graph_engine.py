"""Street-network ingestion, terrain enrichment and emergency POI discovery.

The module is deliberately defensive: a live OSMnx/Overpass fetch is attempted
first, then a GraphML cache, and finally a deterministic synthetic city grid.
That means the dashboard remains usable during a demo with no network access.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import networkx as nx
import numpy as np

try:  # Optional at import time so pure-algorithm tests can run without GIS wheels.
    import osmnx as ox
except Exception:  # pragma: no cover - exercised only in minimal environments
    ox = None  # type: ignore[assignment]

try:
    import requests
except Exception:  # pragma: no cover
    requests = None  # type: ignore[assignment]

try:
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter
except Exception:  # pragma: no cover
    RegularGridInterpolator = None  # type: ignore[assignment]
    gaussian_filter = None  # type: ignore[assignment]

try:
    from shapely.geometry import LineString, Point
except Exception:  # pragma: no cover
    LineString = None  # type: ignore[assignment]
    Point = None  # type: ignore[assignment]

from config import (
    CACHE_DIR,
    CACHE_VERSION,
    DEFAULT_CENTER,
    DEFAULT_DRAINAGE_MM_HR,
    DEFAULT_LANES,
    DEFAULT_NETWORK_TYPE,
    DEFAULT_PLACE,
    DEFAULT_POIS,
    DEFAULT_RADIUS_M,
    DEFAULT_SPEED_KPH,
    FALLBACK_HOSPITALS,
    HIGHWAY_DRAINAGE_MM_HR,
    HIGHWAY_SPEED_KPH,
    HTTP_USER_AGENT,
    LANE_WIDTH_M,
    MIN_ROAD_WIDTH_M,
    OPEN_ELEVATION_BATCH,
    OPEN_ELEVATION_MAX_NODES,
    OPEN_ELEVATION_TIMEOUT_S,
    OPEN_ELEVATION_URL,
    SHOULDER_WIDTH_M,
    SYNTHETIC_DEM_GRID,
    SYNTHETIC_DEM_SEED_SALT,
)


# ---------------------------------------------------------------------------
# Public data structures
# ---------------------------------------------------------------------------


@dataclass
class Hospital:
    """A hospital / emergency-care anchor snapped to a routable node."""

    name: str
    lat: float
    lon: float
    node: int | None = None
    source: str = "osm"

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "lat": self.lat,
            "lon": self.lon,
            "node": self.node,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Hospital":
        return cls(
            name=str(payload.get("name", "Hospital")),
            lat=float(payload["lat"]),
            lon=float(payload["lon"]),
            node=int(payload["node"]) if payload.get("node") is not None else None,
            source=str(payload.get("source", "cache")),
        )


@dataclass
class GraphBundle:
    """Everything the dashboard needs to render one city/network snapshot."""

    graph: nx.MultiDiGraph
    place: str
    center: tuple[float, float]
    bounds: tuple[float, float, float, float]  # north, south, east, west
    hospitals: list[Hospital]
    source: str
    elevation_source: str
    warnings: list[str] = field(default_factory=list)
    cache_path: str | None = None
    radius_m: int = DEFAULT_RADIUS_M
    network_type: str = DEFAULT_NETWORK_TYPE

    @property
    def node_count(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self.graph.number_of_edges()

    @property
    def is_synthetic(self) -> bool:
        return self.source == "synthetic"

    @property
    def is_live(self) -> bool:
        return self.source in {"osm-live", "osm-cache"}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""

    radius = 6_371_008.8
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * radius * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def graph_bounds(G: nx.MultiDiGraph) -> tuple[float, float, float, float]:
    """Return (north, south, east, west) for a graph."""

    xs: list[float] = []
    ys: list[float] = []
    for _, data in G.nodes(data=True):
        try:
            xs.append(float(data["x"]))
            ys.append(float(data["y"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not xs or not ys:
        lat, lon = DEFAULT_CENTER
        return (lat + 0.01, lat - 0.01, lon + 0.01, lon - 0.01)
    return (max(ys), min(ys), max(xs), min(xs))


def _node_arrays(G: nx.MultiDiGraph) -> tuple[list[int], np.ndarray, np.ndarray]:
    nodes: list[int] = []
    lats: list[float] = []
    lons: list[float] = []
    for node, data in G.nodes(data=True):
        try:
            lats.append(float(data["y"]))
            lons.append(float(data["x"]))
            nodes.append(int(node))
        except (KeyError, TypeError, ValueError):
            continue
    return nodes, np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)


def nearest_node(G: nx.MultiDiGraph, lat: float, lon: float) -> int:
    """Snap a coordinate to the closest graph node using vectorised haversine."""

    nodes, lats, lons = _node_arrays(G)
    if not nodes:
        raise ValueError("Graph has no georeferenced nodes")
    phi1 = np.radians(lats)
    phi2 = math.radians(lat)
    dphi = np.radians(lat - lats)
    dlambda = np.radians(lon - lons)
    a = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * math.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    )
    distances = 2.0 * 6_371_008.8 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return nodes[int(np.argmin(distances))]


def node_latlon(G: nx.MultiDiGraph, node: int) -> tuple[float, float]:
    data = G.nodes[node]
    return float(data["y"]), float(data["x"])


def edge_coordinates(G: nx.MultiDiGraph, u: int, v: int, data: dict[str, Any]) -> list[list[float]]:
    """Return [[lat, lon], ...] for a Folium polyline."""

    geometry = data.get("geometry")
    if geometry is not None and hasattr(geometry, "coords"):
        return [[float(y), float(x)] for x, y in geometry.coords]
    try:
        return [list(node_latlon(G, u)), list(node_latlon(G, v))]
    except (KeyError, TypeError, ValueError):
        return []


# ---------------------------------------------------------------------------
# OSM / cache loading
# ---------------------------------------------------------------------------


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug or "network")[:70]


def _cache_paths(place: str, radius_m: int, network_type: str) -> tuple[Path, Path]:
    key = f"{_slugify(place)}_{int(radius_m)}_{_slugify(network_type)}_{CACHE_VERSION}"
    return CACHE_DIR / f"{key}.graphml", CACHE_DIR / f"{key}.json"


def _resolve_location(place: str) -> tuple[tuple[float, float], tuple[float, float, float, float] | None, str | None]:
    """Geocode a place with OSMnx, then Nominatim, then a Sharjah default."""

    warning: str | None = None
    if ox is not None:
        try:
            gdf = ox.geocode_to_gdf(place)
            if len(gdf) and gdf.geometry.notna().any():
                geom = gdf.geometry.iloc[0]
                centroid = geom.centroid
                west, south, east, north = gdf.total_bounds
                return (
                    (float(centroid.y), float(centroid.x)),
                    (float(north), float(south), float(east), float(west)),
                    None,
                )
        except Exception as exc:  # network/geocoder failures are expected offline
            warning = f"OSM geocoder failed ({type(exc).__name__}); trying Nominatim."

    if requests is not None:
        try:
            response = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": place, "format": "jsonv2", "limit": 1},
                headers={"User-Agent": HTTP_USER_AGENT},
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
            if payload:
                lat = float(payload[0]["lat"])
                lon = float(payload[0]["lon"])
                return (lat, lon), None, warning
        except Exception as exc:
            warning = f"Geocoder unavailable ({type(exc).__name__}); using Sharjah default."

    return DEFAULT_CENTER, None, warning or "Geocoder returned no result; using Sharjah default."


def _set_osmnx_settings() -> None:
    if ox is None:
        return
    try:
        ox.settings.log_console = False
        ox.settings.use_cache = True
        ox.settings.requests_timeout = 240
        ox.settings.cache_folder = str(CACHE_DIR / "osmnx")
    except Exception:
        # Older/newer OSMnx versions may expose slightly different settings.
        pass


def _fetch_osm_graph(
    center: tuple[float, float],
    radius_m: int,
    network_type: str,
) -> nx.MultiDiGraph:
    if ox is None:
        raise RuntimeError("OSMnx is not installed")
    _set_osmnx_settings()
    G = ox.graph_from_point(
        center,
        dist=float(radius_m),
        network_type=network_type,
        simplify=True,
        retain_all=False,
        truncate_by_edge=True,
    )
    if G is None or G.number_of_nodes() < 10:
        raise RuntimeError("OSM returned an empty or tiny graph")
    return nx.MultiDiGraph(G)


def _load_cached_bundle(graph_path: Path, meta_path: Path) -> GraphBundle:
    if ox is None:
        raise RuntimeError("OSMnx is required to load a GraphML cache")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    G = ox.load_graphml(graph_path)
    G = nx.MultiDiGraph(G)
    hospitals = [Hospital.from_dict(item) for item in meta.get("hospitals", [])]
    if not hospitals:
        raise ValueError("Cached metadata contains no hospitals")
    cached_source = str(meta.get("source", "osm-cache"))
    if cached_source == "osm-live":
        cached_source = "osm-cache"
    return GraphBundle(
        graph=G,
        place=str(meta.get("place", DEFAULT_PLACE)),
        center=tuple(meta.get("center", DEFAULT_CENTER)),  # type: ignore[arg-type]
        bounds=tuple(meta.get("bounds", graph_bounds(G))),  # type: ignore[arg-type]
        hospitals=hospitals,
        source=cached_source,
        elevation_source=str(meta.get("elevation_source", "cache")),
        warnings=list(meta.get("warnings", [])),
        cache_path=str(graph_path),
        radius_m=int(meta.get("radius_m", DEFAULT_RADIUS_M)),
        network_type=str(meta.get("network_type", DEFAULT_NETWORK_TYPE)),
    )


def _save_cached_bundle(bundle: GraphBundle) -> str | None:
    if ox is None:
        return None
    graph_path, meta_path = _cache_paths(bundle.place, bundle.radius_m, bundle.network_type)
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ox.save_graphml(bundle.graph, graph_path)
        payload = {
            "place": bundle.place,
            "center": list(bundle.center),
            "bounds": list(bundle.bounds),
            "hospitals": [h.as_dict() for h in bundle.hospitals],
            "source": bundle.source,
            "elevation_source": bundle.elevation_source,
            "warnings": bundle.warnings,
            "radius_m": bundle.radius_m,
            "network_type": bundle.network_type,
            "cache_version": CACHE_VERSION,
        }
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return str(graph_path)
    except Exception:
        # A read-only filesystem should not prevent the app from running.
        return None


# ---------------------------------------------------------------------------
# Attribute normalisation
# ---------------------------------------------------------------------------


def _first(value: Any, default: Any = None) -> Any:
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return default if value is None else value


def _safe_float(value: Any, default: float) -> float:
    value = _first(value, default)
    try:
        if isinstance(value, str):
            match = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", "."))
            return float(match.group()) if match else default
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_lanes(value: Any, highway: str) -> int:
    lanes = int(round(_safe_float(value, float(DEFAULT_LANES))))
    if lanes < 1:
        lanes = 1
    if lanes > 8:
        lanes = 8
    if value is None:
        if highway.startswith("motorway") or highway.startswith("trunk"):
            lanes = 3
        elif highway in {"service", "track", "living_street"}:
            lanes = 1
    return lanes


def _parse_speed_kph(value: Any, highway: str) -> float:
    raw = _first(value)
    if raw is None:
        return HIGHWAY_SPEED_KPH.get(highway, DEFAULT_SPEED_KPH)
    text = str(raw).strip().lower()
    match = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", "."))
    if not match:
        return HIGHWAY_SPEED_KPH.get(highway, DEFAULT_SPEED_KPH)
    speed = float(match.group())
    if "mph" in text:
        speed *= 1.609344
    elif speed < 10:
        # Values below 10 are almost certainly mph in imported OSM extracts.
        speed *= 1.609344
    if speed <= 0:
        return HIGHWAY_SPEED_KPH.get(highway, DEFAULT_SPEED_KPH)
    return min(speed, 130.0)


def _normalise_highway(value: Any) -> str:
    raw = str(_first(value, "unclassified")).strip().lower()
    if raw in HIGHWAY_SPEED_KPH:
        return raw
    if raw in {"motorway_junction", "rest_area", "services"}:
        return "service"
    return "unclassified"


def _edge_length_m(G: nx.MultiDiGraph, u: int, v: int, data: dict[str, Any]) -> float:
    length = _safe_float(data.get("length"), 0.0)
    if length > 1.0:
        return length
    try:
        return haversine_m(
            float(G.nodes[u]["y"]),
            float(G.nodes[u]["x"]),
            float(G.nodes[v]["y"]),
            float(G.nodes[v]["x"]),
        )
    except (KeyError, TypeError, ValueError):
        return 30.0


def _is_truthy(value: Any) -> bool:
    raw = _first(value, False)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    return str(raw).strip().lower() in {"yes", "true", "1", "tunnel", "underpass"}


# ---------------------------------------------------------------------------
# Elevation
# ---------------------------------------------------------------------------


def _synthetic_dem(
    G: nx.MultiDiGraph,
    place: str,
    center: tuple[float, float],
    grid_size: int = SYNTHETIC_DEM_GRID,
) -> tuple[dict[int, float], str]:
    """Build a smooth, deterministic pseudo-DEM and sample it at graph nodes.

    The field combines a coastal west-to-east rise, low-frequency terrain
    roughness, an urban bowl, and a handful of drainage depressions. It is not
    a survey DEM, but it is deterministic and spatially coherent, which is what
    the hydraulic model needs for reproducible demonstrations.
    """

    nodes, lats, lons = _node_arrays(G)
    if not nodes:
        return {}, "synthetic-dem"
    north, south, east, west = graph_bounds(G)
    lon_span = max(east - west, 1e-9)
    lat_span = max(north - south, 1e-9)
    xn = np.clip((lons - west) / lon_span, 0.0, 1.0)
    yn = np.clip((lats - south) / lat_span, 0.0, 1.0)

    seed_text = f"{SYNTHETIC_DEM_SEED_SALT}|{place}|{center[0]:.6f}|{center[1]:.6f}"
    seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16], 16) % (2**32)
    rng = np.random.default_rng(seed)

    n = max(32, int(grid_size))
    raw = rng.normal(size=(n, n))
    if gaussian_filter is not None:
        smooth = gaussian_filter(raw, sigma=max(3.0, n / 18.0), mode="reflect")
    else:  # pragma: no cover - SciPy is in requirements
        smooth = raw
    smooth = (smooth - float(np.mean(smooth))) / max(float(np.std(smooth)), 1e-9)

    gx = np.linspace(0.0, 1.0, n)
    gy = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(gx, gy)

    # Sharjah's Gulf coast lies to the west/north-west; a west-to-east rise is
    # a reasonable first-order analogue for other coastal cities too.
    coastal_rise = 0.6 + 4.4 * np.power(X, 1.15)
    urban_bowl = 1.4 * ((X - 0.56) ** 2 + (Y - 0.48) ** 2)
    field = 1.1 + coastal_rise + 1.65 * smooth + urban_bowl

    # Explicit low pockets create realistic ponding locations for the demo.
    for _ in range(4):
        cx = float(rng.uniform(0.12, 0.88))
        cy = float(rng.uniform(0.12, 0.88))
        sigma = float(rng.uniform(0.035, 0.085))
        depth = float(rng.uniform(0.8, 1.8))
        field -= depth * np.exp(-(((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma**2)))

    field = np.clip(field, 0.15, 35.0)

    if RegularGridInterpolator is not None:
        interpolator = RegularGridInterpolator((gy, gx), field, bounds_error=False, fill_value=None)
        sampled = interpolator(np.column_stack([yn, xn]))
    else:  # pragma: no cover
        # Bilinear fallback, sufficient for a deterministic offline demo.
        ix = np.clip((xn * (n - 1)).astype(int), 0, n - 2)
        iy = np.clip((yn * (n - 1)).astype(int), 0, n - 2)
        fx = xn * (n - 1) - ix
        fy = yn * (n - 1) - iy
        sampled = (
            field[iy, ix] * (1 - fx) * (1 - fy)
            + field[iy, ix + 1] * fx * (1 - fy)
            + field[iy + 1, ix] * (1 - fx) * fy
            + field[iy + 1, ix + 1] * fx * fy
        )

    # A tiny deterministic ripple prevents perfectly flat edge slopes.
    ripple = 0.025 * np.sin(17.0 * xn + 11.0 * yn + seed % 31)
    values = np.clip(sampled + ripple, 0.1, 35.0)
    return {node: float(value) for node, value in zip(nodes, values)}, "synthetic-dem"


def _fetch_open_elevation(
    G: nx.MultiDiGraph,
    max_nodes: int = OPEN_ELEVATION_MAX_NODES,
) -> dict[int, float] | None:
    """Query Open-Elevation, sampling if the graph is larger than the cap.

    Returns ``None`` on any failure so the caller can use the synthetic DEM.
    """

    if requests is None or ox is None:
        return None
    nodes, lats, lons = _node_arrays(G)
    if not nodes:
        return None

    if len(nodes) > max_nodes:
        # Evenly sample by node order, then nearest-neighbour the result.
        indices = np.linspace(0, len(nodes) - 1, max_nodes, dtype=int)
    else:
        indices = np.arange(len(nodes), dtype=int)

    sample_nodes = [nodes[i] for i in indices]
    sample_lats = lats[indices]
    sample_lons = lons[indices]
    elevations: list[float] = []

    try:
        for start in range(0, len(sample_nodes), OPEN_ELEVATION_BATCH):
            stop = min(start + OPEN_ELEVATION_BATCH, len(sample_nodes))
            payload = {
                "locations": [
                    {"latitude": float(sample_lats[i]), "longitude": float(sample_lons[i])}
                    for i in range(start, stop)
                ]
            }
            response = requests.post(
                OPEN_ELEVATION_URL,
                json=payload,
                headers={"User-Agent": HTTP_USER_AGENT, "Accept": "application/json"},
                timeout=OPEN_ELEVATION_TIMEOUT_S,
            )
            response.raise_for_status()
            body = response.json()
            results = body.get("results", [])
            if len(results) != stop - start:
                return None
            for item in results:
                elevation = float(item.get("elevation", 0.0))
                if not math.isfinite(elevation):
                    return None
                elevations.append(elevation)
    except Exception:
        return None

    sample_values = np.asarray(elevations, dtype=float)
    if sample_values.size != len(sample_nodes) or not np.isfinite(sample_values).all():
        return None

    if len(sample_nodes) == len(nodes):
        return {node: float(value) for node, value in zip(nodes, sample_values)}

    # Nearest sampled node for the remaining nodes.
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(np.column_stack([sample_lats, sample_lons]))
        _, nearest = tree.query(np.column_stack([lats, lons]), k=1)
        return {node: float(sample_values[int(i)]) for node, i in zip(nodes, nearest)}
    except Exception:
        result: dict[int, float] = {}
        for node, lat, lon in zip(nodes, lats, lons):
            distances = (sample_lats - lat) ** 2 + (sample_lons - lon) ** 2
            result[node] = float(sample_values[int(np.argmin(distances))])
        return result


def _apply_underpass_depressions(G: nx.MultiDiGraph) -> None:
    """Lower nodes that touch tunnels/underpasses to create pump-failure traps."""

    under_nodes: set[int] = set()
    for u, v, data in G.edges(data=True):
        if data.get("is_underpass"):
            under_nodes.add(int(u))
            under_nodes.add(int(v))
    if not under_nodes:
        return

    for node in under_nodes:
        neighbours = list(G.neighbors(node))
        if not neighbours:
            continue
        neighbour_elevations = [
            float(G.nodes[n].get("elevation_m", 0.0))
            for n in neighbours
            if n in G
        ]
        if not neighbour_elevations:
            continue
        local_median = float(np.median(neighbour_elevations))
        current = float(G.nodes[node].get("elevation_m", local_median))
        G.nodes[node]["elevation_m"] = max(0.05, min(current, local_median - 0.35))
        G.nodes[node]["is_underpass"] = True


def assign_elevations(
    G: nx.MultiDiGraph,
    place: str,
    center: tuple[float, float],
    use_api: bool = True,
    warnings: list[str] | None = None,
) -> str:
    """Attach ``elevation_m`` to every node and return the data source label."""

    warnings = warnings if warnings is not None else []
    elevations: dict[int, float] | None = None
    source = "synthetic-dem"

    if use_api:
        elevations = _fetch_open_elevation(G)
        if elevations:
            source = "open-elevation"
        else:
            warnings.append(
                "Open-Elevation was unavailable or rate-limited; using the deterministic synthetic DEM."
            )

    if not elevations:
        elevations, source = _synthetic_dem(G, place, center)

    for node in G.nodes:
        G.nodes[node]["elevation_m"] = float(elevations.get(node, 2.0))
        G.nodes[node].setdefault("is_underpass", False)

    _apply_underpass_depressions(G)
    _assign_terrain_risk(G)
    return source


def _assign_terrain_risk(G: nx.MultiDiGraph) -> None:
    nodes, _, _ = _node_arrays(G)
    if not nodes:
        return
    elevations = np.asarray([float(G.nodes[n].get("elevation_m", 0.0)) for n in nodes])
    order = np.argsort(np.argsort(elevations, kind="stable"), kind="stable")
    percentile = order / max(len(nodes) - 1, 1)
    north, south, east, west = graph_bounds(G)
    lon_span = max(east - west, 1e-9)
    center_lon = (west + east) / 2.0
    center_lat = (south + north) / 2.0

    for i, node in enumerate(nodes):
        data = G.nodes[node]
        x = float(data.get("x", center_lon))
        y = float(data.get("y", center_lat))
        low_risk = 1.0 - float(percentile[i])
        coastal = max(0.0, 1.0 - ((x - west) / max(lon_span * 0.30, 1e-9)))
        coastal = min(1.0, coastal)

        neighbour_elevations = [
            float(G.nodes[n].get("elevation_m", 0.0))
            for n in G.neighbors(node)
            if n in G
        ]
        local_depression = 0.0
        if neighbour_elevations:
            local_depression = 1.0 if float(data["elevation_m"]) < float(np.median(neighbour_elevations)) - 0.25 else 0.0

        underpass = 1.0 if data.get("is_underpass") else 0.0
        risk = 0.42 * low_risk + 0.23 * coastal + 0.25 * underpass + 0.10 * local_depression
        if underpass:
            risk = max(risk, 0.66)
        data["terrain_risk"] = float(np.clip(risk, 0.0, 1.0))
        data["coastal_proximity"] = float(coastal)
        data["local_depression"] = bool(local_depression)
        data["elevation_percentile"] = float(percentile[i])

        # Keep the map projection useful even for arbitrary geocoded places.
        data.setdefault("y", (south + north) / 2.0)
        data.setdefault("x", center_lon)


# ---------------------------------------------------------------------------
# Edge enrichment
# ---------------------------------------------------------------------------


def _enrich_edges(G: nx.MultiDiGraph) -> None:
    for u, v, key, data in G.edges(keys=True, data=True):
        highway = _normalise_highway(data.get("highway"))
        length = _edge_length_m(G, u, v, data)
        lanes = _parse_lanes(data.get("lanes"), highway)
        speed = _parse_speed_kph(data.get("maxspeed"), highway)
        width = max(MIN_ROAD_WIDTH_M, lanes * LANE_WIDTH_M + SHOULDER_WIDTH_M)

        tunnel = _is_truthy(data.get("tunnel"))
        bridge = _is_truthy(data.get("bridge"))
        layer = _safe_float(data.get("layer"), 0.0)
        name = str(_first(data.get("name"), "") or "")
        is_underpass = bool(tunnel or layer < 0 or "underpass" in name.lower())
        is_oneway = bool(data.get("oneway") in {True, "yes", "true", "1"})

        try:
            elev_u = float(G.nodes[u].get("elevation_m", 0.0))
            elev_v = float(G.nodes[v].get("elevation_m", 0.0))
        except (KeyError, TypeError, ValueError):
            elev_u, elev_v = 0.0, 0.0
        grade_pct = abs(elev_u - elev_v) / max(length, 1.0) * 100.0
        grade_pct = float(np.clip(grade_pct, 0.0, 35.0))

        low_point_risk = 0.5 * (
            float(G.nodes[u].get("terrain_risk", 0.25))
            + float(G.nodes[v].get("terrain_risk", 0.25))
        )
        low_point_risk += 0.28 if is_underpass else 0.0
        low_point_risk -= 0.12 if bridge else 0.0
        if grade_pct < 0.5:
            low_point_risk += 0.08
        low_point_risk = float(np.clip(low_point_risk, 0.0, 1.0))

        base_capacity = HIGHWAY_DRAINAGE_MM_HR.get(highway, DEFAULT_DRAINAGE_MM_HR)
        lane_factor = 0.82 + 0.18 * min(lanes, 5)
        slope_factor = 0.72 + 0.28 * min(grade_pct / 3.0, 1.0)
        tunnel_factor = 0.45 if is_underpass else 1.0
        risk_factor = 1.0 - 0.35 * low_point_risk
        capacity = base_capacity * lane_factor * slope_factor * tunnel_factor * risk_factor
        capacity = float(np.clip(capacity, 6.0, 135.0))

        storage = 2.0 + 30.0 * low_point_risk + (22.0 if is_underpass else 0.0)
        if bridge:
            storage *= 0.6

        speed_mps = max(speed * 1000.0 / 3600.0, 1.0)
        travel_time = length / speed_mps
        signal_delay = 3.0 if highway in {"primary", "secondary", "trunk"} else 1.0
        if highway.endswith("_link") or is_underpass:
            signal_delay = 0.5

        data["highway"] = highway
        data["name"] = name
        data["length"] = float(length)
        data["lanes"] = int(lanes)
        data["road_width_m"] = float(width)
        data["speed_kph"] = float(speed)
        data["travel_time_s"] = float(travel_time + signal_delay)
        data["free_flow_time_s"] = float(travel_time)
        data["signal_delay_s"] = float(signal_delay)
        data["grade_pct"] = grade_pct
        data["is_tunnel"] = bool(tunnel)
        data["is_bridge"] = bool(bridge)
        data["is_underpass"] = bool(is_underpass)
        data["oneway"] = bool(is_oneway)
        data["drainage_capacity_mm_hr"] = capacity
        data["depression_storage_mm"] = float(storage)
        data["low_point_risk"] = low_point_risk
        data["hazard_multiplier"] = float(1.0 + 1.25 * low_point_risk)
        data["runoff_coefficient"] = float(0.93 if is_underpass else 0.90)
        if data.get("geometry") is None and LineString is not None:
            try:
                data["geometry"] = LineString(
                    [
                        (float(G.nodes[u]["x"]), float(G.nodes[u]["y"])),
                        (float(G.nodes[v]["x"]), float(G.nodes[v]["y"])),
                    ]
                )
            except Exception:
                pass


def prepare_graph(
    G: nx.MultiDiGraph,
    place: str,
    center: tuple[float, float],
    use_elevation_api: bool,
    warnings: list[str] | None = None,
) -> GraphBundle:
    """Normalise, enrich and package a raw OSMnx/synthetic graph."""

    warnings = warnings if warnings is not None else []
    G = nx.MultiDiGraph(G)
    # Drop nodes without coordinates; they cannot be mapped or routed sensibly.
    invalid = [n for n, d in G.nodes(data=True) if "x" not in d or "y" not in d]
    if invalid:
        G.remove_nodes_from(invalid)
        warnings.append(f"Removed {len(invalid)} nodes without coordinates.")

    elevation_source = assign_elevations(G, place, center, use_api=use_elevation_api, warnings=warnings)
    _enrich_edges(G)

    bounds = graph_bounds(G)
    G.graph["place"] = place
    G.graph["elevation_source"] = elevation_source
    G.graph["crs"] = "epsg:4326"

    bundle = GraphBundle(
        graph=G,
        place=place,
        center=center,
        bounds=bounds,
        hospitals=[],
        source="osm",
        elevation_source=elevation_source,
        warnings=warnings,
        radius_m=DEFAULT_RADIUS_M,
    )
    return bundle


# ---------------------------------------------------------------------------
# Hospitals
# ---------------------------------------------------------------------------


def _fallback_hospital_candidates(center: tuple[float, float], radius_m: int) -> list[dict[str, Any]]:
    """Return known Sharjah anchors when near Sharjah, otherwise none."""

    lat, lon = center
    if haversine_m(lat, lon, DEFAULT_CENTER[0], DEFAULT_CENTER[1]) > 35_000:
        return []
    return [dict(item) for item in FALLBACK_HOSPITALS]


def _synthetic_hospital(G: nx.MultiDiGraph, center: tuple[float, float], radius_m: int) -> Hospital:
    """Place a deterministic emergency anchor on a central-east node."""

    north, south, east, west = graph_bounds(G)
    target = (center[0] + 0.25 * (north - south), center[1] + 0.25 * (east - west))
    node = nearest_node(G, target[0], target[1])
    lat, lon = node_latlon(G, node)
    return Hospital(
        name="Central Emergency Hospital (synthetic anchor)",
        lat=lat,
        lon=lon,
        node=node,
        source="synthetic",
    )


def extract_hospitals(
    G: nx.MultiDiGraph,
    center: tuple[float, float],
    radius_m: int,
    allow_osm: bool = True,
    warnings: list[str] | None = None,
) -> list[Hospital]:
    """Find hospital/clinic features and snap them to the road graph."""

    warnings = warnings if warnings is not None else []
    found: list[Hospital] = []
    seen_names: set[str] = set()

    if allow_osm and ox is not None:
        try:
            features = ox.features_from_point(
                center,
                tags={"amenity": ["hospital", "clinic"]},
                dist=float(max(600, radius_m * 1.35)),
            )
            if features is not None and len(features):
                for idx, row in features.iterrows():
                    geometry = row.get("geometry")
                    if geometry is None or not hasattr(geometry, "centroid"):
                        continue
                    try:
                        point = geometry.representative_point() if hasattr(geometry, "representative_point") else geometry.centroid
                        lat, lon = float(point.y), float(point.x)
                    except Exception:
                        continue
                    name = str(row.get("name") or row.get("operator") or f"Emergency Clinic {len(found) + 1}")
                    name = name.strip()
                    key = name.lower()
                    if not name or key in seen_names:
                        continue
                    try:
                        node = nearest_node(G, lat, lon)
                    except Exception:
                        continue
                    seen_names.add(key)
                    found.append(Hospital(name=name, lat=lat, lon=lon, node=node, source="osm"))
                    if len(found) >= 18:
                        break
        except Exception as exc:
            warnings.append(f"OSM hospital lookup failed ({type(exc).__name__}); using fallback anchors.")

    # Supplement a live query with known Sharjah anchors, or replace an empty
    # result. This keeps hospital-based isolation analysis meaningful.
    if len(found) < 2:
        for item in _fallback_hospital_candidates(center, radius_m):
            name = str(item["name"])
            if name.lower() in seen_names:
                continue
            lat, lon = float(item["lat"]), float(item["lon"])
            try:
                node = nearest_node(G, lat, lon)
            except Exception:
                continue
            seen_names.add(name.lower())
            found.append(Hospital(name=name, lat=lat, lon=lon, node=node, source="fallback"))

    if not found:
        found.append(_synthetic_hospital(G, center, radius_m))
        warnings.append("No hospital features found; a synthetic emergency anchor was added.")

    # De-duplicate nodes while retaining the first (usually OSM) name.
    unique: dict[int, Hospital] = {}
    for hospital in found:
        if hospital.node is None:
            continue
        unique.setdefault(int(hospital.node), hospital)
    result = list(unique.values())

    # Sort by distance to the map centre, then cap to a readable number.
    result.sort(key=lambda h: haversine_m(center[0], center[1], h.lat, h.lon))
    return result[:16]


# ---------------------------------------------------------------------------
# Synthetic city fallback
# ---------------------------------------------------------------------------


def build_synthetic_graph(
    place: str,
    center: tuple[float, float] = DEFAULT_CENTER,
    radius_m: int = DEFAULT_RADIUS_M,
    grid_size: int = 13,
    seed: int | None = None,
) -> nx.MultiDiGraph:
    """Create a deterministic, connected city grid for offline operation."""

    lat0, lon0 = center
    if seed is None:
        seed = int(hashlib.sha256(f"{place}|{lat0:.5f}|{lon0:.5f}".encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng(seed)

    half_lat = radius_m / 111_320.0
    half_lon = radius_m / (111_320.0 * max(math.cos(math.radians(lat0)), 0.2))
    n = max(6, int(grid_size))
    lat_values = np.linspace(lat0 - half_lat, lat0 + half_lat, n)
    lon_values = np.linspace(lon0 - half_lon, lon0 + half_lon, n)

    G = nx.MultiDiGraph()
    G.graph.update({"place": place, "synthetic": True, "crs": "epsg:4326"})

    node_ids: dict[tuple[int, int], int] = {}
    node_id = 0
    for row, lat in enumerate(lat_values):
        for col, lon in enumerate(lon_values):
            jitter_lat = float(rng.normal(0, half_lat * 0.012)) if 0 < row < n - 1 else 0.0
            jitter_lon = float(rng.normal(0, half_lon * 0.012)) if 0 < col < n - 1 else 0.0
            G.add_node(
                node_id,
                x=float(lon + jitter_lon),
                y=float(lat + jitter_lat),
                street_count=4,
            )
            node_ids[(row, col)] = node_id
            node_id += 1

    arterial_rows = {0, n - 1, n // 2}
    arterial_cols = {0, n - 1, n // 2, max(1, n // 3)}
    street_names = [
        "Al Majaz Street",
        "Buhaira Corniche Road",
        "Al Wahda Street",
        "Al Khan Street",
        "Al Qasimia Street",
        "Corniche Road",
        "King Faisal Street",
        "Al Arouba Street",
    ]

    def add_street(a: int, b: int, row: int, col: int, horizontal: bool) -> None:
        lat_a, lon_a = float(G.nodes[a]["y"]), float(G.nodes[a]["x"])
        lat_b, lon_b = float(G.nodes[b]["y"]), float(G.nodes[b]["x"])
        length = haversine_m(lat_a, lon_a, lat_b, lon_b) * float(rng.uniform(1.0, 1.05))
        arterial = row in arterial_rows or col in arterial_cols
        if arterial:
            highway = "primary" if (row == n // 2 or col == n // 2) else "secondary"
        else:
            highway = "residential"
        if row == 0 and horizontal:
            highway = "trunk"
            name = "Buhaira Corniche Road"
        elif highway == "residential" and int(rng.integers(0, 9)) == 0:
            highway = "living_street"
            name = "Local Access Lane"
        else:
            name = street_names[(row * 3 + col + (0 if horizontal else 2)) % len(street_names)]
        lanes = 3 if highway in {"primary", "trunk"} else 2 if highway == "secondary" else 1
        speed = HIGHWAY_SPEED_KPH.get(highway, DEFAULT_SPEED_KPH)
        geometry = None
        if LineString is not None:
            geometry = LineString([(lon_a, lat_a), (lon_b, lat_b)])
        attrs = {
            "highway": highway,
            "name": name,
            "length": float(length),
            "lanes": lanes,
            "maxspeed": str(int(speed)),
            "oneway": False,
            "tunnel": False,
            "bridge": False,
            "geometry": geometry,
        }
        G.add_edge(a, b, key=0, **attrs)
        G.add_edge(b, a, key=0, **attrs)

    for row in range(n):
        for col in range(n):
            a = node_ids[(row, col)]
            if col + 1 < n:
                add_street(a, node_ids[(row, col + 1)], row, col, horizontal=True)
            if row + 1 < n:
                add_street(a, node_ids[(row + 1, col)], row, col, horizontal=False)

    # Mark a central arterial crossing as a pump-dependent underpass.
    tunnel_row = n // 2
    tunnel_col = max(1, n // 2 - 1)
    if (tunnel_row, tunnel_col) in node_ids and (tunnel_row, tunnel_col + 1) in node_ids:
        a = node_ids[(tunnel_row, tunnel_col)]
        b = node_ids[(tunnel_row, tunnel_col + 1)]
        for u, v in ((a, b), (b, a)):
            if G.has_edge(u, v):
                for _, data in G[u][v].items():
                    data["tunnel"] = True
                    data["name"] = "Al Majaz Underpass"
                    data["highway"] = "primary"
                    data["lanes"] = 3
                    data["maxspeed"] = "50"

    # A second low-capacity service loop keeps the synthetic network interesting.
    if n >= 8:
        a = node_ids[(2, 2)]
        b = node_ids[(3, 2)]
        for u, v in ((a, b), (b, a)):
            if G.has_edge(u, v):
                for _, data in G[u][v].items():
                    data["highway"] = "service"
                    data["name"] = "Service Road"
                    data["lanes"] = 1

    return G


# ---------------------------------------------------------------------------
# Top-level loader
# ---------------------------------------------------------------------------


def load_graph(
    place: str = DEFAULT_PLACE,
    radius_m: int = DEFAULT_RADIUS_M,
    network_type: str = DEFAULT_NETWORK_TYPE,
    use_elevation_api: bool = True,
    force_refresh: bool = False,
    allow_synthetic_fallback: bool = True,
) -> GraphBundle:
    """Load a city graph with a three-tier OSM -> cache -> synthetic strategy."""

    place = (place or DEFAULT_PLACE).strip() or DEFAULT_PLACE
    radius_m = int(max(600, min(8000, radius_m)))
    network_type = network_type if network_type in {"drive", "drive_service", "all"} else "drive"

    graph_path, meta_path = _cache_paths(place, radius_m, network_type)
    if force_refresh:
        for path in (graph_path, meta_path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    if graph_path.exists() and meta_path.exists() and not force_refresh:
        try:
            bundle = _load_cached_bundle(graph_path, meta_path)
            bundle.radius_m = radius_m
            bundle.network_type = network_type
            return bundle
        except Exception:
            # Corrupt cache: fall through to a fresh fetch.
            pass

    warnings: list[str] = []
    center, geocode_bounds, geocode_warning = _resolve_location(place)
    if geocode_warning:
        warnings.append(geocode_warning)

    offline = os.environ.get("FLOOD_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
    source = "osm-live"
    if offline:
        source = "synthetic"
        warnings.append(
            "FLOOD_OFFLINE is enabled; skipping the live OSM download and using "
            "the deterministic synthetic street grid."
        )
        G = build_synthetic_graph(place, center, radius_m)
    else:
        try:
            G = _fetch_osm_graph(center, radius_m, network_type)
        except Exception as exc:
            if not allow_synthetic_fallback:
                raise
            source = "synthetic"
            warnings.append(
                f"Live OSM fetch failed ({type(exc).__name__}: {exc}). "
                "Using a deterministic synthetic Sharjah-style street grid."
            )
            G = build_synthetic_graph(place, center, radius_m)

    bundle = prepare_graph(G, place, center, use_elevation_api, warnings)
    bundle.source = source
    bundle.radius_m = radius_m
    bundle.network_type = network_type
    bundle.bounds = graph_bounds(G)
    bundle.hospitals = extract_hospitals(
        G,
        center,
        radius_m,
        allow_osm=(source == "osm-live"),
        warnings=warnings,
    )
    bundle.warnings = warnings
    bundle.cache_path = _save_cached_bundle(bundle)
    return bundle


# ---------------------------------------------------------------------------
# Trip presets / display helpers
# ---------------------------------------------------------------------------


def points_within_bounds(
    points: Iterable[dict[str, Any]],
    bounds: tuple[float, float, float, float],
    padding: float = 0.02,
) -> list[dict[str, Any]]:
    north, south, east, west = bounds
    lat_pad = (north - south) * padding
    lon_pad = (east - west) * padding
    result: list[dict[str, Any]] = []
    for point in points:
        lat, lon = float(point["lat"]), float(point["lon"])
        if south - lat_pad <= lat <= north + lat_pad and west - lon_pad <= lon <= east + lon_pad:
            result.append(dict(point))
    return result


def default_trip(bundle: GraphBundle) -> tuple[dict[str, Any], dict[str, Any]]:
    """Choose two sensible endpoints for the current graph."""

    pois = points_within_bounds(DEFAULT_POIS, bundle.bounds)
    by_name = {str(p["name"]): p for p in pois}
    if "Al Khan Lagoon" in by_name and "Sharjah Central Souq" in by_name:
        return by_name["Al Khan Lagoon"], by_name["Sharjah Central Souq"]
    if len(pois) >= 2:
        # Farthest pair among the available presets gives a useful route length.
        best: tuple[float, dict[str, Any], dict[str, Any]] | None = None
        for i, a in enumerate(pois):
            for b in pois[i + 1 :]:
                distance = haversine_m(float(a["lat"]), float(a["lon"]), float(b["lat"]), float(b["lon"]))
                if best is None or distance > best[0]:
                    best = (distance, a, b)
        if best is not None:
            return best[1], best[2]

    north, south, east, west = bundle.bounds
    origin_node = nearest_node(bundle.graph, (south + north) / 2.0, west + (east - west) * 0.18)
    dest_node = nearest_node(bundle.graph, (south + north) / 2.0, west + (east - west) * 0.82)
    o_lat, o_lon = node_latlon(bundle.graph, origin_node)
    d_lat, d_lon = node_latlon(bundle.graph, dest_node)
    return (
        {"name": "Western gateway", "lat": o_lat, "lon": o_lon},
        {"name": "Eastern gateway", "lat": d_lat, "lon": d_lon},
    )


def hospital_by_name(hospitals: Sequence[Hospital], name: str) -> Hospital:
    for hospital in hospitals:
        if hospital.name == name:
            return hospital
    return hospitals[0]


def nearest_hospital(
    hospitals: Sequence[Hospital],
    lat: float,
    lon: float,
) -> Hospital:
    if not hospitals:
        raise ValueError("At least one hospital is required")
    return min(hospitals, key=lambda h: haversine_m(lat, lon, h.lat, h.lon))


def bundle_diagnostics(bundle: GraphBundle) -> dict[str, Any]:
    G = bundle.graph
    lengths = [
        float(data.get("length", 0.0))
        for _, _, _, data in G.edges(keys=True, data=True)
    ]
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "road_km": round(sum(lengths) / 2000.0, 2),  # both directions halved
        "hospitals": len(bundle.hospitals),
        "source": bundle.source,
        "elevation_source": bundle.elevation_source,
        "place": bundle.place,
        "radius_m": bundle.radius_m,
        "cache_path": bundle.cache_path,
    }
