"""Dynamic multi-profile A* routing and hospital-accessibility analysis.

The router is intentionally independent of NetworkX's built-in A* so that the
water-depth penalty, hard clearance limits and edge-level metadata are fully
transparent and testable.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import networkx as nx
import numpy as np

from config import PROFILES, RouteProfile
from flood_sim import FloodResult
from graph_engine import Hospital, haversine_m, node_latlon


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class RouteResult:
    profile_key: str
    label: str
    short_label: str
    color: str
    found: bool
    nodes: list[int] = field(default_factory=list)
    edges: list[tuple[int, int, int]] = field(default_factory=list)
    distance_m: float = 0.0
    eta_min: float = 0.0
    max_depth_cm: float = 0.0
    mean_depth_cm: float = 0.0
    flooded_km: float = 0.0
    risk_score: float = 0.0
    cost: float = 0.0
    reason: str = ""
    speed_factor: float = 1.0

    @property
    def distance_km(self) -> float:
        return self.distance_m / 1000.0

    def to_row(self) -> dict[str, Any]:
        return {
            "Route": self.short_label,
            "Status": "OK" if self.found else "NO SAFE ROUTE",
            "Distance (km)": round(self.distance_km, 2) if self.found else None,
            "ETA (min)": round(self.eta_min, 1) if self.found else None,
            "Max depth (cm)": round(self.max_depth_cm, 1) if self.found else None,
            "Flooded km": round(self.flooded_km, 2) if self.found else None,
            "Risk /100": round(self.risk_score, 1) if self.found else None,
            "Note": self.reason,
        }


@dataclass
class IsolatedZone:
    nodes: list[int]
    size: int
    centroid_lat: float
    centroid_lon: float
    nearest_hospital: str
    nearest_hospital_distance_km: float

    def to_row(self) -> dict[str, Any]:
        return {
            "Zone nodes": self.size,
            "Centroid lat": round(self.centroid_lat, 5),
            "Centroid lon": round(self.centroid_lon, 5),
            "Nearest hospital": self.nearest_hospital,
            "Distance to hospital (km)": round(self.nearest_hospital_distance_km, 2),
        }


@dataclass
class IsolationResult:
    zones: list[IsolatedZone]
    isolated_nodes: set[int]
    isolated_edges: list[tuple[int, int, int]]
    reachable_node_pct: float
    threshold_cm: float
    passable_node_count: int = 0


# ---------------------------------------------------------------------------
# Edge cost model
# ---------------------------------------------------------------------------


def _edge_base_time(data: dict[str, Any]) -> float:
    try:
        travel_time = float(data.get("travel_time_s", 0.0))
    except (TypeError, ValueError):
        travel_time = 0.0
    if travel_time > 0.0:
        return travel_time
    try:
        length = float(data.get("length", 0.0))
        speed = max(float(data.get("speed_kph", 30.0)), 1.0)
    except (TypeError, ValueError):
        return 30.0
    return max(length, 1.0) / (speed * 1000.0 / 3600.0)


def _depth_multiplier(depth_cm: float, profile: RouteProfile) -> float:
    """Return an infinite cost for blocked edges or a finite aversion factor."""

    if profile.ignore_water:
        return 1.0
    if profile.max_depth_cm is not None and depth_cm > profile.max_depth_cm:
        return math.inf
    if depth_cm <= profile.caution_cm:
        return 1.0
    if profile.key == "commuter":
        # 5 cm starts a strong penalty; 15 cm is the hard cut-off.
        return 4.0 + 1.35 * (depth_cm - profile.caution_cm)
    if profile.key == "ambulance":
        # High-clearance vehicles may proceed up to 25 cm, but slowly and with
        # increasing risk. The penalty is deliberately lower than for commuters.
        if depth_cm <= 15.0:
            return 1.20 + 0.11 * (depth_cm - 5.0)
        return 2.30 + 0.30 * (depth_cm - 15.0)
    return 1.0 + 0.25 * (depth_cm - profile.caution_cm)


def _edge_eta_multiplier(depth_cm: float, profile: RouteProfile) -> float:
    """Physical slowdown used for the displayed ETA (separate from A* cost)."""

    if profile.ignore_water:
        return 1.0
    if profile.key == "commuter":
        return 1.0 + 0.9 * min(1.0, depth_cm / 15.0)
    if profile.key == "ambulance":
        return 1.0 + 0.35 * min(1.0, depth_cm / 25.0)
    return 1.0 + 0.5 * min(1.0, depth_cm / 25.0)


def _graph_max_speed_mps(G: nx.MultiDiGraph) -> float:
    speeds = [
        float(data.get("speed_kph", 30.0))
        for _, _, _, data in G.edges(keys=True, data=True)
    ]
    max_kph = max(speeds) if speeds else 60.0
    return max(max_kph * 1000.0 / 3600.0, 5.0)


def _heuristic(
    G: nx.MultiDiGraph,
    node: int,
    destination: int,
    max_speed_mps: float,
    speed_factor: float,
) -> float:
    try:
        lat1, lon1 = node_latlon(G, node)
        lat2, lon2 = node_latlon(G, destination)
        distance = haversine_m(lat1, lon1, lat2, lon2)
    except (KeyError, TypeError, ValueError):
        return 0.0
    # Divide by the profile's speed factor as well, preserving admissibility.
    return distance / max(max_speed_mps * max(speed_factor, 0.1), 0.1)


# ---------------------------------------------------------------------------
# A*
# ---------------------------------------------------------------------------


def a_star_route(
    G: nx.MultiDiGraph,
    origin: int,
    destination: int,
    flood: FloodResult,
    profile_key: str,
) -> RouteResult:
    """Find a route for one profile using a custom A* implementation."""

    if profile_key not in PROFILES:
        raise ValueError(f"Unknown routing profile: {profile_key}")
    profile = PROFILES[profile_key]

    if origin not in G or destination not in G:
        return RouteResult(
            profile_key=profile.key,
            label=profile.label,
            short_label=profile.short_label,
            color=profile.color,
            found=False,
            reason="Origin or destination is outside the graph.",
            speed_factor=profile.speed_factor,
        )

    max_speed = _graph_max_speed_mps(G)
    g_score: dict[int, float] = {origin: 0.0}
    parent: dict[int, tuple[int, int]] = {}
    closed: set[int] = set()
    counter = 0
    start_h = _heuristic(G, origin, destination, max_speed, profile.speed_factor)
    open_set: list[tuple[float, float, int, int]] = [(start_h, 0.0, counter, origin)]

    found = False
    blocked_edges_seen = 0

    while open_set:
        _, current_g, _, u = heapq.heappop(open_set)
        if u in closed:
            continue
        if current_g > g_score.get(u, math.inf) + 1e-9:
            continue
        if u == destination:
            found = True
            break
        closed.add(u)

        for v, keyed_edges in G[u].items():
            if v in closed:
                # A* still needs to consider edges into closed nodes only if a
                # cheaper path appears; the g-score check below handles that.
                pass
            for key, data in keyed_edges.items():
                depth = flood.depth(u, v, key)
                multiplier = _depth_multiplier(depth, profile)
                if math.isinf(multiplier):
                    blocked_edges_seen += 1
                    continue
                hazard = 1.0
                if not profile.ignore_water:
                    hazard += profile.hazard_aversion * float(data.get("low_point_risk", 0.0))
                edge_cost = _edge_base_time(data) * multiplier * hazard / profile.speed_factor
                tentative = current_g + edge_cost
                if tentative + 1e-9 < g_score.get(v, math.inf):
                    g_score[v] = tentative
                    parent[v] = (u, int(key))
                    # Re-open a node if a genuinely cheaper path is discovered.
                    # With a consistent heuristic this is rare, but the explicit
                    # reset keeps the implementation correct for all profiles.
                    closed.discard(v)
                    counter += 1
                    h = _heuristic(G, v, destination, max_speed, profile.speed_factor)
                    heapq.heappush(open_set, (tentative + h, tentative, counter, v))

    if not found or destination not in parent and origin != destination:
        reason = f"No route satisfies the {profile.short_label.lower()} depth limit."
        if profile.max_depth_cm is not None and blocked_edges_seen:
            reason = (
                f"No continuous route under the {profile.max_depth_cm:.0f} cm "
                f"clearance limit ({blocked_edges_seen} flooded edge directions blocked)."
            )
        elif not blocked_edges_seen:
            reason = "The road graph is disconnected for this origin/destination pair."
        return RouteResult(
            profile_key=profile.key,
            label=profile.label,
            short_label=profile.short_label,
            color=profile.color,
            found=False,
            reason=reason,
            speed_factor=profile.speed_factor,
        )

    nodes = [destination]
    edges: list[tuple[int, int, int]] = []
    cursor = destination
    guard = 0
    while cursor != origin and guard < len(G) + 5:
        previous = parent.get(cursor)
        if previous is None:
            break
        u, key = previous
        edges.append((u, cursor, key))
        nodes.append(u)
        cursor = u
        guard += 1
    nodes.reverse()
    edges.reverse()

    if not nodes or nodes[0] != origin:
        return RouteResult(
            profile_key=profile.key,
            label=profile.label,
            short_label=profile.short_label,
            color=profile.color,
            found=False,
            reason="Route reconstruction failed.",
            speed_factor=profile.speed_factor,
        )

    distance_m = 0.0
    eta_s = 0.0
    max_depth = 0.0
    weighted_depth = 0.0
    flooded_m = 0.0
    hazard_total = 0.0
    for u, v, key in edges:
        data = G.get_edge_data(u, v, key) or G.get_edge_data(u, v, 0) or {}
        length = float(data.get("length", 0.0))
        depth = flood.depth(u, v, key)
        base_time = _edge_base_time(data)
        distance_m += length
        eta_s += base_time * _edge_eta_multiplier(depth, profile) / profile.speed_factor
        max_depth = max(max_depth, depth)
        weighted_depth += depth * max(length, 1.0)
        if depth > 20.0:
            flooded_m += length
        hazard_total += float(data.get("low_point_risk", 0.0)) * max(length, 1.0)

    mean_depth = weighted_depth / max(distance_m, 1.0)
    flooded_fraction = flooded_m / max(distance_m, 1.0)
    hazard_mean = hazard_total / max(distance_m, 1.0)
    route_risk = 100.0 * (
        0.48 * flooded_fraction
        + 0.30 * min(1.0, max_depth / 50.0)
        + 0.14 * min(1.0, mean_depth / 20.0)
        + 0.08 * hazard_mean
    )
    route_risk = float(np.clip(route_risk, 0.0, 100.0))

    return RouteResult(
        profile_key=profile.key,
        label=profile.label,
        short_label=profile.short_label,
        color=profile.color,
        found=True,
        nodes=nodes,
        edges=edges,
        distance_m=distance_m,
        eta_min=eta_s / 60.0,
        max_depth_cm=max_depth,
        mean_depth_cm=mean_depth,
        flooded_km=flooded_m / 1000.0,
        risk_score=route_risk,
        cost=g_score.get(destination, eta_s),
        reason="",
        speed_factor=profile.speed_factor,
    )


def route_all_profiles(
    G: nx.MultiDiGraph,
    origin: int,
    destination: int,
    flood: FloodResult,
) -> dict[str, RouteResult]:
    """Run the standard, commuter and ambulance profiles side by side."""

    return {
        key: a_star_route(G, origin, destination, flood, key)
        for key in ("standard", "commuter", "ambulance")
    }


def route_to_hospital(
    G: nx.MultiDiGraph,
    origin: int,
    hospital: Hospital,
    flood: FloodResult,
    profile_key: str = "ambulance",
) -> RouteResult:
    if hospital.node is None:
        return RouteResult(
            profile_key=profile_key,
            label=PROFILES[profile_key].label,
            short_label=PROFILES[profile_key].short_label,
            color=PROFILES[profile_key].color,
            found=False,
            reason="Hospital is not snapped to a road node.",
            speed_factor=PROFILES[profile_key].speed_factor,
        )
    return a_star_route(G, origin, int(hospital.node), flood, profile_key)


# ---------------------------------------------------------------------------
# Hospital accessibility / isolated zones
# ---------------------------------------------------------------------------


def analyze_isolation(
    G: nx.MultiDiGraph,
    hospitals: Sequence[Hospital],
    flood: FloodResult,
    threshold_cm: float = 25.0,
    min_zone_size: int = 2,
) -> IsolationResult:
    """Find road components that cannot be reached from any hospital.

    A passable directed graph is built from edges at or below ``threshold_cm``.
    Its strongly connected components are the candidate zones. A zone is
    "isolated" when no hospital can reach any node in it.
    """

    hospital_nodes = [
        int(h.node)
        for h in hospitals
        if h.node is not None and int(h.node) in G
    ]
    if not hospital_nodes:
        return IsolationResult(
            zones=[],
            isolated_nodes=set(),
            isolated_edges=[],
            reachable_node_pct=0.0,
            threshold_cm=threshold_cm,
            passable_node_count=0,
        )

    passable = nx.DiGraph()
    passable.add_nodes_from(G.nodes)
    passable_edge_map: dict[tuple[int, int], tuple[int, int, int]] = {}
    for u, v, key, _ in G.edges(keys=True, data=True):
        if flood.depth(u, v, key) <= threshold_cm:
            passable.add_edge(u, v)
            passable_edge_map.setdefault((int(u), int(v)), (int(u), int(v), int(key)))

    # Multi-source reachability from all hospitals.
    reachable: set[int] = set()
    queue: deque[int] = deque()
    for node in hospital_nodes:
        if node in passable:
            reachable.add(node)
            queue.append(node)
    while queue:
        u = queue.popleft()
        for v in passable.successors(u):
            if v not in reachable:
                reachable.add(v)
                queue.append(v)

    zones: list[IsolatedZone] = []
    isolated_nodes: set[int] = set()
    for component in nx.strongly_connected_components(passable):
        if len(component) < min_zone_size:
            continue
        if component & reachable:
            continue
        component_nodes = [int(n) for n in component]
        lat_values: list[float] = []
        lon_values: list[float] = []
        for node in component_nodes:
            try:
                lat, lon = node_latlon(G, node)
                lat_values.append(lat)
                lon_values.append(lon)
            except Exception:
                continue
        if not lat_values:
            continue
        centroid_lat = float(np.mean(lat_values))
        centroid_lon = float(np.mean(lon_values))
        nearest = min(
            hospitals,
            key=lambda h: haversine_m(centroid_lat, centroid_lon, h.lat, h.lon),
        )
        distance = haversine_m(centroid_lat, centroid_lon, nearest.lat, nearest.lon) / 1000.0
        zones.append(
            IsolatedZone(
                nodes=sorted(component_nodes),
                size=len(component_nodes),
                centroid_lat=centroid_lat,
                centroid_lon=centroid_lon,
                nearest_hospital=nearest.name,
                nearest_hospital_distance_km=distance,
            )
        )
        isolated_nodes.update(component_nodes)

    zones.sort(key=lambda z: z.size, reverse=True)
    isolated_edges: list[tuple[int, int, int]] = []
    for u, v, key, _ in G.edges(keys=True, data=True):
        if int(u) in isolated_nodes and int(v) in isolated_nodes and flood.depth(u, v, key) <= threshold_cm:
            isolated_edges.append((int(u), int(v), int(key)))

    passable_node_count = int(passable.number_of_nodes())
    reachable_pct = 100.0 * len(reachable) / max(passable_node_count, 1)
    return IsolationResult(
        zones=zones,
        isolated_nodes=isolated_nodes,
        isolated_edges=isolated_edges,
        reachable_node_pct=reachable_pct,
        threshold_cm=threshold_cm,
        passable_node_count=passable_node_count,
    )


def route_comparison_summary(routes: dict[str, RouteResult]) -> dict[str, Any]:
    standard = routes.get("standard")
    commuter = routes.get("commuter")
    ambulance = routes.get("ambulance")
    baseline = standard.eta_min if standard and standard.found else None
    summary: dict[str, Any] = {
        "standard_eta_min": round(baseline, 1) if baseline is not None else None,
        "commuter_eta_min": round(commuter.eta_min, 1) if commuter and commuter.found else None,
        "ambulance_eta_min": round(ambulance.eta_min, 1) if ambulance and ambulance.found else None,
    }
    if baseline is not None:
        for key, route in (("commuter", commuter), ("ambulance", ambulance)):
            if route and route.found:
                summary[f"{key}_delta_min"] = round(route.eta_min - baseline, 1)
                summary[f"{key}_delta_pct"] = round(
                    100.0 * (route.eta_min - baseline) / max(baseline, 1e-9), 1
                )
            else:
                summary[f"{key}_delta_min"] = None
                summary[f"{key}_delta_pct"] = None
    return summary
