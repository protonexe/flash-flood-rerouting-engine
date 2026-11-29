"""Rainfall-runoff, drainage and depression-ponding simulation.

The model is intentionally explainable rather than a full 2-D hydrodynamic
solver. It combines:

* direct rainfall over each road surface,
* upstream flow accumulation on an elevation-ordered DAG,
* slope-dependent shedding,
* storm-sewer capacity and depression storage,
* local ponding at topographic sinks and underpasses.

Every term is deterministic, so the same rainfall scenario always produces the
same depths. Depths are expressed in centimetres and follow the brief's
Dry / Caution / Flooded thresholds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import networkx as nx
import numpy as np

from config import (
    ABSOLUTE_MAX_DEPTH_CM,
    BASE_DEPRESSION_STORAGE_MM,
    CAUTION_MAX_CM,
    DRAINAGE_SYSTEM_EFFICIENCY,
    DRY_MAX_CM,
    MAX_POND_DEPTH_CM,
    NODE_LOCAL_AREA_M2,
    PONDING_DELIVERY_FACTOR,
)
from graph_engine import haversine_m


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class PhysicalEdge:
    """A unique road segment, independent of travel direction.

    OSM stores two directed edges for a bidirectional street. Hydraulics are a
    property of the physical segment, so both directions receive the same
    depth. ``edge_keys`` keeps the mapping back to the routing graph.
    """

    index: int
    high: int
    low: int
    edge_keys: list[tuple[int, int, int]]
    highway: str
    name: str
    length_m: float
    width_m: float
    area_m2: float
    slope_pct: float
    capacity_mm_hr: float
    storage_mm: float
    runoff_coeff: float
    low_point_risk: float
    is_underpass: bool
    upstream_area_m2: float = 0.0
    depth_cm: float = 0.0
    gross_runoff_mm: float = 0.0
    drained_mm: float = 0.0

    @property
    def category(self) -> str:
        return classify_depth(self.depth_cm)


@dataclass
class FloodResult:
    """Complete output of one storm scenario."""

    rainfall_mm_hr: float
    duration_min: float
    total_rain_mm: float
    edge_depth_cm: dict[tuple[int, int, int], float]
    node_ponding_cm: dict[int, float]
    physical_edges: list[PhysicalEdge]
    total_km: float
    dry_km: float
    caution_km: float
    flooded_km: float
    critical_flooded_km: float
    passable_pct: float
    max_depth_cm: float
    mean_depth_cm: float
    risk_score: float
    depression_count: int
    hydrograph: list[dict[str, float]] = field(default_factory=list)

    def depth(self, u: int, v: int, key: int | None = None) -> float:
        if key is not None:
            value = self.edge_depth_cm.get((u, v, key))
            if value is not None:
                return float(value)
        for k in self.edge_depth_cm:
            if k[0] == u and k[1] == v:
                return float(self.edge_depth_cm[k])
        # A reverse-direction fallback keeps routing robust on partial graphs.
        for k in self.edge_depth_cm:
            if k[0] == v and k[1] == u:
                return float(self.edge_depth_cm[k])
        return 0.0

    @property
    def classification_counts(self) -> dict[str, int]:
        counts = {"dry": 0, "caution": 0, "flooded": 0}
        for edge in self.physical_edges:
            counts[edge.category] += 1
        return counts


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def classify_depth(depth_cm: float) -> str:
    """Return ``dry``, ``caution`` or ``flooded`` for a depth in centimetres."""

    if depth_cm < DRY_MAX_CM:
        return "dry"
    if depth_cm <= CAUTION_MAX_CM:
        return "caution"
    return "flooded"


def category_label(category: str) -> str:
    return {
        "dry": "Dry (<5 cm)",
        "caution": "Caution / SUV (5–20 cm)",
        "flooded": "Flooded / impassable (>20 cm)",
    }.get(category, category)


# ---------------------------------------------------------------------------
# Physical-edge construction and flow ordering
# ---------------------------------------------------------------------------


def _node_elevations(G: nx.MultiDiGraph) -> dict[int, float]:
    return {
        int(node): float(data.get("elevation_m", 0.0))
        for node, data in G.nodes(data=True)
    }


def _edge_attr_length(G: nx.MultiDiGraph, u: int, v: int, data: dict[str, Any]) -> float:
    try:
        length = float(data.get("length", 0.0))
    except (TypeError, ValueError):
        length = 0.0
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
        return 25.0


def build_physical_edges(G: nx.MultiDiGraph) -> list[PhysicalEdge]:
    """Collapse directed OSM edges into unique physical road segments.

    The result is ordered from high to low potential. Ties are broken by node
    id, which guarantees an acyclic flow network even on perfectly flat DEMs.
    """

    if G.number_of_nodes() == 0:
        return []

    elevations = _node_elevations(G)
    flow_order = sorted(
        G.nodes,
        key=lambda node: (-elevations.get(int(node), 0.0), str(node)),
    )
    rank = {int(node): position for position, node in enumerate(flow_order)}

    # Group reverse pairs and duplicate ways. Length and highway are included
    # so genuinely distinct parallel segments are not merged.
    groups: dict[tuple[int, int, int, str], list[tuple[int, int, int, dict[str, Any]]]] = {}
    for u, v, key, data in G.edges(keys=True, data=True):
        u_i, v_i = int(u), int(v)
        if u_i == v_i:
            continue
        a, b = (u_i, v_i) if u_i < v_i else (v_i, u_i)
        length_bucket = int(round(_edge_attr_length(G, u_i, v_i, data)))
        highway = str(data.get("highway", "unclassified"))
        group_key = (a, b, length_bucket, highway)
        groups.setdefault(group_key, []).append((u_i, v_i, int(key), data))

    physical: list[PhysicalEdge] = []
    for index, (_, members) in enumerate(sorted(groups.items(), key=lambda item: item[0])):
        u, v, _, data = members[0]
        high, low = (u, v) if rank.get(u, 0) <= rank.get(v, 0) else (v, u)
        length = _edge_attr_length(G, u, v, data)
        width = float(data.get("road_width_m", 7.0))
        area = max(1.0, length * width)
        capacity = float(data.get("drainage_capacity_mm_hr", 30.0))
        storage = float(data.get("depression_storage_mm", BASE_DEPRESSION_STORAGE_MM))
        runoff = float(data.get("runoff_coefficient", 0.90))
        low_risk = float(data.get("low_point_risk", 0.25))
        is_underpass = bool(data.get("is_underpass", False))
        elevation_high = elevations.get(high, 0.0)
        elevation_low = elevations.get(low, 0.0)
        slope = max(0.0, (elevation_high - elevation_low) / max(length, 1.0) * 100.0)
        slope = float(np.clip(slope, 0.0, 35.0))

        edge_keys = [(m[0], m[1], m[2]) for m in members]
        physical.append(
            PhysicalEdge(
                index=index,
                high=high,
                low=low,
                edge_keys=edge_keys,
                highway=str(data.get("highway", "unclassified")),
                name=str(data.get("name", "") or ""),
                length_m=length,
                width_m=width,
                area_m2=area,
                slope_pct=slope,
                capacity_mm_hr=capacity,
                storage_mm=storage,
                runoff_coeff=runoff,
                low_point_risk=low_risk,
                is_underpass=is_underpass,
            )
        )
    return physical


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------


def simulate_flood(
    G: nx.MultiDiGraph,
    rainfall_mm_hr: float,
    duration_min: float,
) -> FloodResult:
    """Simulate water depth on every physical road segment.

    Parameters
    ----------
    G:
        Enriched graph from :func:`graph_engine.load_graph`.
    rainfall_mm_hr:
        Rainfall intensity in mm/hour (0–100 in the dashboard).
    duration_min:
        Storm duration in minutes.
    """

    rainfall_mm_hr = float(max(0.0, min(250.0, rainfall_mm_hr)))
    duration_min = float(max(0.0, min(720.0, duration_min)))
    duration_h = duration_min / 60.0
    total_rain_mm = rainfall_mm_hr * duration_h
    physical = build_physical_edges(G)

    if not physical:
        return FloodResult(
            rainfall_mm_hr=rainfall_mm_hr,
            duration_min=duration_min,
            total_rain_mm=total_rain_mm,
            edge_depth_cm={},
            node_ponding_cm={},
            physical_edges=[],
            total_km=0.0,
            dry_km=0.0,
            caution_km=0.0,
            flooded_km=0.0,
            critical_flooded_km=0.0,
            passable_pct=100.0,
            max_depth_cm=0.0,
            mean_depth_cm=0.0,
            risk_score=0.0,
            depression_count=0,
        )

    elevations = _node_elevations(G)
    flow_order = sorted(
        G.nodes,
        key=lambda node: (-elevations.get(int(node), 0.0), str(node)),
    )

    outgoing: dict[int, list[PhysicalEdge]] = {}
    incoming: dict[int, list[PhysicalEdge]] = {}
    node_incoming_area: dict[int, float] = {int(node): 0.0 for node in G.nodes}
    incident_area: dict[int, float] = {int(node): 0.0 for node in G.nodes}
    incident_capacity: dict[int, float] = {int(node): 0.0 for node in G.nodes}

    for edge in physical:
        outgoing.setdefault(edge.high, []).append(edge)
        incoming.setdefault(edge.low, []).append(edge)
        # The road surface's own rainfall reaches the lower node.
        node_incoming_area[edge.low] = node_incoming_area.get(edge.low, 0.0) + edge.area_m2
        incident_area[edge.high] = incident_area.get(edge.high, 0.0) + edge.area_m2
        incident_area[edge.low] = incident_area.get(edge.low, 0.0) + edge.area_m2
        incident_capacity[edge.high] = max(incident_capacity.get(edge.high, 0.0), edge.capacity_mm_hr)
        incident_capacity[edge.low] = max(incident_capacity.get(edge.low, 0.0), edge.capacity_mm_hr)

    # Flow accumulation in elevation order. The graph orientation is a DAG, so
    # one pass is exact for the steady-state upstream-area calculation.
    pond_areas: dict[int, float] = {}
    for node in flow_order:
        node_i = int(node)
        area = node_incoming_area.get(node_i, 0.0) + NODE_LOCAL_AREA_M2
        outs = outgoing.get(node_i, [])
        if not outs:
            pond_areas[node_i] = area
            continue

        weights: list[float] = []
        for edge in outs:
            # Flatter roads still convey water; width and slope decide the split.
            weight = edge.width_m * (0.18 + min(edge.slope_pct, 8.0))
            weights.append(max(0.05, weight))
        weight_sum = sum(weights)
        for edge, weight in zip(outs, weights):
            share = area * weight / weight_sum
            edge.upstream_area_m2 += share
            node_incoming_area[edge.low] = node_incoming_area.get(edge.low, 0.0) + share

    # Depth from direct + upstream runoff, drainage and slope shedding.
    for edge in physical:
        direct_mm = total_rain_mm * edge.runoff_coeff
        upstream_ratio = min(edge.upstream_area_m2 / max(edge.area_m2, 1.0), 30.0)
        upstream_boost = 0.38 * math.log1p(upstream_ratio)
        gross_mm = direct_mm * (1.0 + upstream_boost)
        drainage_mm = edge.capacity_mm_hr * duration_h * DRAINAGE_SYSTEM_EFFICIENCY
        slope_shed_mm = min(35.0, edge.slope_pct * 7.0)
        storage_mm = edge.storage_mm
        net_mm = gross_mm - drainage_mm - slope_shed_mm - storage_mm
        net_mm *= 1.0 + 0.55 * edge.low_point_risk
        if edge.is_underpass:
            net_mm *= 1.25
        edge.gross_runoff_mm = gross_mm
        edge.drained_mm = drainage_mm + slope_shed_mm
        edge.depth_cm = float(
            np.clip(max(0.0, net_mm) / 10.0, 0.0, ABSOLUTE_MAX_DEPTH_CM)
        )

    # Depression ponding. Sinks receive upstream runoff but have no downhill
    # outlet, so a fraction is stored in a local pond and overlaid on adjacent
    # low-lying roads. Underpasses receive an additional trap factor.
    node_ponding_cm: dict[int, float] = {}
    for node, area in pond_areas.items():
        if total_rain_mm <= 0.0:
            continue
        local_incident_area = incident_area.get(node, 0.0)
        pond_surface = 700.0 + 0.30 * local_incident_area
        runoff_volume = (
            area
            * (total_rain_mm / 1000.0)
            * 0.90
            * PONDING_DELIVERY_FACTOR
        )
        # Even a blocked sink has some residual drainage / infiltration.
        residual_loss = (
            pond_surface
            * (0.012 + (incident_capacity.get(node, 20.0) / 1000.0) * duration_h * 0.45)
        )
        net_volume = max(0.0, runoff_volume - residual_loss)
        depth = net_volume / max(pond_surface, 1.0) * 100.0
        underpass_factor = 1.65 if any(e.is_underpass for e in incoming.get(node, []) + outgoing.get(node, [])) else 1.0
        depth = float(np.clip(depth * underpass_factor, 0.0, MAX_POND_DEPTH_CM))
        if depth < 0.1:
            continue
        node_ponding_cm[node] = depth
        adjacent = incoming.get(node, []) + outgoing.get(node, [])
        for edge in adjacent:
            weight = 0.28 + 0.72 * edge.low_point_risk
            edge.depth_cm = float(
                np.clip(
                    edge.depth_cm + depth * weight * 0.55,
                    0.0,
                    ABSOLUTE_MAX_DEPTH_CM,
                )
            )

    # Map physical depths onto both directions of every OSM edge.
    edge_depth_cm: dict[tuple[int, int, int], float] = {}
    for edge in physical:
        for key in edge.edge_keys:
            edge_depth_cm[key] = float(edge.depth_cm)

    lengths = np.asarray([edge.length_m for edge in physical], dtype=float)
    depths = np.asarray([edge.depth_cm for edge in physical], dtype=float)
    total_km = float(lengths.sum() / 1000.0)
    dry_mask = depths < DRY_MAX_CM
    caution_mask = (depths >= DRY_MAX_CM) & (depths <= CAUTION_MAX_CM)
    flooded_mask = depths > CAUTION_MAX_CM
    dry_km = float(lengths[dry_mask].sum() / 1000.0)
    caution_km = float(lengths[caution_mask].sum() / 1000.0)
    flooded_km = float(lengths[flooded_mask].sum() / 1000.0)
    passable_km = dry_km + caution_km
    passable_pct = 100.0 * passable_km / total_km if total_km > 0 else 100.0

    critical_mask = np.asarray(
        [
            edge.highway in {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"}
            and edge.depth_cm > CAUTION_MAX_CM
            for edge in physical
        ],
        dtype=bool,
    )
    critical_flooded_km = float(lengths[critical_mask].sum() / 1000.0)

    max_depth = float(depths.max()) if len(depths) else 0.0
    mean_depth = float(np.average(depths, weights=np.maximum(lengths, 1.0))) if len(depths) else 0.0

    flooded_fraction = flooded_km / max(total_km, 1e-9)
    caution_fraction = caution_km / max(total_km, 1e-9)
    risk_score = 100.0 * (
        0.42 * flooded_fraction
        + 0.18 * caution_fraction
        + 0.22 * min(1.0, max_depth / 60.0)
        + 0.10 * min(1.0, rainfall_mm_hr / 100.0)
        + 0.08 * min(1.0, critical_flooded_km / 5.0)
    )
    risk_score = float(np.clip(risk_score, 0.0, 100.0))

    # A small scenario hydrograph makes the dashboard's temporal behaviour
    # explicit without requiring a second simulation run.
    hydrograph = _build_hydrograph(
        total_rain_mm=total_rain_mm,
        duration_min=duration_min,
        passable_pct=passable_pct,
        max_depth=max_depth,
        risk_score=risk_score,
    )

    return FloodResult(
        rainfall_mm_hr=rainfall_mm_hr,
        duration_min=duration_min,
        total_rain_mm=total_rain_mm,
        edge_depth_cm=edge_depth_cm,
        node_ponding_cm=node_ponding_cm,
        physical_edges=physical,
        total_km=total_km,
        dry_km=dry_km,
        caution_km=caution_km,
        flooded_km=flooded_km,
        critical_flooded_km=critical_flooded_km,
        passable_pct=passable_pct,
        max_depth_cm=max_depth,
        mean_depth_cm=mean_depth,
        risk_score=risk_score,
        depression_count=len(node_ponding_cm),
        hydrograph=hydrograph,
    )


def _build_hydrograph(
    total_rain_mm: float,
    duration_min: float,
    passable_pct: float,
    max_depth: float,
    risk_score: float,
) -> list[dict[str, float]]:
    """Create a smooth illustrative storm response for the KPI sparkline."""

    steps = 18
    result: list[dict[str, float]] = []
    for i in range(steps + 1):
        progress = i / steps
        # Rainfall ramps up quickly then decays; ponding lags behind it.
        rain_shape = math.sin(math.pi * min(1.0, progress * 1.15)) ** 0.8
        if progress > 0.86:
            rain_shape *= max(0.0, (1.0 - progress) / 0.14)
        depth = max_depth * (0.18 + 0.82 * rain_shape) if total_rain_mm > 0 else 0.0
        passable = max(0.0, passable_pct - (100.0 - passable_pct) * 0.35 * rain_shape)
        risk = risk_score * (0.35 + 0.65 * rain_shape)
        result.append(
            {
                "minute": round(progress * duration_min, 1),
                "rain_factor": round(rain_shape, 4),
                "depth_cm": round(depth, 2),
                "passable_pct": round(passable, 2),
                "risk_score": round(risk, 2),
            }
        )
    return result


def flooded_edges_dataframe_rows(G: nx.MultiDiGraph, result: FloodResult) -> list[dict[str, Any]]:
    """Flatten physical edges for CSV export / dataframe display."""

    rows: list[dict[str, Any]] = []
    for edge in result.physical_edges:
        rows.append(
            {
                "highway": edge.highway,
                "name": edge.name,
                "length_m": round(edge.length_m, 1),
                "depth_cm": round(edge.depth_cm, 2),
                "category": edge.category,
                "capacity_mm_hr": round(edge.capacity_mm_hr, 1),
                "slope_pct": round(edge.slope_pct, 2),
                "low_point_risk": round(edge.low_point_risk, 3),
                "upstream_area_m2": round(edge.upstream_area_m2, 1),
                "underpass": edge.is_underpass,
            }
        )
    return rows


def scenario_summary(result: FloodResult) -> dict[str, Any]:
    return {
        "rainfall_mm_hr": result.rainfall_mm_hr,
        "duration_min": result.duration_min,
        "total_rain_mm": round(result.total_rain_mm, 1),
        "total_km": round(result.total_km, 2),
        "dry_km": round(result.dry_km, 2),
        "caution_km": round(result.caution_km, 2),
        "flooded_km": round(result.flooded_km, 2),
        "critical_flooded_km": round(result.critical_flooded_km, 2),
        "passable_pct": round(result.passable_pct, 1),
        "max_depth_cm": round(result.max_depth_cm, 1),
        "mean_depth_cm": round(result.mean_depth_cm, 2),
        "risk_score": round(result.risk_score, 1),
        "depression_count": result.depression_count,
    }
