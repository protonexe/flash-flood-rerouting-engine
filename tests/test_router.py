"""Tests for custom A* routing and isolated-zone analysis."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from graph_engine import Hospital
from router import a_star_route, analyze_isolation, route_all_profiles


class StubFlood:
    """Minimal FloodResult-compatible object for deterministic router tests."""

    def __init__(self, depths: dict[tuple[int, int, int], float]):
        self.depths = depths

    def depth(self, u: int, v: int, key: int | None = None) -> float:
        if key is not None and (u, v, key) in self.depths:
            return float(self.depths[(u, v, key)])
        for (a, b, _), value in self.depths.items():
            if (a, b) == (u, v):
                return float(value)
        for (a, b, _), value in self.depths.items():
            if (a, b) == (v, u):
                return float(value)
        return 0.0


def _base_graph() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    coords = {
        0: (25.0000, 55.0000),
        1: (25.0000, 55.0100),
        2: (25.0010, 55.0100),
        3: (25.0000, 55.0200),
    }
    for node, (lat, lon) in coords.items():
        G.add_node(node, y=lat, x=lon)
    return G


def _add_edge(G, u, v, length, depth_key, low_risk=0.2):
    for a, b in ((u, v), (v, u)):
        G.add_edge(
            a,
            b,
            key=0,
            length=float(length),
            speed_kph=40.0,
            travel_time_s=float(length) / (40_000.0 / 3600.0),
            low_point_risk=low_risk,
            highway="residential",
            name="Test road",
            geometry=None,
        )
    return (u, v, 0)


def _depths_for(G, mapping):
    depths = {}
    for (u, v), depth in mapping.items():
        if G.has_edge(u, v):
            for key in G[u][v]:
                depths[(u, v, key)] = depth
        if G.has_edge(v, u):
            for key in G[v][u]:
                depths[(v, u, key)] = depth
    return depths


def test_standard_takes_flooded_shortcut_while_commuter_detours():
    G = _base_graph()
    # Direct 0 -> 3 is short but flooded; 0 -> 1 -> 2 -> 3 is a dry detour.
    _add_edge(G, 0, 3, 500, "direct")
    _add_edge(G, 0, 1, 700, "dry")
    _add_edge(G, 1, 2, 700, "dry")
    _add_edge(G, 2, 3, 700, "dry")
    flood = StubFlood(_depths_for(G, {(0, 3): 20.0}))

    standard = a_star_route(G, 0, 3, flood, "standard")
    commuter = a_star_route(G, 0, 3, flood, "commuter")
    ambulance = a_star_route(G, 0, 3, flood, "ambulance")

    assert standard.found
    assert standard.nodes == [0, 3]
    assert standard.max_depth_cm == 20.0

    assert commuter.found
    assert commuter.nodes == [0, 1, 2, 3]
    assert commuter.max_depth_cm == 0.0

    assert ambulance.found
    assert ambulance.nodes == [0, 3]
    assert ambulance.max_depth_cm == 20.0


def test_commuter_and_ambulance_block_deep_water():
    G = _base_graph()
    _add_edge(G, 0, 3, 1000, "deep")
    _add_edge(G, 0, 1, 800, "dry")
    _add_edge(G, 1, 2, 800, "dry")
    _add_edge(G, 2, 3, 800, "dry")
    flood = StubFlood(_depths_for(G, {(0, 3): 30.0}))

    standard = a_star_route(G, 0, 3, flood, "standard")
    commuter = a_star_route(G, 0, 3, flood, "commuter")
    ambulance = a_star_route(G, 0, 3, flood, "ambulance")

    assert standard.found
    assert standard.nodes == [0, 3]
    assert commuter.found
    assert commuter.nodes == [0, 1, 2, 3]
    assert ambulance.found
    assert ambulance.nodes == [0, 1, 2, 3]


def test_no_route_when_all_links_blocked():
    G = _base_graph()
    _add_edge(G, 0, 3, 1000, "deep")
    flood = StubFlood(_depths_for(G, {(0, 3): 40.0}))
    commuter = a_star_route(G, 0, 3, flood, "commuter")
    assert not commuter.found
    assert "15 cm" in commuter.reason


def test_route_all_profiles_returns_three_profiles():
    G = _base_graph()
    _add_edge(G, 0, 1, 500, "dry")
    flood = StubFlood(_depths_for(G, {(0, 1): 0.0}))
    routes = route_all_profiles(G, 0, 1, flood)
    assert set(routes) == {"standard", "commuter", "ambulance"}
    assert all(route.found for route in routes.values())


def test_isolated_zone_detection():
    G = _base_graph()
    # Component A: 0 <-> 1. Component B: 2 <-> 3. The 1 <-> 2 link is flooded.
    _add_edge(G, 0, 1, 500, "dry")
    _add_edge(G, 2, 3, 500, "dry")
    _add_edge(G, 1, 2, 500, "cut")
    flood = StubFlood(_depths_for(G, {(1, 2): 30.0}))
    hospitals = [
        Hospital(name="Test Hospital", lat=25.0, lon=55.0, node=0, source="test")
    ]
    result = analyze_isolation(G, hospitals, flood, threshold_cm=25.0)
    assert len(result.zones) == 1
    assert result.zones[0].nodes == [2, 3]
    assert result.zones[0].size == 2
    assert result.zones[0].nearest_hospital == "Test Hospital"
    assert result.reachable_node_pct < 100.0
    assert set(result.isolated_nodes) == {2, 3}
