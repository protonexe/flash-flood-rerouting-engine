"""Tests for graph ingestion, terrain enrichment and deterministic fallbacks."""

from __future__ import annotations

import math

import networkx as nx

from config import DEFAULT_CENTER
from graph_engine import (
    build_synthetic_graph,
    default_trip,
    extract_hospitals,
    graph_bounds,
    nearest_node,
    node_latlon,
    prepare_graph,
)


def _synthetic_bundle():
    raw = build_synthetic_graph(
        "Al Majaz, Sharjah, United Arab Emirates",
        DEFAULT_CENTER,
        1600,
        grid_size=9,
    )
    return prepare_graph(
        raw,
        "Al Majaz, Sharjah, United Arab Emirates",
        DEFAULT_CENTER,
        use_elevation_api=False,
    )


def test_synthetic_graph_is_connected_and_enriched():
    bundle = _synthetic_bundle()
    G = bundle.graph
    assert G.number_of_nodes() > 40
    assert G.number_of_edges() > 80
    assert nx.is_strongly_connected(G)

    for _, data in G.nodes(data=True):
        assert "elevation_m" in data
        assert 0.0 <= float(data["terrain_risk"]) <= 1.0
        assert math.isfinite(float(data["elevation_m"]))

    for _, _, _, data in G.edges(keys=True, data=True):
        assert float(data["length"]) > 0
        assert float(data["travel_time_s"]) > 0
        assert float(data["drainage_capacity_mm_hr"]) >= 6.0
        assert 0.0 <= float(data["low_point_risk"]) <= 1.0
        assert data["highway"] in {
            "motorway",
            "motorway_link",
            "trunk",
            "trunk_link",
            "primary",
            "primary_link",
            "secondary",
            "secondary_link",
            "tertiary",
            "tertiary_link",
            "residential",
            "living_street",
            "service",
            "unclassified",
            "road",
            "track",
        }


def test_synthetic_elevation_is_deterministic():
    bundle_a = _synthetic_bundle()
    bundle_b = _synthetic_bundle()
    elev_a = {n: round(float(d["elevation_m"]), 6) for n, d in bundle_a.graph.nodes(data=True)}
    elev_b = {n: round(float(d["elevation_m"]), 6) for n, d in bundle_b.graph.nodes(data=True)}
    assert elev_a == elev_b


def test_bounds_and_nearest_node():
    bundle = _synthetic_bundle()
    north, south, east, west = graph_bounds(bundle.graph)
    assert north > south
    assert east > west
    lat, lon = node_latlon(bundle.graph, 0)
    assert nearest_node(bundle.graph, lat, lon) == 0
    assert nearest_node(bundle.graph, (north + south) / 2, (east + west) / 2) in bundle.graph


def test_hospital_fallback_and_default_trip():
    bundle = _synthetic_bundle()
    hospitals = extract_hospitals(
        bundle.graph,
        DEFAULT_CENTER,
        1600,
        allow_osm=False,
    )
    assert hospitals
    assert all(h.node in bundle.graph for h in hospitals)
    origin, destination = default_trip(bundle)
    assert origin["name"] != destination["name"]
    assert nearest_node(bundle.graph, origin["lat"], origin["lon"]) in bundle.graph
    assert nearest_node(bundle.graph, destination["lat"], destination["lon"]) in bundle.graph


def test_underpass_is_present_and_marked():
    bundle = _synthetic_bundle()
    underpasses = [
        data
        for _, _, _, data in bundle.graph.edges(keys=True, data=True)
        if data.get("is_underpass")
    ]
    assert underpasses
    assert any(data.get("is_tunnel") for data in underpasses)
