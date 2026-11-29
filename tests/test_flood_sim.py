"""Tests for the rainfall-runoff and ponding model."""

from __future__ import annotations

import pytest

from config import DEFAULT_CENTER
from flood_sim import (
    build_physical_edges,
    classify_depth,
    scenario_summary,
    simulate_flood,
)
from graph_engine import build_synthetic_graph, prepare_graph


@pytest.fixture(scope="module")
def enriched_graph():
    raw = build_synthetic_graph(
        "Al Majaz, Sharjah, United Arab Emirates",
        DEFAULT_CENTER,
        1600,
        grid_size=10,
    )
    bundle = prepare_graph(
        raw,
        "Al Majaz, Sharjah, United Arab Emirates",
        DEFAULT_CENTER,
        use_elevation_api=False,
    )
    return bundle.graph


def test_classification_thresholds():
    assert classify_depth(0.0) == "dry"
    assert classify_depth(4.99) == "dry"
    assert classify_depth(5.0) == "caution"
    assert classify_depth(20.0) == "caution"
    assert classify_depth(20.01) == "flooded"
    assert classify_depth(90.0) == "flooded"


def test_dry_scenario_has_no_water(enriched_graph):
    result = simulate_flood(enriched_graph, rainfall_mm_hr=0, duration_min=120)
    assert result.max_depth_cm == 0.0
    assert result.flooded_km == 0.0
    assert result.caution_km == 0.0
    assert result.passable_pct == 100.0
    assert result.risk_score == 0.0
    assert result.total_rain_mm == 0.0
    assert result.depression_count == 0


def test_extreme_scenario_floods_network(enriched_graph):
    result = simulate_flood(enriched_graph, rainfall_mm_hr=100, duration_min=240)
    assert result.total_rain_mm == 400.0
    assert result.max_depth_cm > 20.0
    assert result.flooded_km > 0.0
    assert result.passable_pct < 100.0
    assert result.risk_score > 50.0
    assert result.depression_count > 0
    assert len(result.hydrograph) == 19


def test_depths_are_assigned_to_both_directions(enriched_graph):
    result = simulate_flood(enriched_graph, rainfall_mm_hr=70, duration_min=90)
    physical = build_physical_edges(enriched_graph)
    assert physical
    assert len(physical) * 2 == enriched_graph.number_of_edges()
    for edge in physical:
        assert len(edge.edge_keys) == 2
        depths = [result.edge_depth_cm[key] for key in edge.edge_keys]
        assert depths[0] == depths[1]


def test_simulation_is_deterministic(enriched_graph):
    first = simulate_flood(enriched_graph, 65, 100)
    second = simulate_flood(enriched_graph, 65, 100)
    assert scenario_summary(first) == scenario_summary(second)
    assert first.edge_depth_cm == second.edge_depth_cm
    assert first.node_ponding_cm == second.node_ponding_cm


def test_more_rain_never_reduces_risk(enriched_graph):
    light = simulate_flood(enriched_graph, 20, 60)
    moderate = simulate_flood(enriched_graph, 55, 90)
    heavy = simulate_flood(enriched_graph, 100, 180)
    assert light.risk_score <= moderate.risk_score <= heavy.risk_score
    assert light.passable_pct >= moderate.passable_pct >= heavy.passable_pct
