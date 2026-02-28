"""Tests for invariants I1, I2, I3 (water/bridge constraints).

I1  No polyline vertex inside water unless BRIDGE flag is set.
I2  Bridge perpendicularity error ≤ 0.26 rad (15°).
I3  No intersection node over water without BRIDGE flag.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graph_gen.region_gen import build_region_graph
from graph_gen.water_constraints import (
    validate_polyline_water,
    validate_no_nodes_in_water,
)

RIVER_RARITY = 70
RIVER_COMPLEXITY = 50


def test_i1_no_vertex_in_water(seeds=(1, 7, 42, 100, 999)) -> None:
    """I1: All polyline vertices must be on dry land unless BRIDGE-flagged."""
    violations = []
    for seed in seeds:
        for rx, ry in ((0, 0), (1, 0), (0, 1)):
            graph = build_region_graph(rx, ry, seed, RIVER_RARITY, RIVER_COMPLEXITY)
            for e in graph.edges:
                if not e.polyline:
                    continue
                ok = validate_polyline_water(
                    e.polyline, e.flags, seed, RIVER_RARITY, RIVER_COMPLEXITY
                )
                if not ok:
                    violations.append(
                        f"seed={seed} rx={rx} ry={ry} edge_id={e.id}"
                    )
    assert not violations, (
        f"I1 violations ({len(violations)} total):\n" + "\n".join(violations[:10])
    )
    print(f"test_i1_no_vertex_in_water PASSED (checked {len(seeds) * 3} regions)")


def test_i2_bridge_angle(seeds=(1, 7, 42)) -> None:
    """I2: All bridge crossings must be within 15° of perpendicular."""
    violations = []
    for seed in seeds:
        for rx, ry in ((0, 0), (1, 0)):
            graph = build_region_graph(rx, ry, seed, RIVER_RARITY, RIVER_COMPLEXITY)
            for e in graph.edges:
                for wc in e.water_crossings:
                    if wc.perpendicularity_error > 0.26:
                        violations.append(
                            f"seed={seed} edge_id={e.id} "
                            f"perp_error={wc.perpendicularity_error:.3f} rad"
                        )
    assert not violations, (
        f"I2 violations ({len(violations)}):\n" + "\n".join(violations[:10])
    )
    print(f"test_i2_bridge_angle PASSED")


def test_i3_no_junction_in_water(seeds=(1, 7, 42)) -> None:
    """I3: No road node inside water unless BRIDGE-flagged."""
    violations = []
    for seed in seeds:
        for rx, ry in ((0, 0), (1, 0)):
            graph = build_region_graph(rx, ry, seed, RIVER_RARITY, RIVER_COMPLEXITY)
            bad = validate_no_nodes_in_water(
                graph.nodes, seed, RIVER_RARITY, RIVER_COMPLEXITY
            )
            for idx in bad:
                violations.append(
                    f"seed={seed} rx={rx} ry={ry} node_idx={idx} "
                    f"pos={graph.nodes[idx].world_pos}"
                )
    assert not violations, (
        f"I3 violations ({len(violations)}):\n" + "\n".join(violations[:10])
    )
    print(f"test_i3_no_junction_in_water PASSED")


if __name__ == "__main__":
    test_i1_no_vertex_in_water()
    test_i2_bridge_angle()
    test_i3_no_junction_in_water()
    print("\nAll water invariant tests passed.")
