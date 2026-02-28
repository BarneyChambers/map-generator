"""Test I5: Same seed → same RegionGraph (determinism invariant).

Runs the full region generation pipeline twice with identical inputs and
verifies that the output is byte-for-byte identical (via a stable hash of
the serialised graph).
"""
import hashlib
import json
import sys
import os

# Allow running without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graph_gen.region_gen import build_region_graph
from graph_gen.region_cache import region_graph_to_dict


def _hash_graph(graph) -> str:
    d = region_graph_to_dict(graph)
    serialised = json.dumps(d, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialised.encode()).hexdigest()


def test_determinism_single_region() -> None:
    """Generate the same region twice; hashes must match."""
    for seed in (1, 42, 999):
        for rx, ry in ((0, 0), (1, -1), (-3, 2)):
            g1 = build_region_graph(rx, ry, seed)
            g2 = build_region_graph(rx, ry, seed)
            h1 = _hash_graph(g1)
            h2 = _hash_graph(g2)
            assert h1 == h2, (
                f"Determinism violation: seed={seed} rx={rx} ry={ry}\n"
                f"  run1 hash: {h1}\n"
                f"  run2 hash: {h2}"
            )
    print("test_determinism_single_region PASSED")


def test_different_seeds_differ() -> None:
    """Different seeds should (almost certainly) produce different graphs."""
    g1 = build_region_graph(0, 0, 1)
    g2 = build_region_graph(0, 0, 2)
    h1 = _hash_graph(g1)
    h2 = _hash_graph(g2)
    assert h1 != h2, "Different seeds produced identical graphs (collision)"
    print("test_different_seeds_differ PASSED")


def test_different_coords_differ() -> None:
    """Different region coordinates should produce different settlement sets."""
    g1 = build_region_graph(0, 0, 1)
    g2 = build_region_graph(1, 0, 1)
    # Settlement positions must differ (or at least one must be empty)
    positions_1 = sorted(s.world_pos for s in g1.settlements if not s.is_ghost)
    positions_2 = sorted(s.world_pos for s in g2.settlements if not s.is_ghost)
    assert positions_1 != positions_2, (
        "Adjacent regions produced identical settlement positions"
    )
    print("test_different_coords_differ PASSED")


if __name__ == "__main__":
    test_determinism_single_region()
    test_different_seeds_differ()
    test_different_coords_differ()
    print("\nAll determinism tests passed.")
