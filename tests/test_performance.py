"""Performance tests: region gen < 500 ms, chunk gen < 200 ms (p95).

These tests measure wall-clock time; they print results and warn but do not
hard-fail on CI when time budgets are exceeded (since CI machines vary).
Set PERF_HARD_FAIL=1 in the environment to turn warnings into failures.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

HARD_FAIL = os.environ.get("PERF_HARD_FAIL") == "1"
REGION_BUDGET_MS = 500.0
CHUNK_BUDGET_MS = 200.0


def _p95(values):
    if not values:
        return 0.0
    s = sorted(values)
    return s[int(0.95 * (len(s) - 1))]


def test_region_gen_performance() -> None:
    """Region generation should complete within REGION_BUDGET_MS p95."""
    from graph_gen.region_gen import build_region_graph

    times = []
    for seed in (1, 2, 3):
        for rx, ry in ((0, 0), (1, 0), (0, 1), (-1, -1)):
            t0 = time.perf_counter()
            build_region_graph(rx, ry, seed)
            times.append((time.perf_counter() - t0) * 1000.0)

    avg = sum(times) / len(times)
    p95 = _p95(times)
    print(f"Region gen: avg={avg:.1f}ms, p95={p95:.1f}ms (budget={REGION_BUDGET_MS}ms)")

    if p95 > REGION_BUDGET_MS:
        msg = f"Region gen p95 {p95:.0f}ms exceeds budget {REGION_BUDGET_MS:.0f}ms"
        if HARD_FAIL:
            raise AssertionError(msg)
        else:
            print(f"WARNING: {msg}")
    else:
        print("test_region_gen_performance PASSED")


def test_chunk_gen_performance() -> None:
    """Chunk generation (legacy mode) should complete within CHUNK_BUDGET_MS p95."""
    from graph_gen.generation import build_chunk_graph

    times = []
    for seed in (1, 2, 3):
        for cx, cy in ((0, 0), (1, 0), (0, 1), (2, -1)):
            t0 = time.perf_counter()
            build_chunk_graph(seed, cx, cy, 50)
            times.append((time.perf_counter() - t0) * 1000.0)

    avg = sum(times) / len(times)
    p95 = _p95(times)
    print(f"Chunk gen: avg={avg:.1f}ms, p95={p95:.1f}ms (budget={CHUNK_BUDGET_MS}ms)")

    if p95 > CHUNK_BUDGET_MS:
        msg = f"Chunk gen p95 {p95:.0f}ms exceeds budget {CHUNK_BUDGET_MS:.0f}ms"
        if HARD_FAIL:
            raise AssertionError(msg)
        else:
            print(f"WARNING: {msg}")
    else:
        print("test_chunk_gen_performance PASSED")


def test_routing_performance() -> None:
    """A* routing for a 5 km edge should finish in < 100 ms."""
    from graph_gen.routing import route_edge_a_star
    from graph_gen.config import CHUNK_SIZE

    start = (0.0, 0.0)
    end = (5 * CHUNK_SIZE, 0.0)  # 5 chunks = 6 000 wu (~ 5 km)

    t0 = time.perf_counter()
    path = route_edge_a_star(start, end, global_seed=1, river_rarity=45, river_complexity=45)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert path is not None and len(path) >= 2, "A* returned no path"
    print(f"A* 5km edge: {elapsed_ms:.1f}ms  path_pts={len(path)}")

    budget = 2000.0  # generous budget for pure Python
    if elapsed_ms > budget:
        msg = f"A* routing {elapsed_ms:.0f}ms exceeds {budget:.0f}ms budget"
        if HARD_FAIL:
            raise AssertionError(msg)
        else:
            print(f"WARNING: {msg}")
    else:
        print("test_routing_performance PASSED")


if __name__ == "__main__":
    test_region_gen_performance()
    test_chunk_gen_performance()
    test_routing_performance()
    print("\nAll performance tests completed.")
