import math
from typing import Dict, List, Set

from .config import ChunkData, Edge, Node
from .geometry import clamp, segments_intersect


def crosses_highway(
    nodes: List[Node],
    a: int,
    b: int,
    highway_edges: List[Edge],
    allowed_highway_nodes: Set[int],
) -> bool:
    a_point, b_point = nodes[a], nodes[b]
    for h1, h2 in highway_edges:
        if a in (h1, h2) or b in (h1, h2):
            continue
        if segments_intersect(a_point, b_point, nodes[h1], nodes[h2]):
            return True
    if a in allowed_highway_nodes or b in allowed_highway_nodes:
        return False
    for h1, h2 in highway_edges:
        if segments_intersect(a_point, b_point, nodes[h1], nodes[h2]):
            return True
    return False


def local_components(local_edges: List[Edge]) -> List[Set[int]]:
    adjacency: Dict[int, Set[int]] = {}
    for a, b in local_edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    comps: List[Set[int]] = []
    visited: Set[int] = set()
    for start in adjacency:
        if start in visited:
            continue
        stack = [start]
        comp: Set[int] = set()
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp.add(cur)
            for nxt in adjacency.get(cur, set()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        comps.append(comp)
    return comps


def point_segment_distance(point: Node, a: Node, b: Node) -> float:
    ax, ay = a
    bx, by = b
    px, py = point
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq < 1e-9:
        return math.dist(point, a)
    t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
    t = clamp(t, 0.0, 1.0)
    cx = ax + t * abx
    cy = ay + t * aby
    return math.dist(point, (cx, cy))


def _axis_gap(min_a: float, max_a: float, min_b: float, max_b: float) -> float:
    if max_a < min_b:
        return min_b - max_a
    if max_b < min_a:
        return min_a - max_b
    return 0.0


def segment_within_distance(a1: Node, a2: Node, b1: Node, b2: Node, threshold: float) -> bool:
    min_ax = min(a1[0], a2[0])
    max_ax = max(a1[0], a2[0])
    min_ay = min(a1[1], a2[1])
    max_ay = max(a1[1], a2[1])
    min_bx = min(b1[0], b2[0])
    max_bx = max(b1[0], b2[0])
    min_by = min(b1[1], b2[1])
    max_by = max(b1[1], b2[1])
    if _axis_gap(min_ax, max_ax, min_bx, max_bx) > threshold or _axis_gap(min_ay, max_ay, min_by, max_by) > threshold:
        return False
    if segments_intersect(a1, a2, b1, b2):
        return True
    return (
        point_segment_distance(a1, b1, b2) <= threshold
        or point_segment_distance(a2, b1, b2) <= threshold
        or point_segment_distance(b1, a1, a2) <= threshold
        or point_segment_distance(b2, a1, a2) <= threshold
    )


def segment_min_distance(a1: Node, a2: Node, b1: Node, b2: Node) -> float:
    if segments_intersect(a1, a2, b1, b2):
        return 0.0
    return min(
        point_segment_distance(a1, b1, b2),
        point_segment_distance(a2, b1, b2),
        point_segment_distance(b1, a1, a2),
        point_segment_distance(b2, a1, a2),
    )


def chunk_debug_stats(chunk_data: ChunkData) -> Dict[str, int]:
    nodes, highway_edges, local_edges, rail_edges, stations = chunk_data
    motorway = sum(1 for _a, _b, c in highway_edges if c == "motorway" or c == "motorway_bridge")
    arterial = sum(1 for _a, _b, c in highway_edges if c == "arterial" or c == "arterial_bridge")
    collector = sum(1 for _a, _b, c in local_edges if c == "collector" or c == "collector_bridge")
    residential = sum(1 for _a, _b, c in local_edges if c == "residential")
    bridges = sum(1 for _a, _b, c in highway_edges + local_edges if "bridge" in c)
    return {
        "nodes": len(nodes),
        "highway_edges": len(highway_edges),
        "local_edges": len(local_edges),
        "rail_edges": len(rail_edges),
        "stations": len(stations),
        "motorway": motorway,
        "arterial": arterial,
        "collector": collector,
        "residential": residential,
        "bridges": bridges,
    }
