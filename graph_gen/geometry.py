import math
from typing import Dict, List, Set, Tuple

from .config import CHUNK_SIZE, Edge, Node


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def stable_mix(*values: int) -> int:
    x = 0x9E3779B97F4A7C15
    for value in values:
        x ^= (value + 0x9E3779B97F4A7C15 + ((x << 6) & 0xFFFFFFFFFFFFFFFF) + (x >> 2))
        x &= 0xFFFFFFFFFFFFFFFF
    return x


def quantize_key(point: Node) -> Tuple[float, float]:
    return (round(point[0], 1), round(point[1], 1))


def ensure_node(nodes: List[Node], node_lookup: Dict[Tuple[float, float], int], point: Node) -> int:
    key = quantize_key(point)
    if key in node_lookup:
        return node_lookup[key]
    idx = len(nodes)
    nodes.append(point)
    node_lookup[key] = idx
    return idx


def add_edge(edges: List[Edge], edge_set: Set[Edge], a: int, b: int) -> bool:
    if a == b:
        return False
    key = (a, b) if a < b else (b, a)
    if key in edge_set:
        return False
    edge_set.add(key)
    edges.append(key)
    return True


def world_to_screen(x: float, y: float, zoom: float, offset_x: float, offset_y: float) -> Tuple[float, float]:
    return x * zoom + offset_x, y * zoom + offset_y


def screen_to_world(sx: float, sy: float, zoom: float, offset_x: float, offset_y: float) -> Tuple[float, float]:
    return (sx - offset_x) / zoom, (sy - offset_y) / zoom


def chunk_coords_for_world(x: float, y: float) -> Tuple[int, int]:
    return math.floor(x / CHUNK_SIZE), math.floor(y / CHUNK_SIZE)


def orientation(a: Node, b: Node, c: Node) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(a: Node, b: Node, p: Node) -> bool:
    return (
        min(a[0], b[0]) - 1e-6 <= p[0] <= max(a[0], b[0]) + 1e-6
        and min(a[1], b[1]) - 1e-6 <= p[1] <= max(a[1], b[1]) + 1e-6
    )


def segments_intersect(a1: Node, a2: Node, b1: Node, b2: Node) -> bool:
    o1 = orientation(a1, a2, b1)
    o2 = orientation(a1, a2, b2)
    o3 = orientation(b1, b2, a1)
    o4 = orientation(b1, b2, a2)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) < 1e-6 and on_segment(a1, a2, b1):
        return True
    if abs(o2) < 1e-6 and on_segment(a1, a2, b2):
        return True
    if abs(o3) < 1e-6 and on_segment(b1, b2, a1):
        return True
    if abs(o4) < 1e-6 and on_segment(b1, b2, a2):
        return True
    return False
