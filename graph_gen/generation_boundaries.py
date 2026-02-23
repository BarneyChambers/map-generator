import math
import random
from typing import List

from .config import CHUNK_SIZE, DistrictProfile, Node
from .geometry import clamp, stable_mix


def boundary_anchors(global_seed: int, axis: str, line_index: int, orth_index: int) -> List[float]:
    axis_flag = 1 if axis == "v" else 2
    rng = random.Random(stable_mix(global_seed, axis_flag, line_index, orth_index))
    count = rng.randint(2, 4)
    values = [rng.uniform(0.1, 0.9) for _ in range(count)]
    values.sort()
    return values


def rail_boundary_anchors(global_seed: int, axis: str, line_index: int, orth_index: int) -> List[float]:
    axis_flag = 21 if axis == "v" else 22
    rng = random.Random(stable_mix(global_seed, 1400, axis_flag, line_index, orth_index))
    count = rng.randint(1, 2)
    values = [rng.uniform(0.14, 0.86) for _ in range(count)]
    values.sort()
    return values


def get_chunk_boundary_points(global_seed: int, cx: int, cy: int) -> List[Node]:
    x0 = cx * CHUNK_SIZE
    y0 = cy * CHUNK_SIZE
    x1 = x0 + CHUNK_SIZE
    y1 = y0 + CHUNK_SIZE
    points: List[Node] = []
    for t in boundary_anchors(global_seed, "v", cx, cy):
        points.append((x0, y0 + t * CHUNK_SIZE))
    for t in boundary_anchors(global_seed, "v", cx + 1, cy):
        points.append((x1, y0 + t * CHUNK_SIZE))
    for t in boundary_anchors(global_seed, "h", cy, cx):
        points.append((x0 + t * CHUNK_SIZE, y0))
    for t in boundary_anchors(global_seed, "h", cy + 1, cx):
        points.append((x0 + t * CHUNK_SIZE, y1))
    return points


def local_boundary_anchors(global_seed: int, axis: str, line_index: int, orth_index: int) -> List[float]:
    axis_flag = 11 if axis == "v" else 12
    rng = random.Random(stable_mix(global_seed, 700, axis_flag, line_index, orth_index))
    count = rng.randint(8, 14)
    values = [rng.uniform(0.05, 0.95) for _ in range(count)]
    values.sort()
    return values


def get_local_boundary_points(global_seed: int, cx: int, cy: int) -> List[Node]:
    x0 = cx * CHUNK_SIZE
    y0 = cy * CHUNK_SIZE
    x1 = x0 + CHUNK_SIZE
    y1 = y0 + CHUNK_SIZE
    points: List[Node] = []
    for t in local_boundary_anchors(global_seed, "v", cx, cy):
        points.append((x0, y0 + t * CHUNK_SIZE))
    for t in local_boundary_anchors(global_seed, "v", cx + 1, cy):
        points.append((x1, y0 + t * CHUNK_SIZE))
    for t in local_boundary_anchors(global_seed, "h", cy, cx):
        points.append((x0 + t * CHUNK_SIZE, y0))
    for t in local_boundary_anchors(global_seed, "h", cy + 1, cx):
        points.append((x0 + t * CHUNK_SIZE, y1))
    return points


def sample_district_profile(global_seed: int, cx: int, cy: int) -> DistrictProfile:
    macro_rng = random.Random(stable_mix(global_seed, 610, cx // 3, cy // 3))
    local_rng = random.Random(stable_mix(global_seed, 611, cx, cy))
    grid_weight = clamp(0.2 + 0.6 * macro_rng.random() + local_rng.uniform(-0.15, 0.15), 0.1, 0.9)
    spacing = 18.0 + (1.0 - grid_weight) * 12.0 + local_rng.uniform(-2.0, 2.0)
    organic_curvature = 0.25 + (1.0 - grid_weight) * 0.55
    return grid_weight, spacing, organic_curvature


def city_center(global_seed: int) -> Node:
    center_x = float((stable_mix(global_seed, 1201) % 24001) - 12000)
    center_y = float((stable_mix(global_seed, 1202) % 24001) - 12000)
    return center_x, center_y


def sample_city_centrality(global_seed: int, x: float, y: float) -> float:
    cx, cy = city_center(global_seed)
    d = math.dist((x, y), (cx, cy))
    return clamp(math.exp(-d / 12000.0), 0.0, 1.0)
