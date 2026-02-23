import math
from typing import Dict, List, Tuple

from .config import CHUNK_SIZE, MAX_CHUNK_RADIUS, UI_HEIGHT, VISIBLE_PAD, ChunkData
from .geometry import chunk_coords_for_world, screen_to_world


def visible_world_rect(
    width: int,
    height: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
) -> Tuple[float, float, float, float]:
    left, top = screen_to_world(0, UI_HEIGHT, zoom, offset_x, offset_y)
    right, bottom = screen_to_world(width, height, zoom, offset_x, offset_y)
    return min(left, right), min(top, bottom), max(left, right), max(top, bottom)


def get_visible_chunks(
    width: int,
    height: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
) -> List[Tuple[int, int]]:
    min_x, min_y, max_x, max_y = visible_world_rect(width, height, zoom, offset_x, offset_y)
    min_cx = math.floor(min_x / CHUNK_SIZE) - VISIBLE_PAD
    max_cx = math.floor(max_x / CHUNK_SIZE) + VISIBLE_PAD
    min_cy = math.floor(min_y / CHUNK_SIZE) - VISIBLE_PAD
    max_cy = math.floor(max_y / CHUNK_SIZE) + VISIBLE_PAD
    return [(cx, cy) for cx in range(min_cx, max_cx + 1) for cy in range(min_cy, max_cy + 1)]


def ensure_visible_chunks(
    chunk_cache: Dict[Tuple[int, int], ChunkData],
    global_seed: int,
    circle_level: int,
    local_density: int,
    motorway_strength: int,
    constraint_strength: int,
    river_rarity: int,
    river_complexity: int,
    rail_strength: int,
    station_density: int,
    width: int,
    height: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
    max_new_chunks: int = 2,
) -> List[Tuple[int, int]]:
    from .generation import build_chunk_graph

    visible_chunks = get_visible_chunks(width, height, zoom, offset_x, offset_y)
    center_world = screen_to_world(width * 0.5, (UI_HEIGHT + height) * 0.5, zoom, offset_x, offset_y)
    center_cx, center_cy = chunk_coords_for_world(center_world[0], center_world[1])
    missing = [coord for coord in visible_chunks if coord not in chunk_cache]
    missing.sort(key=lambda c: abs(c[0] - center_cx) + abs(c[1] - center_cy))
    budget = max(0, max_new_chunks)
    for coord in missing[:budget]:
        chunk_cache[coord] = build_chunk_graph(
            global_seed,
            coord[0],
            coord[1],
            circle_level,
            local_density,
            motorway_strength,
            constraint_strength,
            river_rarity,
            river_complexity,
            rail_strength,
            station_density,
        )
    return visible_chunks


def prune_far_chunks(
    chunk_cache: Dict[Tuple[int, int], ChunkData],
    width: int,
    height: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
) -> None:
    if not chunk_cache:
        return
    center_world = screen_to_world(width * 0.5, (height + UI_HEIGHT) * 0.5, zoom, offset_x, offset_y)
    ccx, ccy = chunk_coords_for_world(center_world[0], center_world[1])
    to_delete: List[Tuple[int, int]] = []
    for tx, ty in chunk_cache:
        if max(abs(tx - ccx), abs(ty - ccy)) > MAX_CHUNK_RADIUS:
            to_delete.append((tx, ty))
    for key in to_delete:
        del chunk_cache[key]
