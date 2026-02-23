import math
from typing import Dict, List, Tuple

import pygame

from .config import (
    BUTTON_BG,
    BUTTON_HOVER,
    CHUNK_SIZE,
    HEIGHT,
    UI_HEIGHT,
    WHITE,
    WIDTH,
    ChunkData,
    RailClass,
    RoadClass,
)
from .generation import get_water_features, water_channel_width_at_progress
from .geometry import clamp, world_to_screen

# Class-aware visual style for Sprint 2 hierarchy rendering.
ROAD_COLORS: Dict[RoadClass, Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int] | None]] = {
    "motorway": ((170, 122, 57), (247, 205, 124), (255, 232, 166)),
    "motorway_bridge": ((128, 102, 68), (250, 226, 186), (255, 245, 220)),
    "arterial": ((86, 98, 116), (182, 197, 219), None),
    "arterial_bridge": ((76, 90, 110), (206, 226, 246), (236, 248, 255)),
    "collector": ((98, 108, 124), (205, 214, 226), None),
    "collector_bridge": ((88, 101, 118), (214, 234, 248), None),
    "residential": ((90, 98, 112), (176, 184, 196), None),
}
RAIL_COLORS: Dict[RailClass, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "regional_rail": ((175, 16, 128), (255, 66, 214)),
    "commuter_rail": ((148, 28, 120), (255, 108, 228)),
}


def class_widths(road_class: RoadClass, zoom: float) -> Tuple[int, int, int]:
    if road_class == "motorway":
        core = max(2, int(2.4 * zoom))
        outer = max(core + 2, int(4.2 * zoom))
        center = max(1, int(core * 0.45))
        return outer, core, center
    if road_class == "motorway_bridge":
        core = max(2, int(2.65 * zoom))
        outer = max(core + 2, int(4.6 * zoom))
        center = max(1, int(core * 0.36))
        return outer, core, center
    if road_class == "arterial":
        core = max(2, int(1.9 * zoom))
        outer = max(core + 1, int(3.1 * zoom))
        center = 0
        return outer, core, center
    if road_class == "arterial_bridge":
        core = max(2, int(2.05 * zoom))
        outer = max(core + 1, int(3.35 * zoom))
        center = max(1, int(core * 0.42))
        return outer, core, center
    if road_class in ("collector", "collector_bridge"):
        core = max(1, int(1.45 * zoom))
        outer = max(core + 1, int(2.55 * zoom))
        return outer, core, 0
    core = max(1, int(1.2 * zoom))
    outer = max(core + 1, int(2.2 * zoom))
    return outer, core, 0


def draw_road_segment(
    target: pygame.Surface,
    start: Tuple[float, float],
    end: Tuple[float, float],
    outer_color: Tuple[int, int, int],
    outer_width: int,
    core_color: Tuple[int, int, int],
    core_width: int,
    center_color: Tuple[int, int, int] | None = None,
    center_width: int = 0,
    anti_alias_thin: bool = False,
) -> None:
    if anti_alias_thin and outer_width <= 1:
        pygame.draw.aaline(target, outer_color, start, end)
    else:
        pygame.draw.line(target, outer_color, start, end, outer_width)
    if anti_alias_thin and core_width <= 1:
        pygame.draw.aaline(target, core_color, start, end)
    else:
        pygame.draw.line(target, core_color, start, end, core_width)
    if center_color is not None and center_width > 0:
        if anti_alias_thin and center_width <= 1:
            pygame.draw.aaline(target, center_color, start, end)
        else:
            pygame.draw.line(target, center_color, start, end, center_width)


def segment_outside_view(sx1: float, sy1: float, sx2: float, sy2: float) -> bool:
    min_x = min(sx1, sx2)
    max_x = max(sx1, sx2)
    min_y = min(sy1, sy2)
    max_y = max(sy1, sy2)
    return max_x < 0 or min_x > WIDTH or max_y < UI_HEIGHT or min_y > HEIGHT


def should_draw_local_edge(nodes: List[Tuple[float, float]], a: int, b: int, zoom: float, road_class: RoadClass) -> bool:
    if road_class in ("collector_bridge",):
        if zoom >= 0.42:
            return True
    if road_class in ("collector", "collector_bridge"):
        if zoom >= 0.52:
            return True
    else:
        if zoom >= 0.72:
            return True
    x1, y1 = nodes[a]
    x2, y2 = nodes[b]
    screen_len = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 * zoom
    if road_class in ("collector", "collector_bridge"):
        if zoom < 0.3:
            return screen_len >= 1.5
        if zoom < 0.45:
            return screen_len >= 1.15
        return screen_len >= 0.9
    if zoom < 0.3:
        return screen_len >= 3.1
    if zoom < 0.45:
        return screen_len >= 2.3
    if zoom < 0.6:
        return screen_len >= 1.5
    return screen_len >= 1.15


def should_draw_highway_edge(nodes: List[Tuple[float, float]], a: int, b: int, zoom: float, road_class: RoadClass) -> bool:
    if road_class in ("motorway_bridge", "arterial_bridge"):
        if zoom >= 0.12:
            return True
    else:
        if zoom >= 0.16:
            return True
    x1, y1 = nodes[a]
    x2, y2 = nodes[b]
    screen_len = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 * zoom
    if road_class in ("motorway", "motorway_bridge"):
        return screen_len >= (2.0 if zoom < 0.14 else 1.2)
    return screen_len >= (2.4 if zoom < 0.14 else 1.5)


def should_draw_rail_edge(nodes: List[Tuple[float, float]], a: int, b: int, zoom: float, rail_class: RailClass) -> bool:
    if rail_class == "regional_rail":
        return zoom >= 0.12
    x1, y1 = nodes[a]
    x2, y2 = nodes[b]
    screen_len = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 * zoom
    if zoom < 0.22:
        return screen_len >= 4.0
    if zoom < 0.34:
        return screen_len >= 2.6
    return zoom >= 0.18


def _road_class_visible(road_class: RoadClass, visibility: Dict[str, bool]) -> bool:
    if road_class in ("motorway", "motorway_bridge"):
        return visibility.get("highways", True)
    if road_class in ("arterial", "collector", "arterial_bridge", "collector_bridge"):
        return visibility.get("big_roads", True)
    return visibility.get("small_roads", True)


def draw_land_overlay(
    screen: pygame.Surface,
    global_seed: int,
    river_rarity: int,
    river_complexity: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
    draw_rivers: bool = True,
) -> None:
    if not draw_rivers:
        return
    overlay = pygame.Surface((WIDTH, HEIGHT - UI_HEIGHT), pygame.SRCALPHA)
    channels = get_water_features(global_seed, river_rarity, river_complexity)
    point_step = 1
    if zoom < 0.55:
        point_step = 2
    if zoom < 0.36:
        point_step = 3
    if zoom < 0.24:
        point_step = 4
    for ch_idx, (points, half_w, kind) in enumerate(channels):
        if len(points) < 2:
            continue
        step = point_step + (1 if (kind == 2 and zoom < 0.5) else 0)
        sampled = points[::step]
        if sampled[-1] != points[-1]:
            sampled.append(points[-1])
        if len(sampled) < 2:
            continue
        screen_points: List[Tuple[float, float]] = []
        min_x = float("inf")
        max_x = float("-inf")
        min_y = float("inf")
        max_y = float("-inf")
        for xw, yw in sampled:
            sx = xw * zoom + offset_x
            sy = yw * zoom + offset_y - UI_HEIGHT
            screen_points.append((sx, sy))
            if sx < min_x:
                min_x = sx
            if sx > max_x:
                max_x = sx
            if sy < min_y:
                min_y = sy
            if sy > max_y:
                max_y = sy
        if max_x < -40 or min_x > WIDTH + 40 or max_y < -40 or min_y > (HEIGHT - UI_HEIGHT) + 40:
            continue

        alpha_outer = 106 if kind == 0 else (88 if kind == 1 else 74)
        alpha_inner = 86 if kind == 0 else (70 if kind == 1 else 58)
        base_mul = 1.0 if kind == 0 else (0.72 if kind == 1 else 0.52)
        seg_count = len(screen_points) - 1
        for i in range(seg_count):
            tmid = (i + 0.5) / max(1, seg_count)
            local_half_w = water_channel_width_at_progress(
                global_seed,
                river_complexity,
                ch_idx,
                kind,
                tmid,
                half_w,
            )
            width_outer = max(2, int(local_half_w * zoom * 2.0 * base_mul))
            width_inner = max(1, int(width_outer * 0.56))
            p1 = screen_points[i]
            p2 = screen_points[i + 1]
            if (
                max(p1[0], p2[0]) < -24
                or min(p1[0], p2[0]) > WIDTH + 24
                or max(p1[1], p2[1]) < -24
                or min(p1[1], p2[1]) > (HEIGHT - UI_HEIGHT) + 24
            ):
                continue
            pygame.draw.line(overlay, (72, 122, 178, alpha_outer), p1, p2, width_outer)
            pygame.draw.line(overlay, (118, 170, 220, alpha_inner), p1, p2, width_inner)
    screen.blit(overlay, (0, UI_HEIGHT))


def draw_classed_edge(
    target: pygame.Surface,
    start: Tuple[float, float],
    end: Tuple[float, float],
    road_class: RoadClass,
    zoom: float,
    anti_alias_thin: bool = False,
) -> None:
    casing, fill, center = ROAD_COLORS[road_class]
    outer, core, center_width = class_widths(road_class, zoom)
    draw_road_segment(
        target,
        start,
        end,
        casing,
        outer,
        fill,
        core,
        center,
        center_width,
        anti_alias_thin=anti_alias_thin,
    )


def build_chunk_surface(
    chunk_data: ChunkData,
    coord: Tuple[int, int],
    zoom: float,
    visibility: Dict[str, bool] | None = None,
) -> Tuple[pygame.Surface, int]:
    if visibility is None:
        visibility = {
            "railroad": True,
            "highways": True,
            "big_roads": True,
            "small_roads": True,
        }
    nodes, highway_edges, local_edges, rail_edges, stations = chunk_data
    chunk_x = coord[0] * CHUNK_SIZE
    chunk_y = coord[1] * CHUNK_SIZE
    pad = max(6, int(16 * zoom))
    surf_w = max(1, int(CHUNK_SIZE * zoom)) + 2 * pad
    surf_h = max(1, int(CHUNK_SIZE * zoom)) + 2 * pad
    chunk_surface = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)

    for a, b, road_class in local_edges:
        if not _road_class_visible(road_class, visibility):
            continue
        if not should_draw_local_edge(nodes, a, b, zoom, road_class):
            continue
        x1, y1 = nodes[a]
        x2, y2 = nodes[b]
        sx1 = (x1 - chunk_x) * zoom + pad
        sy1 = (y1 - chunk_y) * zoom + pad
        sx2 = (x2 - chunk_x) * zoom + pad
        sy2 = (y2 - chunk_y) * zoom + pad
        draw_classed_edge(chunk_surface, (sx1, sy1), (sx2, sy2), road_class, zoom, anti_alias_thin=True)

    for a, b, road_class in highway_edges:
        if not _road_class_visible(road_class, visibility):
            continue
        if not should_draw_highway_edge(nodes, a, b, zoom, road_class):
            continue
        x1, y1 = nodes[a]
        x2, y2 = nodes[b]
        sx1 = (x1 - chunk_x) * zoom + pad
        sy1 = (y1 - chunk_y) * zoom + pad
        sx2 = (x2 - chunk_x) * zoom + pad
        sy2 = (y2 - chunk_y) * zoom + pad
        draw_classed_edge(chunk_surface, (sx1, sy1), (sx2, sy2), road_class, zoom, anti_alias_thin=False)

    if visibility.get("railroad", True):
        for a, b, rail_class in rail_edges:
            if not should_draw_rail_edge(nodes, a, b, zoom, rail_class):
                continue
            x1, y1 = nodes[a]
            x2, y2 = nodes[b]
            sx1 = (x1 - chunk_x) * zoom + pad
            sy1 = (y1 - chunk_y) * zoom + pad
            sx2 = (x2 - chunk_x) * zoom + pad
            sy2 = (y2 - chunk_y) * zoom + pad
            casing, fill = RAIL_COLORS[rail_class]
            outer = max(2, int((3.6 if rail_class == "regional_rail" else 2.8) * zoom))
            inner = max(1, int(outer * 0.66))
            pygame.draw.line(chunk_surface, casing, (sx1, sy1), (sx2, sy2), outer)
            pygame.draw.line(chunk_surface, fill, (sx1, sy1), (sx2, sy2), inner)

        for node_idx, tier, _station_id in stations:
            if tier == "local_stop" and zoom < 0.3:
                continue
            x, y = nodes[node_idx]
            sx = int((x - chunk_x) * zoom + pad)
            sy = int((y - chunk_y) * zoom + pad)
            r_outer = max(2, int((3.8 if tier == "regional_hub" else 2.9) * zoom))
            r_inner = max(1, int(r_outer * 0.55))
            pygame.draw.circle(chunk_surface, (176, 22, 134), (sx, sy), r_outer)
            pygame.draw.circle(chunk_surface, (255, 186, 236), (sx, sy), r_inner)

    return chunk_surface, pad


def draw_chunk_lines(
    target: pygame.Surface,
    chunk_data: ChunkData,
    coord: Tuple[int, int],
    zoom: float,
    offset_x: float,
    offset_y: float,
    visibility: Dict[str, bool] | None = None,
) -> None:
    if visibility is None:
        visibility = {
            "railroad": True,
            "highways": True,
            "big_roads": True,
            "small_roads": True,
        }
    nodes, highway_edges, local_edges, rail_edges, stations = chunk_data

    for a, b, road_class in local_edges:
        if not _road_class_visible(road_class, visibility):
            continue
        if not should_draw_local_edge(nodes, a, b, zoom, road_class):
            continue
        x1, y1 = nodes[a]
        x2, y2 = nodes[b]
        sx1, sy1 = world_to_screen(x1, y1, zoom, offset_x, offset_y)
        sx2, sy2 = world_to_screen(x2, y2, zoom, offset_x, offset_y)
        draw_classed_edge(target, (sx1, sy1), (sx2, sy2), road_class, zoom, anti_alias_thin=True)

    for a, b, road_class in highway_edges:
        if not _road_class_visible(road_class, visibility):
            continue
        if not should_draw_highway_edge(nodes, a, b, zoom, road_class):
            continue
        x1, y1 = nodes[a]
        x2, y2 = nodes[b]
        sx1, sy1 = world_to_screen(x1, y1, zoom, offset_x, offset_y)
        sx2, sy2 = world_to_screen(x2, y2, zoom, offset_x, offset_y)
        draw_classed_edge(target, (sx1, sy1), (sx2, sy2), road_class, zoom, anti_alias_thin=False)

    if visibility.get("railroad", True):
        for a, b, rail_class in rail_edges:
            if not should_draw_rail_edge(nodes, a, b, zoom, rail_class):
                continue
            x1, y1 = nodes[a]
            x2, y2 = nodes[b]
            sx1, sy1 = world_to_screen(x1, y1, zoom, offset_x, offset_y)
            sx2, sy2 = world_to_screen(x2, y2, zoom, offset_x, offset_y)
            casing, fill = RAIL_COLORS[rail_class]
            outer = max(2, int((3.6 if rail_class == "regional_rail" else 2.8) * zoom))
            inner = max(1, int(outer * 0.66))
            pygame.draw.line(target, casing, (sx1, sy1), (sx2, sy2), outer)
            pygame.draw.line(target, fill, (sx1, sy1), (sx2, sy2), inner)

        for node_idx, tier, _station_id in stations:
            if tier == "local_stop" and zoom < 0.3:
                continue
            x, y = nodes[node_idx]
            sx, sy = world_to_screen(x, y, zoom, offset_x, offset_y)
            r_outer = max(2, int((3.8 if tier == "regional_hub" else 2.9) * zoom))
            r_inner = max(1, int(r_outer * 0.55))
            pygame.draw.circle(target, (176, 22, 134), (int(sx), int(sy)), r_outer)
            pygame.draw.circle(target, (255, 186, 236), (int(sx), int(sy)), r_inner)


def draw_graph(
    screen: pygame.Surface,
    chunk_cache: Dict[Tuple[int, int], ChunkData],
    chunk_surface_cache: Dict[Tuple[int, int, int], Tuple[pygame.Surface, int]],
    visible_chunks: List[Tuple[int, int]],
    current_zoom_bucket: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
    visibility: Dict[str, bool] | None = None,
    allow_uncached_fallback: bool = True,
) -> None:
    for coord in visible_chunks:
        if coord not in chunk_cache:
            continue
        cache_key = (coord[0], coord[1], current_zoom_bucket)
        if cache_key not in chunk_surface_cache:
            if allow_uncached_fallback:
                draw_chunk_lines(screen, chunk_cache[coord], coord, zoom, offset_x, offset_y, visibility=visibility)
            continue
        cached_surface, pad = chunk_surface_cache[cache_key]
        top_left_x = coord[0] * CHUNK_SIZE
        top_left_y = coord[1] * CHUNK_SIZE
        draw_x, draw_y = world_to_screen(top_left_x, top_left_y, zoom, offset_x, offset_y)
        blit_x = int(draw_x - pad)
        blit_y = int(draw_y - pad)

        if (
            blit_x > WIDTH
            or blit_y > HEIGHT
            or (blit_x + cached_surface.get_width()) < 0
            or (blit_y + cached_surface.get_height()) < UI_HEIGHT
        ):
            continue
        screen.blit(cached_surface, (blit_x, blit_y))


def draw_button(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    is_hovered: bool,
    text: str,
) -> None:
    pygame.draw.rect(screen, BUTTON_HOVER if is_hovered else BUTTON_BG, rect, border_radius=8)
    pygame.draw.rect(screen, WHITE, rect, width=2, border_radius=8)
    label = font.render(text, True, WHITE)
    label_rect = label.get_rect(center=rect.center)
    screen.blit(label, label_rect)


def draw_input_box(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    text: str,
    is_active: bool,
) -> None:
    pygame.draw.rect(screen, BUTTON_BG, rect, border_radius=8)
    pygame.draw.rect(screen, WHITE, rect, width=2 if is_active else 1, border_radius=8)
    shown = text if text else "seed"
    label = font.render(shown, True, WHITE)
    screen.blit(label, (rect.x + 10, rect.y + 8))


def slider_x_to_value(rect: pygame.Rect, x: int) -> int:
    t = clamp((x - rect.left) / rect.width, 0.0, 1.0)
    return int(round(t * 100))


def slider_value_to_x(rect: pygame.Rect, value: int) -> int:
    t = clamp(value / 100.0, 0.0, 1.0)
    return int(rect.left + t * rect.width)


def draw_slider(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    label: str,
    value: int,
    is_dragging: bool,
) -> pygame.Rect:
    pygame.draw.line(screen, WHITE, (rect.left, rect.centery), (rect.right, rect.centery), 2)
    handle_x = slider_value_to_x(rect, value)
    handle = pygame.Rect(0, 0, 14, 24)
    handle.center = (handle_x, rect.centery)
    pygame.draw.rect(screen, BUTTON_HOVER if is_dragging else BUTTON_BG, handle, border_radius=6)
    pygame.draw.rect(screen, WHITE, handle, width=2, border_radius=6)
    label_surface = font.render(f"{label}:{value}%", True, WHITE)
    screen.blit(label_surface, (rect.left, rect.top - 30))
    return handle


def draw_translucent_panel(
    screen: pygame.Surface,
    rect: pygame.Rect,
    fill_rgba: Tuple[int, int, int, int] = (120, 120, 120, 110),
) -> None:
    panel = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    pygame.draw.rect(panel, fill_rgba, panel.get_rect(), border_radius=10)
    screen.blit(panel, rect.topleft)
    pygame.draw.rect(screen, WHITE, rect, width=1, border_radius=10)
