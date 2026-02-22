from typing import Dict, List, Tuple

import pygame

from .config import BUTTON_BG, BUTTON_HOVER, CHUNK_SIZE, HEIGHT, UI_HEIGHT, WHITE, WIDTH, ChunkData
from .geometry import clamp, world_to_screen

HIGHWAY_CASING = (170, 122, 57)
HIGHWAY_FILL = (247, 205, 124)
HIGHWAY_CENTER = (255, 232, 166)
LOCAL_CASING = (99, 112, 128)
LOCAL_FILL = (236, 239, 244)


def road_widths(zoom: float) -> Tuple[int, int, int, int, int]:
    highway_core = max(2, int(2.4 * zoom))
    highway_outer = max(highway_core + 2, int(4.2 * zoom))
    highway_center = max(1, int(highway_core * 0.45))
    local_core = max(1, int(1.4 * zoom))
    local_outer = max(local_core + 1, int(2.6 * zoom))
    return highway_outer, highway_core, highway_center, local_outer, local_core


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


def should_draw_local_edge(nodes: List[Tuple[float, float]], a: int, b: int, zoom: float) -> bool:
    if zoom >= 0.65:
        return True
    x1, y1 = nodes[a]
    x2, y2 = nodes[b]
    screen_len = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 * zoom
    if zoom < 0.3:
        return screen_len >= 2.0
    if zoom < 0.45:
        return screen_len >= 1.4
    return screen_len >= 1.0


def build_chunk_surface(chunk_data: ChunkData, coord: Tuple[int, int], zoom: float) -> Tuple[pygame.Surface, int]:
    nodes, highway_edges, local_edges = chunk_data
    chunk_x = coord[0] * CHUNK_SIZE
    chunk_y = coord[1] * CHUNK_SIZE
    pad = max(6, int(16 * zoom))
    surf_w = max(1, int(CHUNK_SIZE * zoom)) + 2 * pad
    surf_h = max(1, int(CHUNK_SIZE * zoom)) + 2 * pad
    chunk_surface = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)
    highway_outer, highway_core, highway_center, local_outer, local_core = road_widths(zoom)

    for a, b in local_edges:
        if not should_draw_local_edge(nodes, a, b, zoom):
            continue
        x1, y1 = nodes[a]
        x2, y2 = nodes[b]
        sx1 = (x1 - chunk_x) * zoom + pad
        sy1 = (y1 - chunk_y) * zoom + pad
        sx2 = (x2 - chunk_x) * zoom + pad
        sy2 = (y2 - chunk_y) * zoom + pad
        draw_road_segment(
            chunk_surface,
            (sx1, sy1),
            (sx2, sy2),
            LOCAL_CASING,
            local_outer,
            LOCAL_FILL,
            local_core,
            anti_alias_thin=True,
        )

    for a, b in highway_edges:
        x1, y1 = nodes[a]
        x2, y2 = nodes[b]
        sx1 = (x1 - chunk_x) * zoom + pad
        sy1 = (y1 - chunk_y) * zoom + pad
        sx2 = (x2 - chunk_x) * zoom + pad
        sy2 = (y2 - chunk_y) * zoom + pad
        draw_road_segment(
            chunk_surface,
            (sx1, sy1),
            (sx2, sy2),
            HIGHWAY_CASING,
            highway_outer,
            HIGHWAY_FILL,
            highway_core,
            HIGHWAY_CENTER,
            highway_center,
        )

    return chunk_surface, pad


def draw_chunk_lines(
    target: pygame.Surface,
    chunk_data: ChunkData,
    coord: Tuple[int, int],
    zoom: float,
    offset_x: float,
    offset_y: float,
) -> None:
    nodes, highway_edges, local_edges = chunk_data
    highway_outer, highway_core, highway_center, local_outer, local_core = road_widths(zoom)

    for a, b in local_edges:
        if not should_draw_local_edge(nodes, a, b, zoom):
            continue
        x1, y1 = nodes[a]
        x2, y2 = nodes[b]
        sx1, sy1 = world_to_screen(x1, y1, zoom, offset_x, offset_y)
        sx2, sy2 = world_to_screen(x2, y2, zoom, offset_x, offset_y)
        draw_road_segment(
            target,
            (sx1, sy1),
            (sx2, sy2),
            LOCAL_CASING,
            local_outer,
            LOCAL_FILL,
            local_core,
            anti_alias_thin=True,
        )

    for a, b in highway_edges:
        x1, y1 = nodes[a]
        x2, y2 = nodes[b]
        sx1, sy1 = world_to_screen(x1, y1, zoom, offset_x, offset_y)
        sx2, sy2 = world_to_screen(x2, y2, zoom, offset_x, offset_y)
        draw_road_segment(
            target,
            (sx1, sy1),
            (sx2, sy2),
            HIGHWAY_CASING,
            highway_outer,
            HIGHWAY_FILL,
            highway_core,
            HIGHWAY_CENTER,
            highway_center,
        )


def draw_graph(
    screen: pygame.Surface,
    chunk_cache: Dict[Tuple[int, int], ChunkData],
    chunk_surface_cache: Dict[Tuple[int, int, int], Tuple[pygame.Surface, int]],
    visible_chunks: List[Tuple[int, int]],
    current_zoom_bucket: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
    allow_uncached_fallback: bool = True,
) -> None:
    for coord in visible_chunks:
        if coord not in chunk_cache:
            continue
        cache_key = (coord[0], coord[1], current_zoom_bucket)
        if cache_key not in chunk_surface_cache:
            if allow_uncached_fallback:
                draw_chunk_lines(screen, chunk_cache[coord], coord, zoom, offset_x, offset_y)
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
    value: int,
    is_dragging: bool,
) -> pygame.Rect:
    pygame.draw.line(screen, WHITE, (rect.left, rect.centery), (rect.right, rect.centery), 2)
    handle_x = slider_value_to_x(rect, value)
    handle = pygame.Rect(0, 0, 14, 24)
    handle.center = (handle_x, rect.centery)
    pygame.draw.rect(screen, BUTTON_HOVER if is_dragging else BUTTON_BG, handle, border_radius=6)
    pygame.draw.rect(screen, WHITE, handle, width=2, border_radius=6)
    label = font.render(f"Circles:{value}%", True, WHITE)
    screen.blit(label, (rect.left, rect.top - 30))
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
