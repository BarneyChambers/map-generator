import os
import time
from typing import Dict, List, Optional, Tuple

import pygame

from .config import (
    BLACK,
    CHUNK_CONSUME_BUDGET_IDLE,
    CHUNK_CONSUME_BUDGET_MOVING,
    CHUNK_SUBMIT_BUDGET_IDLE,
    CHUNK_SUBMIT_BUDGET_PANNING,
    CHUNK_SUBMIT_BUDGET_SLIDING,
    FPS,
    HEIGHT,
    MAX_ZOOM,
    MIN_ZOOM,
    MAP_BG,
    POST_MOTION_BURST_FRAMES,
    POST_MOTION_CHUNK_BUDGET,
    POST_MOTION_SURFACE_BUDGET,
    SHOW_PERF_HUD,
    SURFACE_BUDGET_IDLE,
    SURFACE_BUDGET_PANNING,
    SURFACE_BUDGET_SLIDING,
    UI_HEIGHT,
    WIDTH,
    ChunkData,
)
from .generation import build_chunk_graph, chunk_debug_stats, get_last_stage_timings_ms, get_visible_chunks, prune_far_chunks
from .geometry import chunk_coords_for_world, clamp, screen_to_world
from .rendering import (
    build_chunk_surface,
    draw_button,
    draw_graph,
    draw_input_box,
    draw_land_overlay,
    draw_slider,
    draw_translucent_panel,
    slider_value_to_x,
    slider_x_to_value,
)
from .workers import ChunkWorkerPool


def _startup_log(message: str) -> None:
    if os.environ.get("GRAPH_GEN_STARTUP_LOG", "1") == "1":
        ts = time.strftime("%H:%M:%S")
        print(f"[graph-gen startup {ts}] {message}", flush=True)


def parse_seed(text: str, fallback: int) -> int:
    value = text.strip()
    if not value:
        return fallback
    try:
        return int(value)
    except ValueError:
        return fallback


def reset_world_view() -> Tuple[float, float, float]:
    zoom = 1.0
    offset_x = WIDTH * 0.5
    offset_y = (HEIGHT + UI_HEIGHT) * 0.5
    return zoom, offset_x, offset_y


def _p95_ms(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(0.95 * (len(ordered) - 1))
    return ordered[idx]


def _avg_chunk_stats(chunk_cache: Dict[Tuple[int, int], ChunkData], visible_chunks: List[Tuple[int, int]]) -> Dict[str, float]:
    stats_rows = [chunk_debug_stats(chunk_cache[coord]) for coord in visible_chunks if coord in chunk_cache]
    if not stats_rows:
        return {}
    keys = stats_rows[0].keys()
    count = float(len(stats_rows))
    return {key: sum(row[key] for row in stats_rows) / count for key in keys}


def main() -> None:
    _startup_log("main() entered")
    # Full pygame.init() can hang in some WSL environments (audio/input backends).
    # We only need display + font for this app.
    pygame.display.init()
    pygame.font.init()
    _startup_log("pygame display/font init complete")
    pygame.display.set_caption("Infinite Highway Graph Generator")
    _startup_log("creating display surface")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    _startup_log("display surface created")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 28)
    small_font = pygame.font.SysFont("Arial", 18)

    generate_rect = pygame.Rect(20, 20, 170, 40)
    input_rect = pygame.Rect(210, 20, 180, 40)
    apply_rect = pygame.Rect(405, 20, 120, 40)

    slider_panel_rect = pygame.Rect(16, UI_HEIGHT + 10, 300, 438)
    slider_rects: Dict[str, pygame.Rect] = {
        "circles": pygame.Rect(slider_panel_rect.x + 20, slider_panel_rect.y + 50, 250, 6),
        "density": pygame.Rect(slider_panel_rect.x + 20, slider_panel_rect.y + 100, 250, 6),
        "motorway": pygame.Rect(slider_panel_rect.x + 20, slider_panel_rect.y + 150, 250, 6),
        "constraint": pygame.Rect(slider_panel_rect.x + 20, slider_panel_rect.y + 200, 250, 6),
        "rivers": pygame.Rect(slider_panel_rect.x + 20, slider_panel_rect.y + 250, 250, 6),
        "river_complexity": pygame.Rect(slider_panel_rect.x + 20, slider_panel_rect.y + 300, 250, 6),
        "rail_strength": pygame.Rect(slider_panel_rect.x + 20, slider_panel_rect.y + 350, 250, 6),
        "station_density": pygame.Rect(slider_panel_rect.x + 20, slider_panel_rect.y + 400, 250, 6),
    }
    slider_labels = {
        "circles": "Circles",
        "density": "Density",
        "motorway": "Motorway",
        "constraint": "Constraint",
        "rivers": "Rivers",
        "river_complexity": "River Complexity",
        "rail_strength": "Rail Strength",
        "station_density": "Station Density",
    }

    current_seed = 1
    input_text = str(current_seed)
    input_active = False
    zoom, offset_x, offset_y = reset_world_view()
    is_panning = False
    pan_candidate = False
    pan_start = (0, 0)
    active_slider_key: Optional[str] = None
    last_mouse = (0, 0)

    slider_values: Dict[str, int] = {
        "circles": 35,
        "density": 100,
        "motorway": 100,
        "constraint": 100,
        "rivers": 45,
        "river_complexity": 45,
        "rail_strength": 60,
        "station_density": 55,
    }
    staged_slider_values = dict(slider_values)

    chunk_cache: Dict[Tuple[int, int], ChunkData] = {}
    chunk_surface_cache: Dict[Tuple[int, int, int], Tuple[pygame.Surface, int]] = {}
    current_surface_zoom_key = 0
    surface_zoom = zoom
    world_version = 0
    post_motion_burst = 0
    was_moving = False
    show_perf_hud = SHOW_PERF_HUD
    _startup_log("initializing worker pool")
    worker_pool = ChunkWorkerPool()
    _startup_log("worker pool initialized")

    gen_latencies_ms: List[float] = []
    perf_stats = {"submitted": 0, "completed": 0, "visible": 0, "missing_chunks": 0, "missing_surfaces": 0}
    component_visibility: Dict[str, bool] = {
        "railroad": True,
        "rivers": True,
        "highways": True,
        "big_roads": True,
        "small_roads": True,
    }

    def refresh_surface_cache() -> None:
        nonlocal current_surface_zoom_key
        current_surface_zoom_key += 1
        chunk_surface_cache.clear()

    def reset_world_data() -> None:
        nonlocal world_version, current_surface_zoom_key, surface_zoom
        world_version += 1
        worker_pool.clear_tracking()
        chunk_cache.clear()
        chunk_surface_cache.clear()
        surface_zoom = zoom
        current_surface_zoom_key += 1

    def commit_staged_sliders_if_changed() -> None:
        changed = False
        for key in slider_values.keys():
            if staged_slider_values[key] != slider_values[key]:
                slider_values[key] = staged_slider_values[key]
                changed = True
        if changed:
            reset_world_data()

    _startup_log("resetting world data")
    reset_world_data()
    _startup_log("entering frame loop")

    running = True
    first_frame_logged = False
    first_flip_logged = False
    while running:
        if not first_frame_logged:
            _startup_log("first frame begin")
            first_frame_logged = True
        mouse_pos = pygame.mouse.get_pos()
        left_pressed = pygame.mouse.get_pressed(num_buttons=3)[0]
        zoomed_this_frame = False

        if not left_pressed:
            is_panning = False
            pan_candidate = False
            if active_slider_key is not None:
                commit_staged_sliders_if_changed()
                active_slider_key = None

        hovered_generate = generate_rect.collidepoint(mouse_pos)
        hovered_apply = apply_rect.collidepoint(mouse_pos)

        slider_handles: Dict[str, pygame.Rect] = {}
        for key, rect in slider_rects.items():
            handle = pygame.Rect(0, 0, 14, 24)
            shown_val = staged_slider_values[key] if active_slider_key == key else slider_values[key]
            handle.center = (slider_value_to_x(rect, shown_val), rect.centery)
            slider_handles[key] = handle

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                input_active = input_rect.collidepoint(event.pos)
                if generate_rect.collidepoint(event.pos):
                    current_seed += 1
                    input_text = str(current_seed)
                    reset_world_data()
                elif apply_rect.collidepoint(event.pos):
                    current_seed = parse_seed(input_text, current_seed)
                    input_text = str(current_seed)
                    reset_world_data()
                else:
                    started_slider = False
                    for key, rect in slider_rects.items():
                        if slider_handles[key].collidepoint(event.pos) or rect.inflate(0, 20).collidepoint(event.pos):
                            active_slider_key = key
                            staged_slider_values[key] = slider_x_to_value(rect, event.pos[0])
                            started_slider = True
                            break
                    if started_slider:
                        pass
                    elif slider_panel_rect.collidepoint(event.pos):
                        pass
                    elif event.pos[1] > UI_HEIGHT:
                        pan_candidate = True
                        pan_start = event.pos
                        last_mouse = event.pos
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                is_panning = False
                pan_candidate = False
                if active_slider_key is not None:
                    commit_staged_sliders_if_changed()
                    active_slider_key = None
            elif event.type == pygame.MOUSEMOTION:
                if pan_candidate and not is_panning:
                    moved_x = event.pos[0] - pan_start[0]
                    moved_y = event.pos[1] - pan_start[1]
                    if (moved_x * moved_x + moved_y * moved_y) >= 16:
                        is_panning = True
                if is_panning:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    offset_x += dx
                    offset_y += dy
                    last_mouse = event.pos
                elif active_slider_key is not None:
                    staged_slider_values[active_slider_key] = slider_x_to_value(slider_rects[active_slider_key], event.pos[0])
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                if my > UI_HEIGHT and not slider_panel_rect.collidepoint((mx, my)):
                    world_x, world_y = screen_to_world(mx, my, zoom, offset_x, offset_y)
                    zoom = clamp(zoom * (1.12 if event.y > 0 else 0.88), MIN_ZOOM, MAX_ZOOM)
                    offset_x = mx - world_x * zoom
                    offset_y = my - world_y * zoom
                    zoomed_this_frame = True
            elif event.type == pygame.KEYDOWN:
                if input_active:
                    if event.key == pygame.K_RETURN:
                        current_seed = parse_seed(input_text, current_seed)
                        input_text = str(current_seed)
                        reset_world_data()
                    elif event.key == pygame.K_BACKSPACE:
                        input_text = input_text[:-1]
                    elif event.key == pygame.K_MINUS:
                        if input_text == "":
                            input_text = "-"
                    elif event.unicode.isdigit():
                        input_text += event.unicode
                elif event.key == pygame.K_F3:
                    show_perf_hud = not show_perf_hud
                elif event.key == pygame.K_1:
                    component_visibility["railroad"] = not component_visibility["railroad"]
                    refresh_surface_cache()
                elif event.key == pygame.K_2:
                    component_visibility["rivers"] = not component_visibility["rivers"]
                    refresh_surface_cache()
                elif event.key == pygame.K_3:
                    component_visibility["highways"] = not component_visibility["highways"]
                    refresh_surface_cache()
                elif event.key == pygame.K_4:
                    component_visibility["big_roads"] = not component_visibility["big_roads"]
                    refresh_surface_cache()
                elif event.key == pygame.K_5:
                    component_visibility["small_roads"] = not component_visibility["small_roads"]
                    refresh_surface_cache()
                elif event.key == pygame.K_0:
                    for key in component_visibility:
                        component_visibility[key] = True
                    refresh_surface_cache()

        if abs(zoom - surface_zoom) > 1e-12:
            surface_zoom = zoom
            refresh_surface_cache()

        drag_active = left_pressed and (is_panning or pan_candidate)
        moving = drag_active or zoomed_this_frame
        if was_moving and not moving:
            post_motion_burst = POST_MOTION_BURST_FRAMES
        was_moving = moving

        if drag_active:
            submit_budget = CHUNK_SUBMIT_BUDGET_PANNING
            surface_budget = SURFACE_BUDGET_PANNING
        elif active_slider_key is not None:
            submit_budget = CHUNK_SUBMIT_BUDGET_SLIDING
            surface_budget = SURFACE_BUDGET_SLIDING
        else:
            submit_budget = CHUNK_SUBMIT_BUDGET_IDLE
            surface_budget = SURFACE_BUDGET_IDLE

        if post_motion_burst > 0 and not moving and active_slider_key is None:
            submit_budget = max(submit_budget, POST_MOTION_CHUNK_BUDGET)
            surface_budget = max(surface_budget, POST_MOTION_SURFACE_BUDGET)
            post_motion_burst -= 1

        consume_budget = CHUNK_CONSUME_BUDGET_MOVING if moving else CHUNK_CONSUME_BUDGET_IDLE
        completed = worker_pool.poll_completed(consume_budget)
        for version, cx, cy, chunk_data, elapsed_ms in completed:
            if version != world_version:
                continue
            chunk_cache[(cx, cy)] = chunk_data
            gen_latencies_ms.append(elapsed_ms)
            if len(gen_latencies_ms) > 180:
                gen_latencies_ms.pop(0)
        perf_stats["completed"] = len(completed)

        visible_chunks = get_visible_chunks(WIDTH, HEIGHT, zoom, offset_x, offset_y)
        center_world = screen_to_world(WIDTH * 0.5, (UI_HEIGHT + HEIGHT) * 0.5, zoom, offset_x, offset_y)
        center_cx, center_cy = chunk_coords_for_world(center_world[0], center_world[1])

        missing_chunk_coords = [coord for coord in visible_chunks if coord not in chunk_cache]
        missing_chunk_coords.sort(key=lambda c: abs(c[0] - center_cx) + abs(c[1] - center_cy))
        submitted = 0
        for coord in missing_chunk_coords:
            if submitted >= submit_budget:
                break
            if worker_pool.has_in_flight(world_version, coord):
                continue
            if worker_pool.submit(
                world_version,
                current_seed,
                slider_values["circles"],
                slider_values["density"],
                slider_values["motorway"],
                slider_values["constraint"],
                slider_values["rivers"],
                slider_values["river_complexity"],
                slider_values["rail_strength"],
                slider_values["station_density"],
                coord,
            ):
                submitted += 1
        perf_stats["submitted"] = submitted

        prune_far_chunks(chunk_cache, WIDTH, HEIGHT, zoom, offset_x, offset_y)
        for key in list(chunk_surface_cache.keys()):
            coord = (key[0], key[1])
            if coord not in chunk_cache:
                del chunk_surface_cache[key]

        missing_surfaces = [
            coord
            for coord in visible_chunks
            if coord in chunk_cache and (coord[0], coord[1], current_surface_zoom_key) not in chunk_surface_cache
        ]
        missing_surfaces.sort(key=lambda c: abs(c[0] - center_cx) + abs(c[1] - center_cy))
        for coord in missing_surfaces[:surface_budget]:
            chunk_surface_cache[(coord[0], coord[1], current_surface_zoom_key)] = build_chunk_surface(
                chunk_cache[coord],
                coord,
                zoom,
                visibility=component_visibility,
            )

        perf_stats["visible"] = len(visible_chunks)
        perf_stats["missing_chunks"] = len([c for c in visible_chunks if c not in chunk_cache])
        perf_stats["missing_surfaces"] = len(
            [c for c in visible_chunks if c in chunk_cache and (c[0], c[1], current_surface_zoom_key) not in chunk_surface_cache]
        )

        screen.fill(BLACK)
        screen.fill(MAP_BG)
        draw_land_overlay(
            screen,
            current_seed,
            slider_values["rivers"],
            slider_values["river_complexity"],
            zoom,
            offset_x,
            offset_y,
            draw_rivers=component_visibility["rivers"],
        )
        draw_graph(
            screen,
            chunk_cache,
            chunk_surface_cache,
            visible_chunks,
            current_surface_zoom_key,
            zoom,
            offset_x,
            offset_y,
            visibility=component_visibility,
            allow_uncached_fallback=True,
        )
        draw_button(screen, font, generate_rect, hovered_generate, "Generate")
        draw_input_box(screen, font, input_rect, input_text, input_active)
        draw_button(screen, font, apply_rect, hovered_apply, "Apply")
        draw_translucent_panel(screen, slider_panel_rect)
        for key, rect in slider_rects.items():
            shown_val = staged_slider_values[key] if active_slider_key == key else slider_values[key]
            draw_slider(screen, small_font, rect, slider_labels[key], shown_val, active_slider_key == key)

        hud_seed = font.render(f"Seed: {current_seed}", True, (40, 44, 50))
        hud_hint = font.render("Drag to pan | Mouse wheel to zoom", True, (40, 44, 50))
        screen.blit(hud_seed, (540, 26))
        screen.blit(hud_hint, (760, 10))
        vis_text = (
            "Toggles 1:Rail "
            f"[{'on' if component_visibility['railroad'] else 'off'}] "
            "2:River "
            f"[{'on' if component_visibility['rivers'] else 'off'}] "
            "3:Highways "
            f"[{'on' if component_visibility['highways'] else 'off'}] "
            "4:Big "
            f"[{'on' if component_visibility['big_roads'] else 'off'}] "
            "5:Small "
            f"[{'on' if component_visibility['small_roads'] else 'off'}] "
            "0:Reset"
        )
        screen.blit(small_font.render(vis_text, True, (40, 44, 50)), (540, 54))
        mx, my = pygame.mouse.get_pos()
        coord_world = screen_to_world(mx, max(my, UI_HEIGHT + 1), zoom, offset_x, offset_y)
        coord_label = small_font.render(f"x:{coord_world[0]:.0f} y:{coord_world[1]:.0f}", True, (40, 44, 50))
        screen.blit(coord_label, (12, HEIGHT - 24))

        if show_perf_hud:
            avg_ms = sum(gen_latencies_ms) / len(gen_latencies_ms) if gen_latencies_ms else 0.0
            p95_ms = _p95_ms(gen_latencies_ms)
            stats_text = [
                f"vis:{perf_stats['visible']} miss_chunk:{perf_stats['missing_chunks']} miss_surf:{perf_stats['missing_surfaces']}",
                f"submitted:{perf_stats['submitted']} completed:{perf_stats['completed']} inflight:{worker_pool.in_flight_count()}",
                f"gen_ms avg:{avg_ms:.1f} p95:{p95_ms:.1f} zoom:{surface_zoom:.3f}",
            ]
            y = UI_HEIGHT + slider_panel_rect.height + 18
            for text in stats_text:
                screen.blit(small_font.render(text, True, (60, 65, 72)), (16, y))
                y += 20

            avg_stats = _avg_chunk_stats(chunk_cache, visible_chunks)
            if avg_stats:
                chunk_text = [
                    (
                        "chunk_avg "
                        f"nodes:{avg_stats['nodes']:.0f} "
                        f"highway:{avg_stats['highway_edges']:.0f} "
                        f"local:{avg_stats['local_edges']:.0f} "
                        f"comps:{avg_stats['local_components']:.1f}"
                    ),
                ]
                for text in chunk_text:
                    screen.blit(small_font.render(text, True, (60, 65, 72)), (16, y))
                    y += 20

            stage_timings = get_last_stage_timings_ms()
            if stage_timings:
                stage_text = "stages " + " ".join(f"{k}:{v:.0f}ms" for k, v in stage_timings.items())
                screen.blit(small_font.render(stage_text, True, (60, 65, 72)), (16, y))
                y += 20

        pygame.display.flip()
        if not first_flip_logged:
            _startup_log("first display flip complete")
            first_flip_logged = True
        clock.tick(FPS)

    worker_pool.close()
    pygame.quit()
