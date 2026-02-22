import math
import random
from typing import Dict, List, Literal, Set, Tuple

from .config import (
    CHUNK_SIZE,
    MAX_CHUNK_RADIUS,
    UI_HEIGHT,
    VISIBLE_PAD,
    ChunkData,
    ClassedEdge,
    ClassedRailEdge,
    DistrictProfile,
    Edge,
    Node,
    RailClass,
    RoadClass,
    Station,
)
from .geometry import (
    add_edge,
    chunk_coords_for_world,
    clamp,
    ensure_node,
    screen_to_world,
    segments_intersect,
    stable_mix,
)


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


def _noise_1d(global_seed: int, salt: int, x: float, scale: float) -> float:
    t = x / scale
    i0 = math.floor(t)
    i1 = i0 + 1
    frac = t - i0
    n0 = ((stable_mix(global_seed, salt, i0) & 0xFFFF) / 65535.0) * 2.0 - 1.0
    n1 = ((stable_mix(global_seed, salt, i1) & 0xFFFF) / 65535.0) * 2.0 - 1.0
    s = frac * frac * (3.0 - 2.0 * frac)
    return n0 + (n1 - n0) * s


WaterChannel = Tuple[List[Node], float, int]
WaterProfile = Literal["riverCorridor", "deltaEstuary", "lagoonCanal"]
_WATER_FEATURE_CACHE: Dict[Tuple[int, int, int], List[WaterChannel]] = {}
WaterSegment = Tuple[float, float, float, float, float]
_WATER_SEGMENT_INDEX_CACHE: Dict[
    Tuple[int, int, int], Tuple[float, Dict[Tuple[int, int], List[WaterSegment]], List[WaterSegment]]
] = {}


def _river_complexity_t(river_complexity: int) -> float:
    return clamp(river_complexity / 100.0, 0.0, 1.0)


def _rotate_local(dx: float, dy: float, theta: float) -> Tuple[float, float]:
    c = math.cos(theta)
    s = math.sin(theta)
    return c * dx + s * dy, -s * dx + c * dy


def _point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby
    if denom < 1e-9:
        return math.dist((px, py), (ax, ay))
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    t = clamp(t, 0.0, 1.0)
    cx = ax + abx * t
    cy = ay + aby * t
    return math.dist((px, py), (cx, cy))


def _bump(u: float, start: float, end: float) -> float:
    if u <= start or u >= end:
        return 0.0
    t = (u - start) / (end - start)
    return math.sin(math.pi * t)


def water_channel_width_at_progress(
    global_seed: int,
    river_complexity: int,
    channel_idx: int,
    kind: int,
    progress_t: float,
    base_half_width: float,
) -> float:
    t = clamp(progress_t, 0.0, 1.0)
    c_t = _river_complexity_t(river_complexity)
    seed_term = (stable_mix(global_seed, 1390, channel_idx, kind) % 10000) / 10000.0
    phase_a = math.tau * seed_term
    phase_b = math.tau * ((stable_mix(global_seed, 1391, channel_idx, kind) % 10000) / 10000.0)
    waviness = 0.16 + 0.42 * c_t
    factor = 1.0
    factor += waviness * 0.42 * math.sin(t * math.tau * (0.9 + 0.45 * c_t) + phase_a)
    factor += waviness * 0.24 * math.sin(t * math.tau * (2.0 + 0.9 * c_t) + phase_b)
    # Gentle tapering near ends, stronger for branch/canal kinds.
    if kind == 0:
        taper = 0.88 + 0.12 * math.sin(t * math.pi)
    elif kind == 1:
        taper = 0.78 + 0.22 * math.sin(t * math.pi)
    else:
        taper = 0.70 + 0.30 * math.sin(t * math.pi)
    factor *= taper
    return max(6.0, base_half_width * clamp(factor, 0.48, 1.72))


def active_river_indices(global_seed: int, river_rarity: int) -> List[int]:
    r_t = clamp(river_rarity / 100.0, 0.0, 1.0)
    if r_t < 0.08:
        return []
    target = 1 + int(round(r_t * 2.0))
    return list(range(max(1, min(3, target))))


def water_profile_weights(global_seed: int, river_rarity: int, river_complexity: int) -> Dict[WaterProfile, float]:
    r_t = clamp(river_rarity / 100.0, 0.0, 1.0)
    c_t = _river_complexity_t(river_complexity)
    weights: Dict[WaterProfile, float] = {
        "riverCorridor": clamp(1.12 - 0.95 * c_t + 0.18 * (1.0 - r_t), 0.05, 2.0),
        "deltaEstuary": clamp(0.28 + 0.62 * r_t + 0.22 * c_t, 0.05, 2.0),
        "lagoonCanal": clamp(0.08 + 1.15 * c_t + 0.24 * r_t, 0.05, 2.2),
    }
    preferred = stable_mix(global_seed, 1330) % 3
    if preferred == 0:
        weights["riverCorridor"] += 0.22
    elif preferred == 1:
        weights["deltaEstuary"] += 0.22
    else:
        weights["lagoonCanal"] += 0.22
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def dominant_water_profile(global_seed: int, river_rarity: int, river_complexity: int) -> WaterProfile:
    weights = water_profile_weights(global_seed, river_rarity, river_complexity)
    return max(weights, key=weights.get)


def _build_channel(
    origin_x: float,
    origin_y: float,
    theta: float,
    u_min: float,
    u_max: float,
    step_u: float,
    width: float,
    base_fn,
    kind: int,
) -> WaterChannel:
    points: List[Node] = []
    c = math.cos(theta)
    s = math.sin(theta)
    u = u_min
    while u <= u_max + 1e-6:
        v = base_fn(u)
        wx = origin_x + c * u - s * v
        wy = origin_y + s * u + c * v
        points.append((wx, wy))
        u += step_u
    return points, width, kind


def get_water_features(global_seed: int, river_rarity: int, river_complexity: int) -> List[WaterChannel]:
    key = (global_seed, max(0, min(100, river_rarity)), max(0, min(100, river_complexity)))
    cached = _WATER_FEATURE_CACHE.get(key)
    if cached is not None:
        return cached

    r_t = clamp(river_rarity / 100.0, 0.0, 1.0)
    c_t = _river_complexity_t(river_complexity)
    if r_t < 0.08:
        out: List[WaterChannel] = []
        _WATER_FEATURE_CACHE[key] = out
        return out

    channels: List[WaterChannel] = []
    weights = water_profile_weights(global_seed, river_rarity, river_complexity)
    primary = dominant_water_profile(global_seed, river_rarity, river_complexity)
    center_x = float((stable_mix(global_seed, 1320) % 801) - 400)
    center_y = float((stable_mix(global_seed, 1321) % 601) - 300)

    system_count = len(active_river_indices(global_seed, river_rarity))
    theta_base = ((stable_mix(global_seed, 1331) % 10000) / 10000.0) * math.tau
    span = 2600.0 + 2200.0 * r_t
    trunk_pts = 54 + int(26 * c_t)
    for ridx in range(system_count):
        spread = 0.34 + 0.28 * weights["deltaEstuary"]
        theta = theta_base + (ridx - (system_count - 1) * 0.5) * spread
        offset_mag = (240.0 + 320.0 * c_t) * (ridx - (system_count - 1) * 0.5)
        ox = center_x + math.cos(theta + math.pi * 0.5) * offset_mag
        oy = center_y + math.sin(theta + math.pi * 0.5) * offset_mag
        dx = math.cos(theta)
        dy = math.sin(theta)
        px = -dy
        py = dx
        phase_a = ((stable_mix(global_seed, 1340, ridx) % 10000) / 10000.0) * math.tau
        phase_b = ((stable_mix(global_seed, 1341, ridx) % 10000) / 10000.0) * math.tau
        amp = (36.0 + 210.0 * c_t) * (0.72 + 0.45 * weights["riverCorridor"])
        amp2 = (16.0 + 92.0 * c_t) * (0.62 + 0.45 * weights["deltaEstuary"])

        trunk_points: List[Node] = []
        for i in range(trunk_pts + 1):
            t = i / trunk_pts
            u = (t - 0.5) * span * 2.0
            offset = (
                amp * math.sin(u * 0.0011 + phase_a)
                + amp2 * math.sin(u * 0.0026 + phase_b)
                + (10.0 + 36.0 * c_t) * _noise_1d(global_seed, 1342 + ridx, u, 1200.0)
            )
            wx = ox + dx * u + px * offset
            wy = oy + dy * u + py * offset
            trunk_points.append((wx, wy))
        trunk_w = 22.0 + 30.0 * r_t + 16.0 * c_t
        channels.append((trunk_points, trunk_w, 0))
        connector_points: List[Node] = trunk_points[:: max(1, len(trunk_points) // 18)]

        branch_count = int(round((1.0 + 5.0 * c_t) * (0.6 + 0.5 * weights["lagoonCanal"])))
        for bidx in range(branch_count):
            b_seed = stable_mix(global_seed, 1350, ridx, bidx)
            anchor_idx = 8 + (b_seed % max(1, (len(trunk_points) - 16)))
            ax, ay = trunk_points[anchor_idx]
            if anchor_idx + 1 < len(trunk_points):
                tx = trunk_points[anchor_idx + 1][0] - trunk_points[anchor_idx - 1][0]
                ty = trunk_points[anchor_idx + 1][1] - trunk_points[anchor_idx - 1][1]
            else:
                tx = trunk_points[anchor_idx][0] - trunk_points[anchor_idx - 1][0]
                ty = trunk_points[anchor_idx][1] - trunk_points[anchor_idx - 1][1]
            tlen = math.hypot(tx, ty)
            if tlen < 1e-6:
                continue
            tx /= tlen
            ty /= tlen
            nx, ny = -ty, tx
            side = -1.0 if (b_seed % 2 == 0) else 1.0
            blen = 520.0 + 1100.0 * ((b_seed % 1000) / 999.0) * (0.55 + 0.75 * c_t)
            bpts_n = 18 + int(10 * c_t)
            bphase = ((stable_mix(global_seed, 1351, ridx, bidx) % 10000) / 10000.0) * math.tau
            branch_points: List[Node] = []
            for j in range(bpts_n + 1):
                bt = j / bpts_n
                forward = blen * bt
                curve = side * (42.0 + 120.0 * c_t) * math.sin(bt * math.pi * 0.9 + bphase)
                curve += (8.0 + 26.0 * c_t) * math.sin(bt * math.pi * 3.2 + bphase * 0.6)
                wx = ax + tx * forward + nx * curve
                wy = ay + ty * forward + ny * curve
                branch_points.append((wx, wy))
            bw = trunk_w * (0.34 + 0.26 * c_t)
            channels.append((branch_points, bw, 1))
            connector_points.extend(branch_points[:: max(1, len(branch_points) // 10)])

        if primary == "lagoonCanal" and c_t > 0.72 and ridx == 0:
            mesh_span = 900.0 + 700.0 * c_t
            spacing = 105.0 - 24.0 * c_t
            mesh_w = 10.0 + 7.0 * c_t
            for k in range(-3, 4):
                yoff = k * spacing
                pts: List[Node] = []
                nseg = 24
                for j in range(nseg + 1):
                    t = j / nseg
                    u = (t - 0.5) * mesh_span * 2.0
                    wobble = (14.0 + 18.0 * c_t) * math.sin(u * 0.003 + yoff * 0.01)
                    wx = ox + dx * u + px * (yoff + wobble)
                    wy = oy + dy * u + py * (yoff + wobble)
                    pts.append((wx, wy))
                if len(pts) >= 2 and connector_points:
                    start = pts[0]
                    end = pts[-1]
                    start_anchor = min(connector_points, key=lambda p: math.dist(p, start))
                    end_anchor = min(connector_points, key=lambda p: math.dist(p, end))
                    if math.dist(start_anchor, start) > 1.0:
                        pts.insert(0, start_anchor)
                    if math.dist(end_anchor, end) > 1.0:
                        pts.append(end_anchor)
                channels.append((pts, mesh_w, 2))

    out = channels
    _WATER_FEATURE_CACHE[key] = out
    return out


def active_waterway_ids(global_seed: int, river_rarity: int, river_complexity: int) -> List[Tuple[int, int]]:
    channels = get_water_features(global_seed, river_rarity, river_complexity)
    return [(idx, channels[idx][2]) for idx in range(len(channels))]


def waterway_centerline_y(global_seed: int, x: float, river_idx: int, subchannel_idx: int, river_complexity: int) -> float:
    channels = get_water_features(global_seed, 100, river_complexity)
    if 0 <= river_idx < len(channels):
        pts = channels[river_idx][0]
        if not pts:
            return 0.0
        nearest = min(pts, key=lambda p: abs(p[0] - x))
        return nearest[1]
    return 0.0


def waterway_half_width_at_x(global_seed: int, x: float, river_idx: int, subchannel_idx: int, river_complexity: int) -> float:
    channels = get_water_features(global_seed, 100, river_complexity)
    if 0 <= river_idx < len(channels):
        pts, base_half_w, kind = channels[river_idx]
        if len(pts) < 2:
            return base_half_w
        nearest_idx = min(range(len(pts)), key=lambda i: abs(pts[i][0] - x))
        t = nearest_idx / max(1, len(pts) - 1)
        return water_channel_width_at_progress(global_seed, river_complexity, river_idx, kind, t, base_half_w)
    return 20.0


def _water_segment_index(
    global_seed: int,
    river_rarity: int,
    river_complexity: int,
) -> Tuple[float, Dict[Tuple[int, int], List[WaterSegment]], List[WaterSegment]]:
    key = (global_seed, max(0, min(100, river_rarity)), max(0, min(100, river_complexity)))
    cached = _WATER_SEGMENT_INDEX_CACHE.get(key)
    if cached is not None:
        return cached

    channels = get_water_features(global_seed, river_rarity, river_complexity)
    cell_size = 280.0
    bins: Dict[Tuple[int, int], List[WaterSegment]] = {}
    segments: List[WaterSegment] = []
    for ch_idx, (pts, half_w, kind) in enumerate(channels):
        if len(pts) < 2:
            continue
        seg_count = len(pts) - 1
        for i in range(seg_count):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            tmid = (i + 0.5) / max(1, seg_count)
            local_w = water_channel_width_at_progress(global_seed, river_complexity, ch_idx, kind, tmid, half_w)
            seg: WaterSegment = (ax, ay, bx, by, local_w)
            segments.append(seg)
            pad = local_w * 1.2
            min_x = min(ax, bx) - pad
            max_x = max(ax, bx) + pad
            min_y = min(ay, by) - pad
            max_y = max(ay, by) + pad
            ix0 = math.floor(min_x / cell_size)
            ix1 = math.floor(max_x / cell_size)
            iy0 = math.floor(min_y / cell_size)
            iy1 = math.floor(max_y / cell_size)
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    bins.setdefault((ix, iy), []).append(seg)
    out = (cell_size, bins, segments)
    _WATER_SEGMENT_INDEX_CACHE[key] = out
    return out


def sample_river_metrics(global_seed: int, x: float, y: float, river_rarity: int, river_complexity: int) -> Tuple[float, float]:
    _cell_size, bins, all_segments = _water_segment_index(global_seed, river_rarity, river_complexity)
    if not all_segments:
        return float("inf"), 0.0

    cx = math.floor(x / _cell_size)
    cy = math.floor(y / _cell_size)
    candidates: List[WaterSegment] = []
    for ix in range(cx - 1, cx + 2):
        for iy in range(cy - 1, cy + 2):
            candidates.extend(bins.get((ix, iy), []))
    if not candidates:
        candidates = all_segments

    best_edge = float("inf")
    best_width = 0.0
    for ax, ay, bx, by, local_width in candidates:
        d = _point_to_segment_distance(x, y, ax, ay, bx, by)
        edge = d - local_width
        if edge < best_edge:
            best_edge = edge
            best_width = local_width

    return best_edge, max(12.0, best_width)


def edge_crosses_river(global_seed: int, a: Node, b: Node, river_rarity: int, river_complexity: int) -> bool:
    cell_size, bins, all_segments = _water_segment_index(global_seed, river_rarity, river_complexity)
    if not all_segments:
        return False

    min_x = min(a[0], b[0]) - 140.0
    max_x = max(a[0], b[0]) + 140.0
    min_y = min(a[1], b[1]) - 140.0
    max_y = max(a[1], b[1]) + 140.0
    ix0 = math.floor(min_x / cell_size)
    ix1 = math.floor(max_x / cell_size)
    iy0 = math.floor(min_y / cell_size)
    iy1 = math.floor(max_y / cell_size)
    candidates: List[WaterSegment] = []
    for ix in range(ix0, ix1 + 1):
        for iy in range(iy0, iy1 + 1):
            candidates.extend(bins.get((ix, iy), []))
    if not candidates:
        candidates = all_segments

    for ax, ay, bx, by, local_w in candidates:
        p1 = (ax, ay)
        p2 = (bx, by)
        if segments_intersect(a, b, p1, p2):
            return True
        if segment_min_distance(a, b, p1, p2) < local_w * 0.85:
            return True
    return False


def is_bridge_band(global_seed: int, x: float) -> bool:
    spacing = 1900.0
    band = 220.0
    offset = float((stable_mix(global_seed, 1215) % 1900))
    lane = (x - offset) % spacing
    lane = min(lane, spacing - lane)
    return lane < band


def is_bridge_crossing_allowed(
    global_seed: int,
    x: float,
    river_rarity: int,
    river_complexity: int,
) -> bool:
    c_t = _river_complexity_t(river_complexity)
    weights = water_profile_weights(global_seed, river_rarity, river_complexity)
    spacing = 1800.0 * (1.0 + 0.85 * c_t + 0.55 * weights["lagoonCanal"])
    band = 220.0 * (1.0 - 0.45 * c_t)
    offset = float(stable_mix(global_seed, 1215, int(river_rarity), int(river_complexity)) % int(spacing))
    lane = (x - offset) % spacing
    lane = min(lane, spacing - lane)
    return lane < band


def sample_park_multiplier(global_seed: int, x: float, y: float) -> float:
    p1 = ((stable_mix(global_seed, 1221) & 0xFFFF) / 65535.0) * math.tau
    p2 = ((stable_mix(global_seed, 1222) & 0xFFFF) / 65535.0) * math.tau
    park_noise = 0.5 + 0.5 * math.sin(x * 0.00034 + p1) * math.cos(y * 0.00031 + p2)
    if park_noise < 0.14:
        return 0.45
    if park_noise < 0.22:
        return 0.70
    return 1.0


def sample_land_multiplier(
    global_seed: int,
    x: float,
    y: float,
    constraint_strength: int,
    river_rarity: int,
    river_complexity: int,
) -> float:
    # World-space deterministic mask: buildable / constrained / blocked.
    p1 = ((stable_mix(global_seed, 990) & 0xFFFF) / 65535.0) * math.tau
    p2 = ((stable_mix(global_seed, 991) & 0xFFFF) / 65535.0) * math.tau
    p3 = ((stable_mix(global_seed, 992) & 0xFFFF) / 65535.0) * math.tau
    p4 = ((stable_mix(global_seed, 994) & 0xFFFF) / 65535.0) * math.tau
    low_a = 0.5 + 0.5 * math.sin(x * 0.00085 + p1) * math.cos(y * 0.00078 + p2)
    low_b = 0.5 + 0.5 * math.sin((x + y) * 0.00042 + p3)
    low_c = 0.5 + 0.5 * math.cos(x * 0.00031 - y * 0.00027 + p4)
    score = 0.45 * low_a + 0.35 * low_b + 0.20 * low_c
    # Keep constrained areas, but avoid giant fully-empty local-road voids.
    if score < 0.12:
        base = 0.18
    elif score < 0.28:
        base = 0.40
    elif score < 0.45:
        base = 0.70
    else:
        base = 1.0
    river_d, river_w = sample_river_metrics(global_seed, x, y, river_rarity, river_complexity)
    if river_d < river_w * 0.9:
        river_mult = 0.04
    elif river_d < river_w * 1.35:
        river_mult = 0.20
    elif river_d < river_w * 1.9:
        river_mult = 0.55
    else:
        river_mult = 1.0
    park_mult = sample_park_multiplier(global_seed, x, y)
    core_mult = 0.78 + 0.35 * sample_city_centrality(global_seed, x, y)
    constrained = clamp(base * river_mult * park_mult * core_mult, 0.04, 1.0)

    # 0% => constraints disabled, 100% => baseline, >100% => stronger suppression.
    blend = clamp(constraint_strength / 100.0, 0.0, 2.2)
    return clamp(1.0 - (1.0 - constrained) * blend, 0.03, 1.0)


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
    degree: Dict[int, int] = {}
    for edge in highway_edges:
        a, b = edge[0], edge[1]
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    for edge in local_edges:
        a, b = edge[0], edge[1]
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    for edge in rail_edges:
        a, b = edge[0], edge[1]
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1

    isolated_nodes = 0
    dead_ends = 0
    intersections = 0
    for idx in range(len(nodes)):
        d = degree.get(idx, 0)
        if d == 0:
            isolated_nodes += 1
        elif d == 1:
            dead_ends += 1
        elif d >= 3:
            intersections += 1

    return {
        "nodes": len(nodes),
        "highway_edges": len(highway_edges),
        "local_edges": len(local_edges),
        "rail_edges": len(rail_edges),
        "stations": len(stations),
        "isolated_nodes": isolated_nodes,
        "dead_ends": dead_ends,
        "intersections": intersections,
        "local_components": len(local_components([(edge[0], edge[1]) for edge in local_edges])),
    }


def build_chunk_graph(
    global_seed: int,
    cx: int,
    cy: int,
    circle_level: int,
    local_density: int = 100,
    motorway_strength: int = 100,
    constraint_strength: int = 100,
    river_rarity: int = 45,
    river_complexity: int = 45,
    rail_strength: int = 60,
    station_density: int = 55,
) -> ChunkData:
    rng = random.Random(
        stable_mix(
            global_seed,
            99,
            cx,
            cy,
            circle_level,
            local_density,
            motorway_strength,
            constraint_strength,
            river_rarity,
            river_complexity,
            rail_strength,
            station_density,
        )
    )
    nodes: List[Node] = []
    node_lookup: Dict[Tuple[float, float], int] = {}

    highway_edges: List[Edge] = []
    local_edges: List[Edge] = []
    highway_edge_set: Set[Edge] = set()
    local_edge_set: Set[Edge] = set()
    motorway_edge_set: Set[Edge] = set()
    local_edge_class: Dict[Edge, RoadClass] = {}

    x0 = cx * CHUNK_SIZE
    y0 = cy * CHUNK_SIZE
    x1 = x0 + CHUNK_SIZE
    y1 = y0 + CHUNK_SIZE
    safe_pad = 80.0

    center_idx = ensure_node(
        nodes,
        node_lookup,
        (
            rng.uniform(x0 + CHUNK_SIZE * 0.35, x0 + CHUNK_SIZE * 0.65),
            rng.uniform(y0 + CHUNK_SIZE * 0.35, y0 + CHUNK_SIZE * 0.65),
        ),
    )

    side_boundary: Dict[str, List[int]] = {"W": [], "E": [], "N": [], "S": []}
    boundary_indices: List[int] = []

    for t in boundary_anchors(global_seed, "v", cx, cy):
        idx = ensure_node(nodes, node_lookup, (x0, y0 + t * CHUNK_SIZE))
        side_boundary["W"].append(idx)
        boundary_indices.append(idx)
    for t in boundary_anchors(global_seed, "v", cx + 1, cy):
        idx = ensure_node(nodes, node_lookup, (x1, y0 + t * CHUNK_SIZE))
        side_boundary["E"].append(idx)
        boundary_indices.append(idx)
    for t in boundary_anchors(global_seed, "h", cy, cx):
        idx = ensure_node(nodes, node_lookup, (x0 + t * CHUNK_SIZE, y0))
        side_boundary["N"].append(idx)
        boundary_indices.append(idx)
    for t in boundary_anchors(global_seed, "h", cy + 1, cx):
        idx = ensure_node(nodes, node_lookup, (x0 + t * CHUNK_SIZE, y1))
        side_boundary["S"].append(idx)
        boundary_indices.append(idx)

    # Major roads as corridor backbones (not center-fan spokes).
    major_nodes: List[int] = [center_idx]
    boundary_count = len(boundary_indices)
    trunk_count = max(3, min(5, boundary_count // 2))
    motorway_strength_t = clamp(motorway_strength / 100.0, 0.0, 1.0)
    density_t = clamp(local_density / 100.0, 0.35, 1.85)
    chunk_center = (x0 + CHUNK_SIZE * 0.5, y0 + CHUNK_SIZE * 0.5)
    core_t = sample_city_centrality(global_seed, chunk_center[0], chunk_center[1])
    seam_density_t = density_t
    density_t = clamp(density_t * (0.72 + 0.95 * core_t), 0.35, 2.0)
    macro_cx = cx // 6
    macro_cy = cy // 6
    motorway_target = max(1, min(3, 1 + int(round(motorway_strength_t * 2.0))))
    for i in range(trunk_count):
        start = boundary_indices[(i * 2) % boundary_count]
        opposite_shift = (boundary_count // 2) + rng.randint(-1, 1)
        end = boundary_indices[(i * 2 + opposite_shift) % boundary_count]
        if start == end:
            continue

        sx, sy = nodes[start]
        ex, ey = nodes[end]
        mx = clamp((sx + ex) * 0.5 + rng.uniform(-CHUNK_SIZE * 0.18, CHUNK_SIZE * 0.18), x0 + safe_pad, x1 - safe_pad)
        my = clamp((sy + ey) * 0.5 + rng.uniform(-CHUNK_SIZE * 0.18, CHUNK_SIZE * 0.18), y0 + safe_pad, y1 - safe_pad)
        mid = ensure_node(nodes, node_lookup, (mx, my))
        is_motorway_trunk = i < motorway_target
        if math.dist(nodes[start], nodes[mid]) >= 32:
            if add_edge(highway_edges, highway_edge_set, start, mid) and is_motorway_trunk:
                edge = (start, mid) if start < mid else (mid, start)
                motorway_edge_set.add(edge)
        if math.dist(nodes[mid], nodes[end]) >= 32:
            if add_edge(highway_edges, highway_edge_set, mid, end) and is_motorway_trunk:
                edge = (mid, end) if mid < end else (end, mid)
                motorway_edge_set.add(edge)
        major_nodes.extend([start, mid, end])

    major_unique = list(set(major_nodes))
    for _ in range(rng.randint(1, 3)):
        if len(major_unique) < 2:
            break
        a, b = rng.sample(major_unique, 2)
        d = math.dist(nodes[a], nodes[b])
        if d < 180 or d > 520:
            continue
        kx = clamp((nodes[a][0] + nodes[b][0]) * 0.5 + rng.uniform(-60, 60), x0 + safe_pad, x1 - safe_pad)
        ky = clamp((nodes[a][1] + nodes[b][1]) * 0.5 + rng.uniform(-60, 60), y0 + safe_pad, y1 - safe_pad)
        kink = ensure_node(nodes, node_lookup, (kx, ky))
        add_edge(highway_edges, highway_edge_set, a, kink)
        add_edge(highway_edges, highway_edge_set, kink, b)

    circle_factor = clamp(circle_level / 100.0, 0.0, 1.0)
    max_rings = 2 if circle_factor >= 0.7 else (1 if circle_factor >= 0.2 else 0)
    ring_count = 0
    if max_rings > 0 and rng.random() < circle_factor:
        ring_count = rng.randint(1, max_rings)

    ring_center_seed = center_idx if not major_unique else rng.choice(major_unique)
    center_x, center_y = nodes[ring_center_seed]
    ring_nodes_by_ring: List[List[int]] = []
    for r in range(ring_count):
        radius = rng.uniform(150 + r * 80, 230 + r * 90)
        segments = rng.randint(10, 16)
        ring_indices: List[int] = []
        for j in range(segments):
            theta = (2.0 * math.pi * j / segments) + rng.uniform(-0.08, 0.08)
            x = clamp(center_x + math.cos(theta) * radius, x0 + safe_pad, x1 - safe_pad)
            y = clamp(center_y + math.sin(theta) * radius, y0 + safe_pad, y1 - safe_pad)
            ring_indices.append(ensure_node(nodes, node_lookup, (x, y)))
        for j in range(segments):
            a = ring_indices[j]
            b = ring_indices[(j + 1) % segments]
            if add_edge(highway_edges, highway_edge_set, a, b):
                edge = (a, b) if a < b else (b, a)
                motorway_edge_set.add(edge)
        ring_nodes_by_ring.append(ring_indices)

    interior_candidates = major_unique if major_unique else [center_idx]
    for b_idx in boundary_indices:
        if b_idx in interior_candidates:
            continue
        if rng.random() < 0.6:
            target = min(interior_candidates, key=lambda idx: math.dist(nodes[idx], nodes[b_idx]))
            mid_x = clamp((nodes[b_idx][0] + nodes[target][0]) * 0.5 + rng.uniform(-40, 40), x0 + 20, x1 - 20)
            mid_y = clamp((nodes[b_idx][1] + nodes[target][1]) * 0.5 + rng.uniform(-40, 40), y0 + 20, y1 - 20)
            mid_idx = ensure_node(nodes, node_lookup, (mid_x, mid_y))
            add_edge(highway_edges, highway_edge_set, b_idx, mid_idx)
            add_edge(highway_edges, highway_edge_set, mid_idx, target)

    # Ensure each motorway ring connects into broader highway corridors.
    for ring_nodes in ring_nodes_by_ring:
        if not ring_nodes:
            continue
        ring_set = set(ring_nodes)
        outer_candidates = [idx for idx in interior_candidates + boundary_indices if idx not in ring_set]
        if not outer_candidates:
            continue
        gate_stride = max(1, len(ring_nodes) // 3)
        linked = 0
        for gate in ring_nodes[::gate_stride]:
            near_targets = sorted(outer_candidates, key=lambda idx: math.dist(nodes[idx], nodes[gate]))[:10]
            for target in near_targets:
                dist = math.dist(nodes[gate], nodes[target])
                if dist < CHUNK_SIZE * 0.10 or dist > CHUNK_SIZE * 0.46:
                    continue
                # Prefer highway exits that run outward from ring center.
                gx, gy = nodes[gate]
                tx, ty = nodes[target]
                cxr = sum(nodes[n][0] for n in ring_nodes) / len(ring_nodes)
                cyr = sum(nodes[n][1] for n in ring_nodes) / len(ring_nodes)
                rvx, rvy = gx - cxr, gy - cyr
                tvx, tvy = tx - gx, ty - gy
                if (rvx * tvx + rvy * tvy) <= 0:
                    continue
                if add_edge(highway_edges, highway_edge_set, gate, target):
                    edge = (gate, target) if gate < target else (target, gate)
                    motorway_edge_set.add(edge)
                    linked += 1
                    break
            if linked >= 2:
                break

    # Force every boundary highway anchor to join a major corridor.
    degree_now: Dict[int, int] = {}
    for a, b in highway_edges:
        degree_now[a] = degree_now.get(a, 0) + 1
        degree_now[b] = degree_now.get(b, 0) + 1
    for b_idx in boundary_indices:
        if degree_now.get(b_idx, 0) > 0:
            continue
        target = min(interior_candidates, key=lambda idx: math.dist(nodes[idx], nodes[b_idx]))
        if add_edge(highway_edges, highway_edge_set, b_idx, target):
            degree_now[b_idx] = 1
            degree_now[target] = degree_now.get(target, 0) + 1

    def pick_side_anchor(side: str, lane_id: int = 0, target_t: float | None = None) -> int:
        anchors = side_boundary[side]
        if not anchors:
            return center_idx
        if target_t is not None:
            if side in ("W", "E"):
                target_y = y0 + target_t * CHUNK_SIZE
                return min(anchors, key=lambda idx: abs(nodes[idx][1] - target_y))
            target_x = x0 + target_t * CHUNK_SIZE
            return min(anchors, key=lambda idx: abs(nodes[idx][0] - target_x))
        if side == "W":
            pick_seed = stable_mix(global_seed, 943, 1, cx, cy, lane_id)
        elif side == "E":
            pick_seed = stable_mix(global_seed, 943, 1, cx + 1, cy, lane_id)
        elif side == "N":
            pick_seed = stable_mix(global_seed, 943, 2, cy, cx, lane_id)
        else:
            pick_seed = stable_mix(global_seed, 943, 2, cy + 1, cx, lane_id)
        return anchors[pick_seed % len(anchors)]

    def promote_motorway(a: int, b: int) -> None:
        edge = (a, b) if a < b else (b, a)
        if edge in highway_edge_set or add_edge(highway_edges, highway_edge_set, a, b):
            motorway_edge_set.add(edge)

    def connect_motorway_through(side_a: str, side_b: str, lane_id: int, lane_target_t: float | None = None) -> None:
        a = pick_side_anchor(side_a, lane_id=lane_id, target_t=lane_target_t)
        b = pick_side_anchor(side_b, lane_id=lane_id, target_t=lane_target_t)
        ax, ay = nodes[a]
        bx, by = nodes[b]
        dx = bx - ax
        dy = by - ay
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            return
        nx, ny = -dy / seg_len, dx / seg_len
        curve_rng = random.Random(stable_mix(global_seed, 944 + lane_id, cx, cy))
        bend = curve_rng.uniform(-CHUNK_SIZE * 0.08, CHUNK_SIZE * 0.08)

        m1 = ensure_node(
            nodes,
            node_lookup,
            (
                clamp(ax + dx * 0.34 + nx * bend, x0 + 24.0, x1 - 24.0),
                clamp(ay + dy * 0.34 + ny * bend, y0 + 24.0, y1 - 24.0),
            ),
        )
        m2 = ensure_node(
            nodes,
            node_lookup,
            (
                clamp(ax + dx * 0.66 - nx * bend * 0.8, x0 + 24.0, x1 - 24.0),
                clamp(ay + dy * 0.66 - ny * bend * 0.8, y0 + 24.0, y1 - 24.0),
            ),
        )
        promote_motorway(a, m1)
        promote_motorway(m1, m2)
        promote_motorway(m2, b)

    def promote_arterial(a: int, b: int) -> None:
        add_edge(highway_edges, highway_edge_set, a, b)

    def connect_arterial_through(side_a: str, side_b: str, lane_id: int, lane_target_t: float | None = None) -> None:
        a = pick_side_anchor(side_a, lane_id=lane_id, target_t=lane_target_t)
        b = pick_side_anchor(side_b, lane_id=lane_id, target_t=lane_target_t)
        ax, ay = nodes[a]
        bx, by = nodes[b]
        dx = bx - ax
        dy = by - ay
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            return
        nx, ny = -dy / seg_len, dx / seg_len
        curve_rng = random.Random(stable_mix(global_seed, 969 + lane_id, cx, cy))
        bend = curve_rng.uniform(-CHUNK_SIZE * 0.045, CHUNK_SIZE * 0.045)
        mid = ensure_node(
            nodes,
            node_lookup,
            (
                clamp(ax + dx * 0.5 + nx * bend, x0 + 20.0, x1 - 20.0),
                clamp(ay + dy * 0.5 + ny * bend, y0 + 20.0, y1 - 20.0),
            ),
        )
        promote_arterial(a, mid)
        promote_arterial(mid, b)

    # Hard continuity invariant: each chunk has a deterministic motorway that
    # enters and exits on opposite boundaries, producing through-corridors.
    primary_axis = stable_mix(global_seed, 942, macro_cx, macro_cy) % 2
    if primary_axis == 0:
        lane_t = 0.20 + 0.60 * ((stable_mix(global_seed, 951, 1, cy, 1) % 1000) / 999.0)
        connect_motorway_through("W", "E", 1, lane_target_t=lane_t)
        secondary_sides = ("N", "S")
        primary_sides = ("W", "E")
    else:
        lane_t = 0.20 + 0.60 * ((stable_mix(global_seed, 951, 2, cx, 1) % 1000) / 999.0)
        connect_motorway_through("N", "S", 1, lane_target_t=lane_t)
        secondary_sides = ("W", "E")
        primary_sides = ("N", "S")

    # Optional secondary corridor to avoid overly parallel mega-roads.
    secondary_corridor_chance = int(18 + motorway_strength_t * 62)
    secondary_enabled = (stable_mix(global_seed, 946, macro_cx, macro_cy) % 100) < secondary_corridor_chance
    lane_t2 = 0.5
    if secondary_enabled:
        if secondary_sides == ("N", "S"):
            lane_t2 = 0.20 + 0.60 * ((stable_mix(global_seed, 951, 2, cx, 2) % 1000) / 999.0)
        else:
            lane_t2 = 0.20 + 0.60 * ((stable_mix(global_seed, 951, 1, cy, 2) % 1000) / 999.0)
        connect_motorway_through(secondary_sides[0], secondary_sides[1], 2, lane_target_t=lane_t2)

    # Optional interchange-like motorway connector between primary and
    # secondary backbone directions at macro scale.
    if secondary_enabled and (stable_mix(global_seed, 947, macro_cx, macro_cy) % 100) < int(14 + motorway_strength_t * 26):
        a = pick_side_anchor(primary_sides[0], lane_id=3, target_t=lane_t)
        b = pick_side_anchor(secondary_sides[0], lane_id=3, target_t=lane_t2)
        ax, ay = nodes[a]
        bx, by = nodes[b]
        mx = clamp((ax + bx) * 0.5 + (by - ay) * 0.08, x0 + 20.0, x1 - 20.0)
        my = clamp((ay + by) * 0.5 - (bx - ax) * 0.08, y0 + 20.0, y1 - 20.0)
        mid = ensure_node(nodes, node_lookup, (mx, my))
        promote_motorway(a, mid)
        promote_motorway(mid, b)

    # Arterial backbone infill: deterministic through-corridors between motorways.
    arterial_lane_count = 2 + (1 if core_t > 0.45 else 0) + (1 if core_t > 0.75 else 0)
    if primary_axis == 0:
        for i in range(arterial_lane_count):
            lane_ta = 0.12 + 0.76 * ((stable_mix(global_seed, 960, 2, cx, i) % 1000) / 999.0)
            connect_arterial_through("N", "S", 10 + i, lane_target_t=lane_ta)
        lane_tb = 0.14 + 0.72 * ((stable_mix(global_seed, 961, 1, cy, 0) % 1000) / 999.0)
        connect_arterial_through("W", "E", 20, lane_target_t=lane_tb)
    else:
        for i in range(arterial_lane_count):
            lane_ta = 0.12 + 0.76 * ((stable_mix(global_seed, 960, 1, cy, i) % 1000) / 999.0)
            connect_arterial_through("W", "E", 10 + i, lane_target_t=lane_ta)
        lane_tb = 0.14 + 0.72 * ((stable_mix(global_seed, 961, 2, cx, 0) % 1000) / 999.0)
        connect_arterial_through("N", "S", 20, lane_target_t=lane_tb)

    grid_weight, spacing, organic_curvature = sample_district_profile(global_seed, cx, cy)
    grid_weight = clamp(grid_weight * (0.78 + 0.34 * core_t), 0.08, 0.92)
    spacing *= 1.28 - 0.40 * core_t
    organic_curvature = clamp(organic_curvature * (0.86 + 0.34 * (1.0 - core_t)), 0.20, 1.05)
    organic_weight = 1.0 - grid_weight

    degree: Dict[int, int] = {}
    for a, b in highway_edges:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    highway_nodes = list(degree.keys())
    candidates = []
    for idx in highway_nodes:
        x, y = nodes[idx]
        if x0 + safe_pad < x < x1 - safe_pad and y0 + safe_pad < y < y1 - safe_pad and degree.get(idx, 0) <= 3:
            candidates.append(idx)
    rng.shuffle(candidates)
    access_target = max(3, min(8, int(2 + len(candidates) * (0.16 + 0.08 * organic_weight))))
    access_indices = set(candidates[:access_target]) if candidates else {center_idx}
    for ring_nodes in ring_nodes_by_ring:
        if not ring_nodes:
            continue
        stride = max(1, len(ring_nodes) // 3)
        access_indices.update(ring_nodes[::stride][:3])

    local_clearance = max(6.0, spacing * 0.32)
    local_degree: Dict[int, int] = {}
    seg_bin_size = max(local_clearance * 2.0, spacing * 0.9)
    segment_bins: Dict[Tuple[int, int], Set[Edge]] = {}
    node_land: Dict[int, float] = {}
    land_cache: Dict[Tuple[int, int], float] = {}
    land_cell = 28.0

    def get_land(x: float, y: float) -> float:
        key = (int(round(x / land_cell)), int(round(y / land_cell)))
        cached = land_cache.get(key)
        if cached is not None:
            return cached
        value = sample_land_multiplier(global_seed, x, y, constraint_strength, river_rarity, river_complexity)
        land_cache[key] = value
        return value

    def segment_bin_coords(p1: Node, p2: Node) -> List[Tuple[int, int]]:
        min_xs = min(p1[0], p2[0]) - local_clearance
        max_xs = max(p1[0], p2[0]) + local_clearance
        min_ys = min(p1[1], p2[1]) - local_clearance
        max_ys = max(p1[1], p2[1]) + local_clearance
        bx0 = math.floor(min_xs / seg_bin_size)
        bx1 = math.floor(max_xs / seg_bin_size)
        by0 = math.floor(min_ys / seg_bin_size)
        by1 = math.floor(max_ys / seg_bin_size)
        return [(bx, by) for bx in range(bx0, bx1 + 1) for by in range(by0, by1 + 1)]

    def register_local_segment(edge: Edge) -> None:
        p1, p2 = nodes[edge[0]], nodes[edge[1]]
        for cell in segment_bin_coords(p1, p2):
            segment_bins.setdefault(cell, set()).add(edge)

    def candidate_local_segments(p1: Node, p2: Node) -> Set[Edge]:
        candidates: Set[Edge] = set()
        for cell in segment_bin_coords(p1, p2):
            for edge in segment_bins.get(cell, set()):
                if edge in local_edge_set:
                    candidates.add(edge)
        return candidates

    def rebuild_local_degree() -> None:
        local_degree.clear()
        segment_bins.clear()
        for u, v in local_edges:
            edge = (u, v) if u < v else (v, u)
            local_edge_class.setdefault(edge, "residential")
            local_degree[u] = local_degree.get(u, 0) + 1
            local_degree[v] = local_degree.get(v, 0) + 1
            register_local_segment(edge)

    def try_add_local_edge(a: int, b: int, road_class: RoadClass = "residential") -> bool:
        center_bonus = 1 if core_t > 0.62 else 0
        a_cap = (5 if a in access_indices else 4) + center_bonus
        b_cap = (5 if b in access_indices else 4) + center_bonus
        if local_degree.get(a, 0) >= a_cap or local_degree.get(b, 0) >= b_cap:
            return False
        if (a, b) in highway_edge_set or (b, a) in highway_edge_set:
            return False
        if (a, b) in local_edge_set or (b, a) in local_edge_set:
            return False
        if math.dist(nodes[a], nodes[b]) < max(10.0, spacing * 0.42):
            return False
        a_land = node_land.get(a)
        if a_land is None:
            a_land = get_land(nodes[a][0], nodes[a][1])
            node_land[a] = a_land
        b_land = node_land.get(b)
        if b_land is None:
            b_land = get_land(nodes[b][0], nodes[b][1])
            node_land[b] = b_land
        land_weight = 0.5 * (a_land + b_land)
        if land_weight < 0.06:
            return False
        if road_class not in ("collector",) and land_weight < 0.45 and rng.random() > (0.25 + land_weight * 1.3):
            return False
        allow_access = (a in access_indices or b in access_indices) and math.dist(nodes[a], nodes[b]) <= 220.0
        if not allow_access and crosses_highway(nodes, a, b, highway_edges, access_indices):
            return False

        a_pt, b_pt = nodes[a], nodes[b]
        if edge_crosses_river(global_seed, a_pt, b_pt, river_rarity, river_complexity):
            mid_x = (a_pt[0] + b_pt[0]) * 0.5
            if road_class != "collector" or not is_bridge_crossing_allowed(
                global_seed, mid_x, river_rarity, river_complexity
            ):
                return False
        for c, d in candidate_local_segments(a_pt, b_pt):
            if a in (c, d) or b in (c, d):
                continue
            c_pt, d_pt = nodes[c], nodes[d]
            if segments_intersect(a_pt, b_pt, c_pt, d_pt):
                return False
            if segment_min_distance(a_pt, b_pt, c_pt, d_pt) < local_clearance:
                return False

        if not add_edge(local_edges, local_edge_set, a, b):
            return False
        edge = (a, b) if a < b else (b, a)
        local_edge_class[edge] = road_class
        local_degree[a] = local_degree.get(a, 0) + 1
        local_degree[b] = local_degree.get(b, 0) + 1
        register_local_segment(edge)
        return True

    grid_nodes: List[int] = []
    seam_spacing_rng = random.Random(stable_mix(global_seed, 912))
    # Keep lattice spacing seam-stable across chunk boundaries.
    # Morphology variation is applied via keep/connectivity, not grid alignment.
    local_spacing = seam_spacing_rng.uniform(31.0, 35.0) / math.sqrt(seam_density_t)
    min_x, min_y = x0 - local_spacing * 1.1, y0 - local_spacing * 1.1
    max_x, max_y = x1 + local_spacing * 1.1, y1 + local_spacing * 1.1
    line_jitter = local_spacing * 0.12
    node_jitter = local_spacing * 0.08

    x_lines: List[Tuple[int, float]] = []
    y_lines: List[Tuple[int, float]] = []
    kx_min = math.floor((min_x - line_jitter) / local_spacing) - 1
    kx_max = math.ceil((max_x + line_jitter) / local_spacing) + 1
    ky_min = math.floor((min_y - line_jitter) / local_spacing) - 1
    ky_max = math.ceil((max_y + line_jitter) / local_spacing) + 1

    for kx in range(kx_min, kx_max + 1):
        line_rng = random.Random(stable_mix(global_seed, 913, kx))
        px = kx * local_spacing + line_rng.uniform(-line_jitter, line_jitter)
        if min_x <= px <= max_x:
            x_lines.append((kx, px))
    for ky in range(ky_min, ky_max + 1):
        line_rng = random.Random(stable_mix(global_seed, 914, ky))
        py = ky * local_spacing + line_rng.uniform(-line_jitter, line_jitter)
        if min_y <= py <= max_y:
            y_lines.append((ky, py))
    x_lines.sort(key=lambda t: t[1])
    y_lines.sort(key=lambda t: t[1])

    grid_idx: Dict[Tuple[int, int], int] = {}
    for ix, (kx, base_x) in enumerate(x_lines):
        for iy, (ky, base_y) in enumerate(y_lines):
            node_rng = random.Random(stable_mix(global_seed, 915, kx, ky))
            ptx = clamp(base_x + node_rng.uniform(-node_jitter, node_jitter), min_x, max_x)
            pty = clamp(base_y + node_rng.uniform(-node_jitter, node_jitter), min_y, max_y)
            idx = ensure_node(nodes, node_lookup, (ptx, pty))
            grid_idx[(ix, iy)] = idx
            grid_nodes.append(idx)
            if idx not in node_land:
                node_land[idx] = get_land(ptx, pty)

    # Superblock-first local scaffold: add coarse collector spines first.
    super_stride = max(4, min(7, int(round(6.2 - 2.0 * core_t))))
    super_x_ix = [ix for ix, (kx, _) in enumerate(x_lines) if kx % super_stride == 0]
    super_y_ix = [iy for iy, (ky, _) in enumerate(y_lines) if ky % super_stride == 0]
    if not super_x_ix and x_lines:
        super_x_ix = [len(x_lines) // 2]
    if not super_y_ix and y_lines:
        super_y_ix = [len(y_lines) // 2]

    super_node_set: Set[int] = set()
    for ix in super_x_ix:
        for iy in range(len(y_lines) - 1):
            a = grid_idx[(ix, iy)]
            b = grid_idx[(ix, iy + 1)]
            if try_add_local_edge(a, b, "collector"):
                super_node_set.add(a)
                super_node_set.add(b)
    for iy in super_y_ix:
        for ix in range(len(x_lines) - 1):
            a = grid_idx[(ix, iy)]
            b = grid_idx[(ix + 1, iy)]
            if try_add_local_edge(a, b, "collector"):
                super_node_set.add(a)
                super_node_set.add(b)

    super_nodes = list(super_node_set)
    if super_nodes:
        for access in list(access_indices):
            nearest_super = sorted(super_nodes, key=lambda idx: math.dist(nodes[idx], nodes[access]))[:12]
            for target in nearest_super:
                if math.dist(nodes[access], nodes[target]) <= 300.0 and try_add_local_edge(access, target, "collector"):
                    break

    near_super_x: Set[int] = set()
    for ix in super_x_ix:
        near_super_x.update((ix - 1, ix, ix + 1))
    near_super_y: Set[int] = set()
    for iy in super_y_ix:
        near_super_y.update((iy - 1, iy, iy + 1))

    h_keep = clamp((0.78 + 0.12 * grid_weight) * (0.76 + 0.40 * density_t), 0.30, 0.99)
    v_keep = clamp((0.78 + 0.12 * grid_weight) * (0.76 + 0.40 * density_t), 0.30, 0.99)
    h_keep *= 0.82 + 0.28 * core_t
    v_keep *= 0.82 + 0.28 * core_t
    diag_keep = 0.02 + 0.05 * (1.0 - grid_weight)
    for ix in range(len(x_lines)):
        for iy in range(len(y_lines)):
            a = grid_idx[(ix, iy)]
            kx = x_lines[ix][0]
            ky = y_lines[iy][0]
            cell_rng = random.Random(stable_mix(global_seed, 916, kx, ky))
            block_noise = cell_rng.random()
            h_local_keep = h_keep * (0.62 if block_noise > 0.82 else 1.0)
            v_local_keep = v_keep * (0.62 if block_noise < 0.18 else 1.0)
            a_land = node_land.get(a, get_land(nodes[a][0], nodes[a][1]))
            h_local_keep *= (0.35 + 0.65 * a_land)
            v_local_keep *= (0.35 + 0.65 * a_land)
            if ix not in near_super_x and iy not in near_super_y:
                h_local_keep *= 0.76
                v_local_keep *= 0.76

            if ix + 1 < len(x_lines) and cell_rng.random() < h_local_keep:
                edge_class: RoadClass = "collector" if iy in super_y_ix and cell_rng.random() < 0.4 else "residential"
                try_add_local_edge(a, grid_idx[(ix + 1, iy)], edge_class)
            if iy + 1 < len(y_lines) and cell_rng.random() < v_local_keep:
                edge_class = "collector" if ix in super_x_ix and cell_rng.random() < 0.4 else "residential"
                try_add_local_edge(a, grid_idx[(ix, iy + 1)], edge_class)
            if ix + 2 < len(x_lines) and cell_rng.random() < 0.04:
                try_add_local_edge(a, grid_idx[(ix + 2, iy)], "collector" if iy in near_super_y else "residential")
            if iy + 2 < len(y_lines) and cell_rng.random() < 0.04:
                try_add_local_edge(a, grid_idx[(ix, iy + 2)], "collector" if ix in near_super_x else "residential")
            if ix + 1 < len(x_lines) and iy + 1 < len(y_lines) and cell_rng.random() < diag_keep:
                try_add_local_edge(a, grid_idx[(ix + 1, iy + 1)])
            if ix + 1 < len(x_lines) and iy - 1 >= 0 and cell_rng.random() < diag_keep:
                try_add_local_edge(a, grid_idx[(ix + 1, iy - 1)])

    organic_paths = int((10 + organic_weight * 18) * (0.62 + 0.48 * density_t) * (0.75 + 0.55 * core_t))
    source_pool = list(grid_nodes)
    for _ in range(organic_paths):
        if source_pool and rng.random() < 0.85:
            prev = rng.choice(source_pool)
        else:
            start = (rng.uniform(min_x, max_x), rng.uniform(min_y, max_y))
            prev = ensure_node(nodes, node_lookup, start)
            source_pool.append(prev)
            if prev not in node_land:
                node_land[prev] = get_land(start[0], start[1])

        heading = rng.uniform(0, math.tau)
        steps = rng.randint(4, 9)
        for _ in range(steps):
            length = rng.uniform(10, 24)
            heading += rng.uniform(-organic_curvature, organic_curvature)
            px, py = nodes[prev]
            nx = clamp(px + math.cos(heading) * length, min_x, max_x)
            ny = clamp(py + math.sin(heading) * length, min_y, max_y)
            if math.dist((px, py), (nx, ny)) < 8:
                continue
            nxt = ensure_node(nodes, node_lookup, (nx, ny))
            if nxt not in node_land:
                node_land[nxt] = get_land(nx, ny)
            if try_add_local_edge(prev, nxt):
                source_pool.append(nxt)
                prev = nxt

            if grid_nodes and rng.random() < 0.24:
                probe = rng.choice(grid_nodes)
                if math.dist(nodes[prev], nodes[probe]) < 34:
                    try_add_local_edge(prev, probe)

    local_candidates = list(set(grid_nodes + source_pool + super_nodes))
    for access in access_indices:
        if not local_candidates:
            break
        nearest = sorted(local_candidates, key=lambda idx: math.dist(nodes[idx], nodes[access]))[: max(6, int(6 + 4 * density_t))]
        for target in nearest:
            if target == access:
                continue
            if math.dist(nodes[access], nodes[target]) > 220:
                continue
            if try_add_local_edge(access, target, "collector"):
                break

    # Fill ring interiors with dense orthogonal streets.
    for ring_nodes in ring_nodes_by_ring:
        if len(ring_nodes) < 6:
            continue
        ring_cx = sum(nodes[n][0] for n in ring_nodes) / len(ring_nodes)
        ring_cy = sum(nodes[n][1] for n in ring_nodes) / len(ring_nodes)
        ring_radius = sum(math.dist(nodes[n], (ring_cx, ring_cy)) for n in ring_nodes) / len(ring_nodes)

        interior_cells: List[Tuple[int, int]] = []
        for ix in range(len(x_lines)):
            for iy in range(len(y_lines)):
                idx = grid_idx[(ix, iy)]
                if math.dist(nodes[idx], (ring_cx, ring_cy)) < ring_radius * 0.76:
                    interior_cells.append((ix, iy))

        interior_set = set(interior_cells)
        interior_nodes: List[int] = []
        for ix, iy in interior_cells:
            a = grid_idx[(ix, iy)]
            interior_nodes.append(a)
            if (ix + 1, iy) in interior_set and rng.random() < 0.92:
                try_add_local_edge(a, grid_idx[(ix + 1, iy)], "collector")
            if (ix, iy + 1) in interior_set and rng.random() < 0.92:
                try_add_local_edge(a, grid_idx[(ix, iy + 1)], "collector")
            if (ix + 1, iy + 1) in interior_set and rng.random() < 0.06:
                try_add_local_edge(a, grid_idx[(ix + 1, iy + 1)])

        if interior_nodes:
            gate_stride = max(1, len(ring_nodes) // 4)
            for gate in ring_nodes[::gate_stride][:4]:
                target = min(interior_nodes, key=lambda idx: math.dist(nodes[idx], nodes[gate]))
                if math.dist(nodes[gate], nodes[target]) <= ring_radius * 0.62:
                    try_add_local_edge(gate, target, "collector")

    local_boundary_indices: List[int] = []
    for point in get_local_boundary_points(global_seed, cx, cy):
        b_idx = ensure_node(nodes, node_lookup, point)
        local_boundary_indices.append(b_idx)

    local_hubs = list(set(local_candidates + list(access_indices)))
    for b_idx in local_boundary_indices:
        if not local_hubs:
            break
        target = min(local_hubs, key=lambda idx: math.dist(nodes[idx], nodes[b_idx]))
        if math.dist(nodes[b_idx], nodes[target]) < 320:
            try_add_local_edge(b_idx, target, "collector")

    # Feeder enforcement: each meaningful local component should connect into
    # the major network via at least one collector link.
    highway_node_set = set(highway_nodes)
    feeder_max_dist = (340.0 + 120.0 * clamp(local_density / 100.0, 0.4, 1.6)) * (0.86 + 0.32 * core_t)
    for _ in range(3):
        comps = local_components(local_edges)
        changed = False
        for comp in comps:
            if comp & highway_node_set:
                continue
            if len(comp) < 10:
                continue

            sources = sorted(list(comp), key=lambda idx: (math.dist(nodes[idx], chunk_center), idx))
            source_budget = sources[: min(24, len(sources))]
            feeder_candidates: List[Tuple[float, int, int]] = []
            for a in source_budget:
                nearest_highways = sorted(highway_nodes, key=lambda b: (math.dist(nodes[a], nodes[b]), b))[:12]
                for b in nearest_highways:
                    d = math.dist(nodes[a], nodes[b])
                    if d <= feeder_max_dist:
                        feeder_candidates.append((d, a, b))
            feeder_candidates.sort(key=lambda t: t[0])
            for _, a, b in feeder_candidates[:64]:
                if try_add_local_edge(a, b, "collector"):
                    changed = True
                    break
        if not changed:
            break

    for _ in range(8):
        comps = local_components(local_edges)
        if len(comps) <= 1:
            break
        anchored = [comp for comp in comps if comp & access_indices]
        main_comp = max(anchored, key=len) if anchored else max(comps, key=len)
        pending = [comp for comp in comps if comp != main_comp]
        changed = False
        for comp in pending:
            bridge_candidates: List[Tuple[float, int, int]] = []
            for a in comp:
                for b in main_comp:
                    d = math.dist(nodes[a], nodes[b])
                    if d <= 360:
                        bridge_candidates.append((d, a, b))
            bridge_candidates.sort(key=lambda t: t[0])
            connected = False
            for _, a, b in bridge_candidates[:40]:
                if try_add_local_edge(a, b, "collector"):
                    connected = True
                    changed = True
                    break
            if not connected:
                if len(comp) >= 12:
                    continue
                kept_edges: List[Edge] = []
                kept_set: Set[Edge] = set()
                for a, b in local_edges:
                    if a in comp and b in comp:
                        continue
                    kept_edges.append((a, b))
                    kept_set.add((a, b))
                local_edges[:] = kept_edges
                local_edge_set.clear()
                local_edge_set.update(kept_set)
                rebuild_local_degree()
                changed = True
        if not changed:
            break

    rail_strength_t = clamp(rail_strength / 100.0, 0.0, 1.0)
    station_density_t = clamp(station_density / 100.0, 0.0, 1.0)
    rail_edges: List[Edge] = []
    rail_edge_set: Set[Edge] = set()
    rail_edge_class: Dict[Edge, RailClass] = {}
    side_rail_boundary: Dict[str, List[int]] = {"W": [], "E": [], "N": [], "S": []}

    for t in rail_boundary_anchors(global_seed, "v", cx, cy):
        side_rail_boundary["W"].append(ensure_node(nodes, node_lookup, (x0, y0 + t * CHUNK_SIZE)))
    for t in rail_boundary_anchors(global_seed, "v", cx + 1, cy):
        side_rail_boundary["E"].append(ensure_node(nodes, node_lookup, (x1, y0 + t * CHUNK_SIZE)))
    for t in rail_boundary_anchors(global_seed, "h", cy, cx):
        side_rail_boundary["N"].append(ensure_node(nodes, node_lookup, (x0 + t * CHUNK_SIZE, y0)))
    for t in rail_boundary_anchors(global_seed, "h", cy + 1, cx):
        side_rail_boundary["S"].append(ensure_node(nodes, node_lookup, (x0 + t * CHUNK_SIZE, y1)))

    def pick_rail_anchor(side: str, lane_id: int, target_t: float) -> int:
        anchors = side_rail_boundary[side]
        if not anchors:
            return center_idx
        if side in ("W", "E"):
            target_y = y0 + target_t * CHUNK_SIZE
            return min(anchors, key=lambda idx: abs(nodes[idx][1] - target_y))
        target_x = x0 + target_t * CHUNK_SIZE
        return min(anchors, key=lambda idx: abs(nodes[idx][0] - target_x))

    def rail_crossing_blocked(a: int, b: int, allow_major_crossings: bool = False) -> bool:
        a_pt = nodes[a]
        b_pt = nodes[b]
        for h1, h2 in highway_edges:
            if a in (h1, h2) or b in (h1, h2):
                continue
            if not segments_intersect(a_pt, b_pt, nodes[h1], nodes[h2]):
                continue
            highway_key = (h1, h2) if h1 < h2 else (h2, h1)
            if highway_key in motorway_edge_set and not allow_major_crossings:
                return True
            if allow_major_crossings:
                continue
            pass_token = stable_mix(
                global_seed,
                2400,
                min(a, b),
                max(a, b),
                min(h1, h2),
                max(h1, h2),
            ) % 100
            if pass_token >= 20:
                return True
        return False

    def add_rail_edge(
        a: int,
        b: int,
        rail_class: RailClass,
        allow_major_crossings: bool = False,
    ) -> bool:
        if a == b:
            return False
        if math.dist(nodes[a], nodes[b]) < 30.0:
            return False
        if rail_crossing_blocked(a, b, allow_major_crossings=allow_major_crossings):
            return False
        if not add_edge(rail_edges, rail_edge_set, a, b):
            return False
        key = (a, b) if a < b else (b, a)
        rail_edge_class[key] = rail_class
        return True

    def remove_rail_edge(a: int, b: int) -> None:
        key = (a, b) if a < b else (b, a)
        rail_edge_set.discard(key)
        rail_edge_class.pop(key, None)
        if key in rail_edges:
            rail_edges.remove(key)

    def add_regional_polyline(poly_nodes: List[int]) -> None:
        if len(poly_nodes) < 2:
            return
        added: List[Tuple[int, int]] = []
        for i in range(len(poly_nodes) - 1):
            u = poly_nodes[i]
            v = poly_nodes[i + 1]
            if add_rail_edge(u, v, "regional_rail", allow_major_crossings=True):
                added.append((u, v))
                continue
            for ru, rv in added:
                remove_rail_edge(ru, rv)
            add_rail_edge(poly_nodes[0], poly_nodes[-1], "regional_rail", allow_major_crossings=True)
            return

    def rail_components_for_class(target_class: RailClass) -> List[Set[int]]:
        adjacency: Dict[int, Set[int]] = {}
        for a, b in rail_edges:
            key = (a, b) if a < b else (b, a)
            if rail_edge_class.get(key) != target_class:
                continue
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)
        comps: List[Set[int]] = []
        seen: Set[int] = set()
        for start in adjacency:
            if start in seen:
                continue
            stack = [start]
            seen.add(start)
            comp: Set[int] = set()
            while stack:
                cur = stack.pop()
                comp.add(cur)
                for nxt in adjacency.get(cur, set()):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            comps.append(comp)
        return comps

    def enforce_connected_regional_backbone() -> None:
        for _ in range(5):
            comps = rail_components_for_class("regional_rail")
            if len(comps) <= 1:
                return
            main = max(comps, key=len)
            changed = False
            main_nodes = sorted(main, key=lambda idx: (nodes[idx][0], nodes[idx][1]))
            for comp in [c for c in comps if c is not main]:
                comp_nodes = sorted(comp, key=lambda idx: (nodes[idx][0], nodes[idx][1]))
                bridge_candidates: List[Tuple[float, int, int]] = []
                for a in comp_nodes[: min(28, len(comp_nodes))]:
                    nearest = sorted(main_nodes, key=lambda b: math.dist(nodes[a], nodes[b]))[:10]
                    for b in nearest:
                        d = math.dist(nodes[a], nodes[b])
                        if d <= CHUNK_SIZE * 0.95:
                            bridge_candidates.append((d, a, b))
                bridge_candidates.sort(key=lambda t: t[0])
                for _, a, b in bridge_candidates[:60]:
                    if add_rail_edge(a, b, "regional_rail", allow_major_crossings=True):
                        main.update(comp)
                        main_nodes = sorted(main, key=lambda idx: (nodes[idx][0], nodes[idx][1]))
                        changed = True
                        break
            if not changed:
                return

    def connect_regional_through(side_a: str, side_b: str, lane_id: int, lane_t: float) -> None:
        a = pick_rail_anchor(side_a, lane_id, lane_t)
        b = pick_rail_anchor(side_b, lane_id, lane_t)
        # Prefer long straight rail trunks for a realistic corridor feel.
        if add_rail_edge(a, b, "regional_rail", allow_major_crossings=True):
            return
        ax, ay = nodes[a]
        bx, by = nodes[b]
        dx = bx - ax
        dy = by - ay
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            return
        nx = -dy / seg_len
        ny = dx / seg_len
        bend_rng = random.Random(stable_mix(global_seed, 2410, cx, cy, lane_id))
        bend = bend_rng.uniform(-CHUNK_SIZE * 0.03, CHUNK_SIZE * 0.03)
        bend2 = bend_rng.uniform(-CHUNK_SIZE * 0.015, CHUNK_SIZE * 0.015)
        p1 = ensure_node(
            nodes,
            node_lookup,
            (
                clamp(ax + dx * 0.22 + nx * (bend * 0.85), x0 + 20.0, x1 - 20.0),
                clamp(ay + dy * 0.22 + ny * (bend * 0.85), y0 + 20.0, y1 - 20.0),
            ),
        )
        p2 = ensure_node(
            nodes,
            node_lookup,
            (
                clamp(ax + dx * 0.50 + nx * bend2, x0 + 20.0, x1 - 20.0),
                clamp(ay + dy * 0.50 + ny * bend2, y0 + 20.0, y1 - 20.0),
            ),
        )
        p3 = ensure_node(
            nodes,
            node_lookup,
            (
                clamp(ax + dx * 0.78 - nx * (bend * 0.70), x0 + 20.0, x1 - 20.0),
                clamp(ay + dy * 0.78 - ny * (bend * 0.70), y0 + 20.0, y1 - 20.0),
            ),
        )
        add_regional_polyline([a, p1, p2, p3, b])

    macro_rcx = cx // 5
    macro_rcy = cy // 5
    rail_axis = stable_mix(global_seed, 2420, macro_rcx, macro_rcy) % 2
    if rail_axis == 0:
        lane_t = 0.16 + 0.68 * ((stable_mix(global_seed, 2421, 1, cy) % 1000) / 999.0)
        connect_regional_through("W", "E", 1, lane_t)
        secondary_sides = ("N", "S")
    else:
        lane_t = 0.16 + 0.68 * ((stable_mix(global_seed, 2421, 2, cx) % 1000) / 999.0)
        connect_regional_through("N", "S", 1, lane_t)
        secondary_sides = ("W", "E")

    if (stable_mix(global_seed, 2422, macro_rcx, macro_rcy) % 100) < int(30 + rail_strength_t * 55):
        lane_t2 = 0.14 + 0.72 * ((stable_mix(global_seed, 2423, cx, cy) % 1000) / 999.0)
        if abs(lane_t2 - lane_t) < 0.16:
            lane_t2 = clamp(lane_t2 + (0.22 if lane_t2 < 0.5 else -0.22), 0.12, 0.88)
        connect_regional_through(secondary_sides[0], secondary_sides[1], 2, lane_t2)

    regional_nodes: Set[int] = set()
    for a, b in rail_edges:
        key = (a, b) if a < b else (b, a)
        if rail_edge_class.get(key) == "regional_rail":
            regional_nodes.add(a)
            regional_nodes.add(b)

    # Hub fan-out should be rare and macro-scale, not every chunk.
    central_rail_hub: int | None = None
    hub_cell = 8
    hub_macro_x = math.floor(cx / hub_cell)
    hub_macro_y = math.floor(cy / hub_cell)
    hub_cx = hub_macro_x * hub_cell + (stable_mix(global_seed, 2430, hub_macro_x, hub_macro_y) % hub_cell)
    hub_cy = hub_macro_y * hub_cell + (stable_mix(global_seed, 2431, hub_macro_x, hub_macro_y) % hub_cell)
    is_hub_chunk = (cx == hub_cx and cy == hub_cy and rail_strength_t >= 0.35)

    if is_hub_chunk:
        hub_rng = random.Random(stable_mix(global_seed, 2432, hub_macro_x, hub_macro_y))
        hub_x = clamp(chunk_center[0] + hub_rng.uniform(-CHUNK_SIZE * 0.06, CHUNK_SIZE * 0.06), x0 + 90.0, x1 - 90.0)
        hub_y = clamp(chunk_center[1] + hub_rng.uniform(-CHUNK_SIZE * 0.06, CHUNK_SIZE * 0.06), y0 + 90.0, y1 - 90.0)
        central_rail_hub = ensure_node(nodes, node_lookup, (hub_x, hub_y))

        regional_sorted = sorted(list(regional_nodes), key=lambda idx: (math.dist(nodes[idx], nodes[central_rail_hub]), idx))
        hub_link_budget = 2 + int(round(rail_strength_t * 3.0))
        linked = 0
        for idx in regional_sorted:
            if idx == central_rail_hub:
                continue
            d = math.dist(nodes[idx], nodes[central_rail_hub])
            if d < 120.0 or d > 920.0:
                continue
            if add_rail_edge(central_rail_hub, idx, "regional_rail", allow_major_crossings=True):
                linked += 1
                if linked >= hub_link_budget:
                    break
        if linked == 0 and regional_sorted:
            add_rail_edge(central_rail_hub, regional_sorted[0], "regional_rail", allow_major_crossings=True)

        spoke_targets = list(set(local_hubs + local_boundary_indices + list(access_indices)))
        spoke_targets = [idx for idx in spoke_targets if idx != central_rail_hub and idx not in regional_nodes]
        spoke_targets.sort(key=lambda idx: stable_mix(global_seed, 2433, cx, cy, idx))
        spoke_budget = 3 + int(round(rail_strength_t * 3.0))
        used_angles: List[float] = []
        for idx in spoke_targets:
            if spoke_budget <= 0:
                break
            d = math.dist(nodes[idx], nodes[central_rail_hub])
            if d < 220.0 or d > 860.0:
                continue
            dx = nodes[idx][0] - nodes[central_rail_hub][0]
            dy = nodes[idx][1] - nodes[central_rail_hub][1]
            ang = math.atan2(dy, dx)
            too_close = False
            for a in used_angles:
                da = abs(ang - a)
                da = min(da, math.tau - da)
                if da < 0.78:
                    too_close = True
                    break
            if too_close:
                continue
            if add_rail_edge(central_rail_hub, idx, "commuter_rail"):
                used_angles.append(ang)
                spoke_budget -= 1
    else:
        # Non-hub chunks: only light feeders into existing trunks.
        feeder_count = 1 + int(round(rail_strength_t * 2.0))
        feeder_targets = list(set(local_hubs + local_boundary_indices + list(access_indices)))
        feeder_targets.sort(key=lambda idx: (nodes[idx][0], nodes[idx][1], idx))
        regional_sorted = sorted(list(regional_nodes))
        for fidx in range(feeder_count):
            if not regional_sorted or not feeder_targets:
                break
            src = regional_sorted[stable_mix(global_seed, 2434, cx, cy, fidx) % len(regional_sorted)]
            desired = 180.0 + 260.0 * ((stable_mix(global_seed, 2435, cx, cy, fidx) % 1000) / 999.0)
            candidates = sorted(feeder_targets, key=lambda n: abs(math.dist(nodes[src], nodes[n]) - desired))
            for cand in candidates[:18]:
                d = math.dist(nodes[src], nodes[cand])
                if 140.0 <= d <= 520.0 and add_rail_edge(src, cand, "commuter_rail"):
                    break

    # Hard invariant: keep one connected regional backbone.
    enforce_connected_regional_backbone()

    # Ensure commuter components attach to regional network or get pruned if tiny.
    rail_adj: Dict[int, Set[int]] = {}
    for a, b in rail_edges:
        rail_adj.setdefault(a, set()).add(b)
        rail_adj.setdefault(b, set()).add(a)
    rail_comps: List[Set[int]] = []
    seen_nodes: Set[int] = set()
    for start in rail_adj:
        if start in seen_nodes:
            continue
        stack = [start]
        comp: Set[int] = set()
        seen_nodes.add(start)
        while stack:
            cur = stack.pop()
            comp.add(cur)
            for nxt in rail_adj.get(cur, set()):
                if nxt not in seen_nodes:
                    seen_nodes.add(nxt)
                    stack.append(nxt)
        rail_comps.append(comp)

    for comp in rail_comps:
        comp_edges = [e for e in rail_edges if e[0] in comp and e[1] in comp]
        comp_has_regional = any(
            rail_edge_class.get((a, b) if a < b else (b, a)) == "regional_rail" for a, b in comp_edges
        )
        if comp_has_regional:
            continue
        if not regional_nodes:
            for a, b in list(comp_edges):
                remove_rail_edge(a, b)
            continue
        source = min(comp, key=lambda idx: math.dist(nodes[idx], chunk_center))
        target = min(regional_nodes, key=lambda idx: math.dist(nodes[idx], nodes[source]))
        connected = False
        if math.dist(nodes[source], nodes[target]) <= 430.0:
            connected = add_rail_edge(source, target, "commuter_rail")
        if not connected:
            for a, b in list(comp_edges):
                remove_rail_edge(a, b)

    rail_node_degree: Dict[int, int] = {}
    rail_node_classes: Dict[int, Set[RailClass]] = {}
    for a, b in rail_edges:
        key = (a, b) if a < b else (b, a)
        rclass = rail_edge_class.get(key, "commuter_rail")
        rail_node_degree[a] = rail_node_degree.get(a, 0) + 1
        rail_node_degree[b] = rail_node_degree.get(b, 0) + 1
        rail_node_classes.setdefault(a, set()).add(rclass)
        rail_node_classes.setdefault(b, set()).add(rclass)

    boundary_rail_nodes = set(side_rail_boundary["W"] + side_rail_boundary["E"] + side_rail_boundary["N"] + side_rail_boundary["S"])
    stations: List[Station] = []
    station_nodes: Set[int] = set()

    def station_id_for(node_idx: int, tier: str) -> int:
        x, y = nodes[node_idx]
        tier_flag = 1 if tier == "regional_hub" else 2
        return stable_mix(global_seed, 2450, int(round(x)), int(round(y)), tier_flag)

    def add_station(node_idx: int, tier: str, min_spacing: float) -> None:
        if node_idx in station_nodes:
            return
        for existing_idx, _, _ in stations:
            if math.dist(nodes[node_idx], nodes[existing_idx]) < min_spacing:
                return
        station_nodes.add(node_idx)
        stations.append((node_idx, tier, station_id_for(node_idx, tier)))

    if central_rail_hub is not None:
        add_station(central_rail_hub, "regional_hub", min_spacing=0.0)

    for node_idx in sorted(rail_node_degree.keys()):
        deg = rail_node_degree[node_idx]
        classes = rail_node_classes.get(node_idx, set())
        regional = "regional_rail" in classes
        local = "commuter_rail" in classes
        if regional and (deg >= 3 or (node_idx in boundary_rail_nodes and deg >= 2)):
            keep = 30 + int(65 * station_density_t)
            if (stable_mix(global_seed, 2451, node_idx) % 100) < keep:
                add_station(node_idx, "regional_hub", min_spacing=220.0 - 80.0 * station_density_t)
        elif local:
            keep = 8 + int(60 * station_density_t)
            if (stable_mix(global_seed, 2452, node_idx) % 100) < keep:
                add_station(node_idx, "local_stop", min_spacing=140.0 - 55.0 * station_density_t)

    classed_highways: List[ClassedEdge] = []
    for a, b in highway_edges:
        edge = (a, b) if a < b else (b, a)
        road_class: RoadClass = "motorway" if edge in motorway_edge_set else "arterial"
        classed_highways.append((a, b, road_class))
    classed_locals: List[ClassedEdge] = [(a, b, local_edge_class.get((a, b) if a < b else (b, a), "residential")) for a, b in local_edges]
    classed_rails: List[ClassedRailEdge] = [
        (a, b, rail_edge_class.get((a, b) if a < b else (b, a), "commuter_rail")) for a, b in rail_edges
    ]
    return nodes, classed_highways, classed_locals, classed_rails, stations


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
    visible = get_visible_chunks(width, height, zoom, offset_x, offset_y)
    center_world = screen_to_world(width * 0.5, (UI_HEIGHT + height) * 0.5, zoom, offset_x, offset_y)
    center_cx, center_cy = chunk_coords_for_world(center_world[0], center_world[1])
    missing = [coord for coord in visible if coord not in chunk_cache]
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
    return visible


def prune_far_chunks(
    chunk_cache: Dict[Tuple[int, int], ChunkData],
    width: int,
    height: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
) -> None:
    center_world = screen_to_world(width * 0.5, (UI_HEIGHT + height) * 0.5, zoom, offset_x, offset_y)
    center_cx, center_cy = chunk_coords_for_world(center_world[0], center_world[1])
    to_delete: List[Tuple[int, int]] = []
    for tx, ty in chunk_cache:
        if max(abs(tx - center_cx), abs(ty - center_cy)) > MAX_CHUNK_RADIUS:
            to_delete.append((tx, ty))
    for key in to_delete:
        del chunk_cache[key]
