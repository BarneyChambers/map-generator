import math
from typing import Dict, List, Optional, Set, Tuple

from .config import Node, RoadClass
from .generation_locals import point_segment_distance, segment_within_distance
from .generation_types import ConstraintContext, WaterChannel, WaterProfile, WaterSegment
from .geometry import clamp, stable_mix

_WATER_FEATURE_CACHE: Dict[Tuple[int, int, int], List[WaterChannel]] = {}
_WATER_SEGMENT_INDEX_CACHE: Dict[
    Tuple[int, int, int], Tuple[float, Dict[Tuple[int, int], List[WaterSegment]], List[WaterSegment]]
] = {}
_BRIDGE_NODE_CACHE: Dict[Tuple[int, int, int], List[Node]] = {}
_BRIDGE_NODE_INDEX_CACHE: Dict[Tuple[int, int, int], Tuple[float, Dict[Tuple[int, int], List[Node]], List[Node]]] = {}
_BRIDGE_NODE_TANGENT_CACHE: Dict[Tuple[int, int, int], Dict[Tuple[int, int], Node]] = {}


def _noise_1d(global_seed: int, salt: int, x: float, scale: float) -> float:
    t = x / scale
    i0 = math.floor(t)
    i1 = i0 + 1
    frac = t - i0
    n0 = ((stable_mix(global_seed, salt, i0) & 0xFFFF) / 65535.0) * 2.0 - 1.0
    n1 = ((stable_mix(global_seed, salt, i1) & 0xFFFF) / 65535.0) * 2.0 - 1.0
    s = frac * frac * (3.0 - 2.0 * frac)
    return n0 + (n1 - n0) * s


def _river_complexity_t(river_complexity: int) -> float:
    return clamp(river_complexity / 100.0, 0.0, 1.0)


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
    if candidates:
        candidates = list(set(candidates))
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
    if candidates:
        candidates = list(set(candidates))
    if not candidates:
        candidates = all_segments
    for ax, ay, bx, by, local_w in candidates:
        if segment_within_distance(a, b, (ax, ay), (bx, by), local_w * 0.85):
            return True
    return False


def get_bridge_nodes(global_seed: int, river_rarity: int, river_complexity: int) -> List[Node]:
    key = (global_seed, max(0, min(100, river_rarity)), max(0, min(100, river_complexity)))
    cached = _BRIDGE_NODE_CACHE.get(key)
    if cached is not None:
        return cached
    channels = get_water_features(global_seed, river_rarity, river_complexity)
    c_t = _river_complexity_t(river_complexity)
    spacing = 1500.0 * (1.0 + 0.45 * c_t)
    snap = 60.0
    points: List[Node] = []
    seen: Set[Tuple[int, int]] = set()
    tangents: Dict[Tuple[int, int], Node] = {}
    for ch_idx, (pts, _half_w, kind) in enumerate(channels):
        if len(pts) < 2:
            continue
        keep_rate = 62 if kind == 0 else (42 if kind == 1 else 24)
        next_mark = spacing * (0.45 + 0.4 * ((stable_mix(global_seed, 1605, ch_idx) % 1000) / 999.0))
        covered = 0.0
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            seg_len = math.dist((ax, ay), (bx, by))
            if seg_len < 1e-6:
                continue
            while covered + seg_len >= next_mark:
                t = (next_mark - covered) / seg_len
                px = ax + (bx - ax) * t
                py = ay + (by - ay) * t
                token = stable_mix(global_seed, 1606, ch_idx, int(next_mark))
                if token % 100 < keep_rate:
                    sx = int(round(px / snap))
                    sy = int(round(py / snap))
                    key_xy = (sx, sy)
                    if key_xy not in seen:
                        tx = bx - ax
                        ty = by - ay
                        tlen = math.hypot(tx, ty)
                        if tlen < 1e-6:
                            tx, ty = 1.0, 0.0
                        else:
                            tx, ty = tx / tlen, ty / tlen
                        seen.add(key_xy)
                        points.append((sx * snap, sy * snap))
                        tangents[key_xy] = (tx, ty)
                next_mark += spacing * (0.92 + 0.22 * ((token >> 8) % 1000) / 999.0)
            covered += seg_len
    _BRIDGE_NODE_CACHE[key] = points
    _BRIDGE_NODE_TANGENT_CACHE[key] = tangents
    return points


def _bridge_node_index(
    global_seed: int,
    river_rarity: int,
    river_complexity: int,
) -> Tuple[float, Dict[Tuple[int, int], List[Node]], List[Node]]:
    key = (global_seed, max(0, min(100, river_rarity)), max(0, min(100, river_complexity)))
    cached = _BRIDGE_NODE_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    nodes = get_bridge_nodes(global_seed, river_rarity, river_complexity)
    cell_size = 900.0
    bins: Dict[Tuple[int, int], List[Node]] = {}
    for x, y in nodes:
        ix = math.floor(x / cell_size)
        iy = math.floor(y / cell_size)
        bins.setdefault((ix, iy), []).append((x, y))
    out = (cell_size, bins, nodes)
    _BRIDGE_NODE_INDEX_CACHE[key] = out
    return out


def build_constraint_context(global_seed: int, river_rarity: int, river_complexity: int) -> ConstraintContext:
    r = max(0, min(100, river_rarity))
    c = max(0, min(100, river_complexity))
    water_cell_size, water_bins, water_segments = _water_segment_index(global_seed, r, c)
    bridge_cell_size, bridge_bins, bridge_nodes = _bridge_node_index(global_seed, r, c)
    key = (global_seed, r, c)
    tangents = _BRIDGE_NODE_TANGENT_CACHE.get(key)
    if tangents is None:
        get_bridge_nodes(global_seed, r, c)
        tangents = _BRIDGE_NODE_TANGENT_CACHE.get(key, {})
    return ConstraintContext(
        global_seed=global_seed,
        river_rarity=r,
        river_complexity=c,
        water_cell_size=water_cell_size,
        water_bins=water_bins,
        water_segments=water_segments,
        bridge_cell_size=bridge_cell_size,
        bridge_bins=bridge_bins,
        bridge_nodes=bridge_nodes,
        bridge_tangents=tangents,
    )


def ctx_sample_river_metrics(ctx: ConstraintContext, x: float, y: float) -> Tuple[float, float]:
    if not ctx.water_segments:
        return float("inf"), 0.0
    cx = math.floor(x / ctx.water_cell_size)
    cy = math.floor(y / ctx.water_cell_size)
    candidates: List[WaterSegment] = []
    for ix in range(cx - 1, cx + 2):
        for iy in range(cy - 1, cy + 2):
            candidates.extend(ctx.water_bins.get((ix, iy), []))
    if candidates:
        candidates = list(set(candidates))
    if not candidates:
        candidates = ctx.water_segments
    best_edge = float("inf")
    best_width = 0.0
    for ax, ay, bx, by, local_width in candidates:
        d = _point_to_segment_distance(x, y, ax, ay, bx, by)
        edge = d - local_width
        if edge < best_edge:
            best_edge = edge
            best_width = local_width
    return best_edge, max(12.0, best_width)


def ctx_edge_crosses_river(ctx: ConstraintContext, a: Node, b: Node) -> bool:
    if not ctx.water_segments:
        return False
    min_x = min(a[0], b[0]) - 140.0
    max_x = max(a[0], b[0]) + 140.0
    min_y = min(a[1], b[1]) - 140.0
    max_y = max(a[1], b[1]) + 140.0
    ix0 = math.floor(min_x / ctx.water_cell_size)
    ix1 = math.floor(max_x / ctx.water_cell_size)
    iy0 = math.floor(min_y / ctx.water_cell_size)
    iy1 = math.floor(max_y / ctx.water_cell_size)
    candidates: List[WaterSegment] = []
    for ix in range(ix0, ix1 + 1):
        for iy in range(iy0, iy1 + 1):
            candidates.extend(ctx.water_bins.get((ix, iy), []))
    if candidates:
        candidates = list(set(candidates))
    if not candidates:
        candidates = ctx.water_segments
    for ax, ay, bx, by, local_w in candidates:
        if segment_within_distance(a, b, (ax, ay), (bx, by), local_w * 0.85):
            return True
    return False


def bridge_tangent_for_node(
    global_seed: int,
    bridge_node: Node,
    river_rarity: int,
    river_complexity: int,
) -> Node:
    key = (global_seed, max(0, min(100, river_rarity)), max(0, min(100, river_complexity)))
    tangents = _BRIDGE_NODE_TANGENT_CACHE.get(key)
    if tangents is None:
        get_bridge_nodes(global_seed, river_rarity, river_complexity)
        tangents = _BRIDGE_NODE_TANGENT_CACHE.get(key, {})
    k = (int(round(bridge_node[0])), int(round(bridge_node[1])))
    return tangents.get(k, (1.0, 0.0))


def ctx_bridge_tangent_for_node(ctx: ConstraintContext, bridge_node: Node) -> Node:
    k = (int(round(bridge_node[0])), int(round(bridge_node[1])))
    return ctx.bridge_tangents.get(k, (1.0, 0.0))


def bridge_node_for_crossing(
    global_seed: int,
    a: Node,
    b: Node,
    river_rarity: int,
    river_complexity: int,
    road_class: RoadClass = "collector",
    ctx: Optional[ConstraintContext] = None,
) -> Optional[Node]:
    if ctx is None:
        ctx = build_constraint_context(global_seed, river_rarity, river_complexity)
    c_t = _river_complexity_t(river_complexity)
    threshold = 230.0 * (1.0 - 0.25 * c_t)
    cell_size, bins, all_nodes = ctx.bridge_cell_size, ctx.bridge_bins, ctx.bridge_nodes
    tangents = ctx.bridge_tangents
    if not all_nodes:
        return None
    mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
    _river_edge, river_w = ctx_sample_river_metrics(ctx, mid[0], mid[1])
    seg_len = math.dist(a, b)
    rdx = b[0] - a[0]
    rdy = b[1] - a[1]
    rlen = math.hypot(rdx, rdy)
    if rlen < 1e-6:
        return None
    rdx, rdy = rdx / rlen, rdy / rlen
    if seg_len > max(340.0, river_w * 8.5):
        return None
    min_x = min(a[0], b[0]) - threshold
    max_x = max(a[0], b[0]) + threshold
    min_y = min(a[1], b[1]) - threshold
    max_y = max(a[1], b[1]) + threshold
    ix0 = math.floor(min_x / cell_size)
    ix1 = math.floor(max_x / cell_size)
    iy0 = math.floor(min_y / cell_size)
    iy1 = math.floor(max_y / cell_size)
    candidates: List[Node] = []
    for ix in range(ix0, ix1 + 1):
        for iy in range(iy0, iy1 + 1):
            candidates.extend(bins.get((ix, iy), []))
    if not candidates:
        candidates = all_nodes
    best_node: Optional[Node] = None
    best_score = float("inf")
    dot_limit = 0.52
    class_keep = 72
    if road_class in ("motorway", "motorway_bridge"):
        class_keep = 88
    elif road_class in ("arterial", "arterial_bridge"):
        class_keep = 80
    for px, py in candidates:
        seg_d = point_segment_distance((px, py), a, b)
        if seg_d > threshold:
            continue
        tk = (int(round(px)), int(round(py)))
        tx, ty = tangents.get(tk, (1.0, 0.0))
        if abs(rdx * tx + rdy * ty) > dot_limit:
            continue
        nx, ny = -ty, tx
        sa = (a[0] - px) * nx + (a[1] - py) * ny
        sb = (b[0] - px) * nx + (b[1] - py) * ny
        bank_min = max(18.0, river_w * 0.25)
        if sa * sb >= 0.0 or abs(sa) < bank_min or abs(sb) < bank_min:
            continue
        token = stable_mix(global_seed, 1608, tk[0], tk[1], class_keep) % 100
        if token >= class_keep:
            continue
        mid_d = math.dist((px, py), mid)
        score = seg_d * 1.8 + mid_d
        if score < best_score:
            best_score = score
            best_node = (px, py)
    return best_node


def is_bridge_crossing_allowed(
    global_seed: int,
    a: Node,
    b: Node,
    river_rarity: int,
    river_complexity: int,
    road_class: RoadClass = "collector",
) -> bool:
    return bridge_node_for_crossing(global_seed, a, b, river_rarity, river_complexity, road_class=road_class) is not None
