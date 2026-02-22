import math
import random
from typing import Dict, List, Set, Tuple

from .config import CHUNK_SIZE, MAX_CHUNK_RADIUS, UI_HEIGHT, VISIBLE_PAD, ChunkData, DistrictProfile, Edge, Node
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
    nodes, highway_edges, local_edges = chunk_data
    degree: Dict[int, int] = {}
    for a, b in highway_edges:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    for a, b in local_edges:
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
        "isolated_nodes": isolated_nodes,
        "dead_ends": dead_ends,
        "intersections": intersections,
        "local_components": len(local_components(local_edges)),
    }


def sample_local_points(
    rng: random.Random,
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    spacing: float,
    grid_weight: float,
) -> List[Node]:
    width = max_x - min_x
    height = max_y - min_y
    area = max(1.0, width * height)
    density = 0.18 + 0.12 * grid_weight
    target_count = int(area / max(1.0, spacing * spacing) * density)
    target_count = max(180, min(1200, target_count))

    min_dist = spacing * (0.48 + 0.14 * (1.0 - grid_weight))
    min_dist_sq = min_dist * min_dist
    cell_size = max(4.0, min_dist / math.sqrt(2.0))
    bins: Dict[Tuple[int, int], List[Node]] = {}
    points: List[Node] = []

    def bin_key(px: float, py: float) -> Tuple[int, int]:
        return int((px - min_x) // cell_size), int((py - min_y) // cell_size)

    max_attempts = target_count * 18
    for _ in range(max_attempts):
        if len(points) >= target_count:
            break
        px = rng.uniform(min_x, max_x)
        py = rng.uniform(min_y, max_y)
        bx, by = bin_key(px, py)
        ok = True
        for nx in range(bx - 2, bx + 3):
            for ny in range(by - 2, by + 3):
                for ox, oy in bins.get((nx, ny), []):
                    dx = ox - px
                    dy = oy - py
                    if dx * dx + dy * dy < min_dist_sq:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            continue
        point = (px, py)
        points.append(point)
        bins.setdefault((bx, by), []).append(point)

    return points


def connect_local_samples(
    rng: random.Random,
    nodes: List[Node],
    sample_indices: List[int],
    spacing: float,
    grid_weight: float,
    try_add_local_edge,
) -> None:
    if len(sample_indices) < 2:
        return

    radius = spacing * (2.2 + 0.4 * (1.0 - grid_weight))
    radius_sq = radius * radius
    cell_size = max(6.0, radius * 0.95)
    bins: Dict[Tuple[int, int], List[int]] = {}
    adjacency: Dict[int, Set[int]] = {}
    degrees: Dict[int, int] = {}
    max_degree = 3
    min_degree = 1
    min_len = spacing * 0.55

    def bin_key(idx: int) -> Tuple[int, int]:
        x, y = nodes[idx]
        return int(x // cell_size), int(y // cell_size)

    for idx in sample_indices:
        bins.setdefault(bin_key(idx), []).append(idx)

    def endpoint_ok(node: int, other: int) -> bool:
        neigh = adjacency.get(node, set())
        if not neigh:
            return True
        nx, ny = nodes[node]
        ox, oy = nodes[other]
        vx = ox - nx
        vy = oy - ny
        vlen = math.hypot(vx, vy)
        if vlen < 1e-6:
            return False
        vx /= vlen
        vy /= vlen
        dots: List[float] = []
        for n in neigh:
            tx, ty = nodes[n]
            ux = tx - nx
            uy = ty - ny
            ulen = math.hypot(ux, uy)
            if ulen < 1e-6:
                continue
            ux /= ulen
            uy /= ulen
            dots.append(vx * ux + vy * uy)
        if not dots:
            return True
        if len(dots) == 1:
            return min(dots) < -0.35 or rng.random() < 0.18
        if rng.random() > 0.08:
            return False
        return max(dots) < 0.7

    shuffled = list(sample_indices)
    rng.shuffle(shuffled)
    for idx in shuffled:
        if degrees.get(idx, 0) >= max_degree:
            continue
        x1, y1 = nodes[idx]
        bx, by = bin_key(idx)
        neighbors: List[Tuple[float, int]] = []
        for nx in range(bx - 2, bx + 3):
            for ny in range(by - 2, by + 3):
                for other in bins.get((nx, ny), []):
                    if other == idx:
                        continue
                    x2, y2 = nodes[other]
                    dx = x2 - x1
                    dy = y2 - y1
                    d2 = dx * dx + dy * dy
                    if d2 <= radius_sq:
                        d = math.sqrt(d2)
                        if d >= min_len:
                            neighbors.append((d, other))
        neighbors.sort(key=lambda t: t[0])
        target_degree = 2 if rng.random() < 0.86 else 3
        for _, other in neighbors[:12]:
            if degrees.get(idx, 0) >= target_degree:
                break
            if degrees.get(other, 0) >= max_degree:
                continue
            if other in adjacency.get(idx, set()):
                continue
            if not endpoint_ok(idx, other) or not endpoint_ok(other, idx):
                continue
            if try_add_local_edge(idx, other):
                adjacency.setdefault(idx, set()).add(other)
                adjacency.setdefault(other, set()).add(idx)
                degrees[idx] = degrees.get(idx, 0) + 1
                degrees[other] = degrees.get(other, 0) + 1

    for idx in sample_indices:
        if degrees.get(idx, 0) >= min_degree:
            continue
        x1, y1 = nodes[idx]
        nearest: List[Tuple[float, int]] = []
        bx, by = bin_key(idx)
        for nx in range(bx - 2, bx + 3):
            for ny in range(by - 2, by + 3):
                for other in bins.get((nx, ny), []):
                    if other == idx:
                        continue
                    x2, y2 = nodes[other]
                    d = math.dist((x1, y1), (x2, y2))
                    if d <= radius * 1.7:
                        nearest.append((d, other))
        nearest.sort(key=lambda t: t[0])
        for _, other in nearest[:8]:
            if degrees.get(other, 0) >= max_degree:
                continue
            if other in adjacency.get(idx, set()):
                continue
            if not endpoint_ok(idx, other):
                continue
            if try_add_local_edge(idx, other):
                adjacency.setdefault(idx, set()).add(other)
                adjacency.setdefault(other, set()).add(idx)
                degrees[idx] = degrees.get(idx, 0) + 1
                degrees[other] = degrees.get(other, 0) + 1
                if degrees[idx] >= min_degree:
                    break


def build_chunk_graph(global_seed: int, cx: int, cy: int, circle_level: int) -> ChunkData:
    rng = random.Random(stable_mix(global_seed, 99, cx, cy, circle_level))
    nodes: List[Node] = []
    node_lookup: Dict[Tuple[float, float], int] = {}

    highway_edges: List[Edge] = []
    local_edges: List[Edge] = []
    highway_edge_set: Set[Edge] = set()
    local_edge_set: Set[Edge] = set()
    local_degree: Dict[int, int] = {}

    x0 = cx * CHUNK_SIZE
    y0 = cy * CHUNK_SIZE
    x1 = x0 + CHUNK_SIZE
    y1 = y0 + CHUNK_SIZE
    safe_pad = 80.0

    center_idx = ensure_node(
        nodes,
        node_lookup,
        (
            rng.uniform(x0 + CHUNK_SIZE * 0.3, x0 + CHUNK_SIZE * 0.7),
            rng.uniform(y0 + CHUNK_SIZE * 0.3, y0 + CHUNK_SIZE * 0.7),
        ),
    )

    boundary_indices: List[int] = []
    for point in get_chunk_boundary_points(global_seed, cx, cy):
        boundary_indices.append(ensure_node(nodes, node_lookup, point))

    arterials = rng.randint(5, 8)
    branch_endpoints: List[int] = []
    for i in range(arterials):
        angle = (2.0 * math.pi * i / arterials) + rng.uniform(-0.25, 0.25)
        steps = rng.randint(4, 7)
        prev_idx = center_idx
        x, y = nodes[center_idx]
        for _ in range(steps):
            seg_length = rng.uniform(65, 125)
            theta = angle + rng.uniform(-0.22, 0.22)
            x = clamp(x + math.cos(theta) * seg_length, x0 + safe_pad, x1 - safe_pad)
            y = clamp(y + math.sin(theta) * seg_length, y0 + safe_pad, y1 - safe_pad)
            if math.dist(nodes[prev_idx], (x, y)) < 18:
                continue
            new_idx = ensure_node(nodes, node_lookup, (x, y))
            add_edge(highway_edges, highway_edge_set, prev_idx, new_idx)
            prev_idx = new_idx
        branch_endpoints.append(prev_idx)

    circle_factor = clamp(circle_level / 100.0, 0.0, 1.0)
    max_rings = 2 if circle_factor >= 0.7 else (1 if circle_factor >= 0.2 else 0)
    ring_count = 0
    if max_rings > 0 and rng.random() < circle_factor:
        ring_count = rng.randint(1, max_rings)
    center_x, center_y = nodes[center_idx]
    ring_nodes_by_ring: List[List[int]] = []
    for r in range(ring_count):
        radius = rng.uniform(150 + r * 80, 230 + r * 90)
        segments = rng.randint(10, 16)
        ring_indices: List[int] = []
        for j in range(segments):
            theta = (2.0 * math.pi * j / segments) + rng.uniform(-0.10, 0.10)
            x = clamp(center_x + math.cos(theta) * radius, x0 + safe_pad, x1 - safe_pad)
            y = clamp(center_y + math.sin(theta) * radius, y0 + safe_pad, y1 - safe_pad)
            ring_indices.append(ensure_node(nodes, node_lookup, (x, y)))
        for j in range(segments):
            add_edge(highway_edges, highway_edge_set, ring_indices[j], ring_indices[(j + 1) % segments])
        ring_nodes_by_ring.append(ring_indices)

    interior_candidates = [center_idx] + branch_endpoints
    for b_idx in boundary_indices:
        if rng.random() < 0.85:
            target = min(interior_candidates, key=lambda idx: math.dist(nodes[idx], nodes[b_idx]))
            mid_x = clamp((nodes[b_idx][0] + nodes[target][0]) * 0.5 + rng.uniform(-40, 40), x0 + 20, x1 - 20)
            mid_y = clamp((nodes[b_idx][1] + nodes[target][1]) * 0.5 + rng.uniform(-40, 40), y0 + 20, y1 - 20)
            mid_idx = ensure_node(nodes, node_lookup, (mid_x, mid_y))
            add_edge(highway_edges, highway_edge_set, b_idx, mid_idx)
            add_edge(highway_edges, highway_edge_set, mid_idx, target)

    grid_weight, spacing, organic_curvature = sample_district_profile(global_seed, cx, cy)
    organic_weight = 1.0 - grid_weight

    degree: Dict[int, int] = {}
    for a, b in highway_edges:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    highway_nodes = list(degree.keys())
    candidates = []
    for idx in highway_nodes:
        x, y = nodes[idx]
        if x0 + safe_pad < x < x1 - safe_pad and y0 + safe_pad < y < y1 - safe_pad:
            candidates.append(idx)
    rng.shuffle(candidates)
    # Keep a modest number of local<->highway anchors; too many creates
    # unnatural spoke fans near major hubs.
    access_target = max(4, min(12, int(len(candidates) * (0.22 + 0.18 * organic_weight))))
    access_indices = set(candidates[:access_target]) if candidates else {center_idx}
    # Every ring gets deterministic gate nodes so local streets can cross ring
    # boundaries and populate the interior.
    for ring_nodes in ring_nodes_by_ring:
        if not ring_nodes:
            continue
        gate_count = min(4, max(2, len(ring_nodes) // 5))
        stride = max(1, len(ring_nodes) // gate_count)
        for i in range(0, len(ring_nodes), stride):
            access_indices.add(ring_nodes[i])

    local_clearance = max(6.0, spacing * 0.32)
    seg_bin_size = max(local_clearance * 2.0, spacing * 0.9)
    segment_bins: Dict[Tuple[int, int], Set[Edge]] = {}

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

    def rebuild_local_indexes() -> None:
        local_degree.clear()
        segment_bins.clear()
        for c, d in local_edges:
            local_degree[c] = local_degree.get(c, 0) + 1
            local_degree[d] = local_degree.get(d, 0) + 1
            register_local_segment((c, d))

    def try_add_local_edge(a: int, b: int) -> bool:
        a_is_access = a in access_indices
        b_is_access = b in access_indices
        a_cap = 5 if a_is_access else 4
        b_cap = 5 if b_is_access else 4
        if local_degree.get(a, 0) >= a_cap or local_degree.get(b, 0) >= b_cap:
            return False
        # Deterministic seam ownership: for access connectors, ownership follows
        # the highway/access endpoint; otherwise use midpoint ownership.
        if a_is_access and not b_is_access:
            owner_x, owner_y = nodes[a]
        elif b_is_access and not a_is_access:
            owner_x, owner_y = nodes[b]
        else:
            owner_x = (nodes[a][0] + nodes[b][0]) * 0.5
            owner_y = (nodes[a][1] + nodes[b][1]) * 0.5
        owner_cx = math.floor(owner_x / CHUNK_SIZE)
        owner_cy = math.floor(owner_y / CHUNK_SIZE)
        if owner_cx != cx or owner_cy != cy:
            return False
        if (a, b) in highway_edge_set or (b, a) in highway_edge_set:
            return False
        if (a, b) in local_edge_set or (b, a) in local_edge_set:
            return False
        # Prevent white-road overlaps/crossings unless they meet at a shared node.
        a_pt, b_pt = nodes[a], nodes[b]
        for c, d in candidate_local_segments(a_pt, b_pt):
            if a in (c, d) or b in (c, d):
                continue
            c_pt, d_pt = nodes[c], nodes[d]
            if segments_intersect(a_pt, b_pt, c_pt, d_pt):
                return False
            if segment_min_distance(a_pt, b_pt, c_pt, d_pt) < local_clearance:
                return False
        # Short access connectors are explicit local<->highway ramps and should
        # not be rejected by generic highway crossing checks.
        allow_access_connector = (a_is_access or b_is_access) and math.dist(nodes[a], nodes[b]) <= 260.0
        if not allow_access_connector and crosses_highway(nodes, a, b, highway_edges, access_indices):
            return False
        if not add_edge(local_edges, local_edge_set, a, b):
            return False
        edge = (a, b) if a < b else (b, a)
        local_degree[a] = local_degree.get(a, 0) + 1
        local_degree[b] = local_degree.get(b, 0) + 1
        register_local_segment(edge)
        return True

    # Rebuild local roads as a broken orthogonal grid.
    local_nodes: List[int] = []
    local_spacing = spacing * (1.45 + 0.35 * (1.0 - grid_weight))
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
        line_rng = random.Random(stable_mix(global_seed, 613, kx))
        x = kx * local_spacing + line_rng.uniform(-line_jitter, line_jitter)
        if min_x <= x <= max_x:
            x_lines.append((kx, x))
    for ky in range(ky_min, ky_max + 1):
        line_rng = random.Random(stable_mix(global_seed, 614, ky))
        y = ky * local_spacing + line_rng.uniform(-line_jitter, line_jitter)
        if min_y <= y <= max_y:
            y_lines.append((ky, y))
    x_lines.sort(key=lambda t: t[1])
    y_lines.sort(key=lambda t: t[1])

    grid_idx: Dict[Tuple[int, int], int] = {}
    for ix, (kx, base_x) in enumerate(x_lines):
        for iy, (ky, base_y) in enumerate(y_lines):
            node_rng = random.Random(stable_mix(global_seed, 615, kx, ky))
            px = clamp(base_x + node_rng.uniform(-node_jitter, node_jitter), min_x, max_x)
            py = clamp(base_y + node_rng.uniform(-node_jitter, node_jitter), min_y, max_y)
            idx = ensure_node(nodes, node_lookup, (px, py))
            grid_idx[(ix, iy)] = idx
            local_nodes.append(idx)

    h_keep = 0.8 + 0.08 * grid_weight
    v_keep = 0.8 + 0.1 * grid_weight
    diag_keep = 0.035 + 0.05 * (1.0 - grid_weight)
    for ix in range(len(x_lines)):
        for iy in range(len(y_lines)):
            a = grid_idx[(ix, iy)]
            kx = x_lines[ix][0]
            ky = y_lines[iy][0]
            cell_rng = random.Random(stable_mix(global_seed, 616, kx, ky))
            ax, ay = nodes[a]
            density_mod = 0.78 + 0.32 * (
                0.5 + 0.5 * math.sin(ax * 0.0023 + math.cos(ay * 0.0017 + global_seed * 0.031))
            )
            h_local_keep = clamp(h_keep * density_mod, 0.35, 0.98)
            v_local_keep = clamp(v_keep * density_mod, 0.35, 0.98)
            superblock_noise = 0.5 + 0.5 * math.sin(kx * 0.73 + ky * 0.59 + global_seed * 0.013)
            if superblock_noise > 0.72:
                h_local_keep *= 0.58
            elif superblock_noise < 0.28:
                v_local_keep *= 0.58

            if ix + 1 < len(x_lines) and cell_rng.random() < h_local_keep:
                try_add_local_edge(a, grid_idx[(ix + 1, iy)])
            if iy + 1 < len(y_lines) and cell_rng.random() < v_local_keep:
                try_add_local_edge(a, grid_idx[(ix, iy + 1)])
            if ix + 2 < len(x_lines) and cell_rng.random() < 0.08:
                try_add_local_edge(a, grid_idx[(ix + 2, iy)])
            if iy + 2 < len(y_lines) and cell_rng.random() < 0.08:
                try_add_local_edge(a, grid_idx[(ix, iy + 2)])
            if ix + 1 < len(x_lines) and iy + 1 < len(y_lines) and cell_rng.random() < diag_keep:
                try_add_local_edge(a, grid_idx[(ix + 1, iy + 1)])
            if ix + 1 < len(x_lines) and iy - 1 >= 0 and cell_rng.random() < diag_keep:
                try_add_local_edge(a, grid_idx[(ix + 1, iy - 1)])

    local_candidates = list(set(local_nodes))
    if local_candidates and access_indices:
        ramp_sources = list(access_indices)
        rng.shuffle(ramp_sources)
        ramp_budget = max(8, min(18, len(ramp_sources)))
        ramp_counts: Dict[int, int] = {}
        for access in ramp_sources[:ramp_budget]:
            near = sorted(local_candidates, key=lambda idx: math.dist(nodes[idx], nodes[access]))[:8]
            for target in near:
                if target == access:
                    continue
                if math.dist(nodes[access], nodes[target]) > 260:
                    continue
                if ramp_counts.get(access, 0) >= 2:
                    break
                if try_add_local_edge(access, target):
                    ramp_counts[access] = ramp_counts.get(access, 0) + 1

    # Fill ring interiors with a denser deterministic sub-grid so major
    # ring roads feel like enclosing large urban districts, not sparse islands.
    for ring_i, ring_nodes in enumerate(ring_nodes_by_ring):
        if len(ring_nodes) < 6:
            continue
        ring_cx = sum(nodes[n][0] for n in ring_nodes) / len(ring_nodes)
        ring_cy = sum(nodes[n][1] for n in ring_nodes) / len(ring_nodes)
        ring_radius = sum(math.dist(nodes[n], (ring_cx, ring_cy)) for n in ring_nodes) / len(ring_nodes)

        interior_cells: List[Tuple[int, int]] = []
        for ix in range(len(x_lines)):
            for iy in range(len(y_lines)):
                idx = grid_idx[(ix, iy)]
                if math.dist(nodes[idx], (ring_cx, ring_cy)) < ring_radius * 0.72:
                    interior_cells.append((ix, iy))

        interior_set = set(interior_cells)
        for ix, iy in interior_cells:
            a = grid_idx[(ix, iy)]
            if (ix + 1, iy) in grid_idx and (ix + 1, iy) in interior_set and rng.random() < 0.92:
                try_add_local_edge(a, grid_idx[(ix + 1, iy)])
            if (ix, iy + 1) in grid_idx and (ix, iy + 1) in interior_set and rng.random() < 0.92:
                try_add_local_edge(a, grid_idx[(ix, iy + 1)])
            if (ix + 1, iy + 1) in grid_idx and (ix + 1, iy + 1) in interior_set and rng.random() < 0.08:
                try_add_local_edge(a, grid_idx[(ix + 1, iy + 1)])

        interior_nodes = [grid_idx[cell] for cell in interior_cells]
        inner_spacing = max(14.0, local_spacing * 0.68)
        inner_idx: Dict[Tuple[int, int], int] = {}
        gx_min = math.floor((ring_cx - ring_radius * 0.78) / inner_spacing)
        gx_max = math.ceil((ring_cx + ring_radius * 0.78) / inner_spacing)
        gy_min = math.floor((ring_cy - ring_radius * 0.78) / inner_spacing)
        gy_max = math.ceil((ring_cy + ring_radius * 0.78) / inner_spacing)
        for gx in range(gx_min, gx_max + 1):
            for gy in range(gy_min, gy_max + 1):
                prng = random.Random(stable_mix(global_seed, 618, ring_i, gx, gy))
                px = gx * inner_spacing + prng.uniform(-inner_spacing * 0.16, inner_spacing * 0.16)
                py = gy * inner_spacing + prng.uniform(-inner_spacing * 0.16, inner_spacing * 0.16)
                if math.dist((px, py), (ring_cx, ring_cy)) > ring_radius * 0.8:
                    continue
                idx = ensure_node(nodes, node_lookup, (px, py))
                inner_idx[(gx, gy)] = idx
                interior_nodes.append(idx)
                local_candidates.append(idx)

        for (gx, gy), a in inner_idx.items():
            if (gx + 1, gy) in inner_idx and rng.random() < 0.95:
                try_add_local_edge(a, inner_idx[(gx + 1, gy)])
            if (gx, gy + 1) in inner_idx and rng.random() < 0.95:
                try_add_local_edge(a, inner_idx[(gx, gy + 1)])
            if (gx + 1, gy + 1) in inner_idx and rng.random() < 0.12:
                try_add_local_edge(a, inner_idx[(gx + 1, gy + 1)])
            if (gx + 1, gy - 1) in inner_idx and rng.random() < 0.12:
                try_add_local_edge(a, inner_idx[(gx + 1, gy - 1)])

        if interior_nodes:
            gate_stride = max(1, len(ring_nodes) // 4)
            for gate in ring_nodes[::gate_stride][:4]:
                target = min(interior_nodes, key=lambda idx: math.dist(nodes[idx], nodes[gate]))
                if math.dist(nodes[gate], nodes[target]) <= ring_radius * 0.82:
                    try_add_local_edge(gate, target)

    local_boundary_indices: List[int] = []
    for point in get_local_boundary_points(global_seed, cx, cy):
        b_idx = ensure_node(nodes, node_lookup, point)
        local_boundary_indices.append(b_idx)

    # Do not connect boundary points along chunk edges; that produces obvious
    # straight seam lines when neighboring chunks stitch.

    local_hubs = list(set(local_candidates + list(access_indices)))
    for b_idx in local_boundary_indices:
        if not local_hubs:
            break
        target = min(local_hubs, key=lambda idx: math.dist(nodes[idx], nodes[b_idx]))
        if math.dist(nodes[b_idx], nodes[target]) < 380:
            try_add_local_edge(b_idx, target)

    for _ in range(10):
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
                    if d <= 1300:
                        bridge_candidates.append((d, a, b))
            bridge_candidates.sort(key=lambda t: t[0])
            connected = False
            for _, a, b in bridge_candidates[:80]:
                if try_add_local_edge(a, b):
                    connected = True
                    changed = True
                    break
            if not connected:
                # Keep meaningful local components when no valid bridge is found.
                # This avoids wiping out most local roads in highway-heavy chunks.
                if len(comp) >= 18:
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
                rebuild_local_indexes()
                changed = True
        if not changed:
            break

    return nodes, highway_edges, local_edges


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
        chunk_cache[coord] = build_chunk_graph(global_seed, coord[0], coord[1], circle_level)
    return visible


def prune_far_chunks(
    chunk_cache: Dict[Tuple[int, int], ChunkData],
    width: int,
    height: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
    keep_radius_min: int = 0,
) -> None:
    center_world = screen_to_world(width * 0.5, (UI_HEIGHT + height) * 0.5, zoom, offset_x, offset_y)
    center_cx, center_cy = chunk_coords_for_world(center_world[0], center_world[1])
    keep_radius = max(MAX_CHUNK_RADIUS, keep_radius_min)
    to_delete: List[Tuple[int, int]] = []
    for cx, cy in chunk_cache:
        if max(abs(cx - center_cx), abs(cy - center_cy)) > keep_radius:
            to_delete.append((cx, cy))
    for key in to_delete:
        del chunk_cache[key]
