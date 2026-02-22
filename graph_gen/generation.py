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


def build_chunk_graph(global_seed: int, cx: int, cy: int, circle_level: int) -> ChunkData:
    rng = random.Random(stable_mix(global_seed, 99, cx, cy, circle_level))
    nodes: List[Node] = []
    node_lookup: Dict[Tuple[float, float], int] = {}

    highway_edges: List[Edge] = []
    local_edges: List[Edge] = []
    highway_edge_set: Set[Edge] = set()
    local_edge_set: Set[Edge] = set()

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
    # Anchor local streets to many interior highway nodes so every city hub
    # tends to get nearby local fabric (instead of only a few privileged hubs).
    access_target = max(8, min(28, int(len(candidates) * (0.55 + 0.35 * organic_weight))))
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

    def try_add_local_edge(a: int, b: int) -> bool:
        a_is_access = a in access_indices
        b_is_access = b in access_indices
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
        # Short access connectors are explicit local<->highway ramps and should
        # not be rejected by generic highway crossing checks.
        allow_access_connector = (a_is_access or b_is_access) and math.dist(nodes[a], nodes[b]) <= 420.0
        if not allow_access_connector and crosses_highway(nodes, a, b, highway_edges, access_indices):
            return False
        return add_edge(local_edges, local_edge_set, a, b)

    grid_nodes: List[int] = []
    local_margin = spacing * 2.5
    min_x, min_y = x0 - local_margin, y0 - local_margin
    max_x, max_y = x1 + local_margin, y1 + local_margin
    district_rng = random.Random(stable_mix(global_seed, 612, cx // 2, cy // 2))
    district_angle = district_rng.uniform(-0.75, 0.75)
    ux, uy = math.cos(district_angle), math.sin(district_angle)
    vx, vy = -uy, ux
    center_x = x0 + CHUNK_SIZE * 0.5 + district_rng.uniform(-spacing, spacing)
    center_y = y0 + CHUNK_SIZE * 0.5 + district_rng.uniform(-spacing, spacing)
    lattice_extent = CHUNK_SIZE * 0.85 + local_margin
    lattice_steps = max(8, int(lattice_extent / spacing) + 3)

    grid_idx: Dict[Tuple[int, int], int] = {}
    warp = spacing * (0.22 + 0.08 * organic_weight)
    base_node_keep = 0.64 + 0.25 * grid_weight
    for ix in range(-lattice_steps, lattice_steps + 1):
        for iy in range(-lattice_steps, lattice_steps + 1):
            along_u = ix * spacing + rng.uniform(-0.28, 0.28) * spacing
            along_v = iy * spacing + rng.uniform(-0.28, 0.28) * spacing
            ptx = center_x + ux * along_u + vx * along_v
            pty = center_y + uy * along_u + vy * along_v
            ptx += math.sin((pty + global_seed * 31.0) * 0.006) * warp * rng.uniform(0.35, 1.0)
            pty += math.cos((ptx - global_seed * 19.0) * 0.006) * warp * rng.uniform(0.35, 1.0)
            if ptx < min_x or ptx > max_x or pty < min_y or pty > max_y:
                continue

            density_noise = 0.5 + 0.5 * math.sin(ptx * 0.0037 + math.cos(pty * 0.0031 + global_seed * 0.13))
            keep_chance = base_node_keep * (0.72 + 0.5 * density_noise)
            if rng.random() > clamp(keep_chance, 0.2, 0.98):
                continue

            idx = ensure_node(nodes, node_lookup, (ptx, pty))
            grid_idx[(ix, iy)] = idx
            grid_nodes.append(idx)

    orth_prob = 0.70 + 0.2 * grid_weight
    diag_prob = 0.14 + 0.24 * organic_weight
    long_prob = 0.05 + 0.1 * organic_weight
    for (ix, iy), a in list(grid_idx.items()):
        b = grid_idx.get((ix + 1, iy))
        if b is not None and rng.random() < orth_prob:
            try_add_local_edge(a, b)
        b = grid_idx.get((ix, iy + 1))
        if b is not None and rng.random() < orth_prob:
            try_add_local_edge(a, b)
        b = grid_idx.get((ix + 1, iy + 1))
        if b is not None and rng.random() < diag_prob:
            try_add_local_edge(a, b)
        b = grid_idx.get((ix + 1, iy - 1))
        if b is not None and rng.random() < diag_prob:
            try_add_local_edge(a, b)
        b = grid_idx.get((ix + 2, iy))
        if b is not None and rng.random() < long_prob:
            try_add_local_edge(a, b)
        b = grid_idx.get((ix, iy + 2))
        if b is not None and rng.random() < long_prob:
            try_add_local_edge(a, b)

    organic_paths = int(24 + organic_weight * 40)
    source_pool = list(access_indices) + grid_nodes
    for _ in range(organic_paths):
        if source_pool and rng.random() < 0.85:
            prev = rng.choice(source_pool)
        else:
            start = (rng.uniform(min_x, max_x), rng.uniform(min_y, max_y))
            prev = ensure_node(nodes, node_lookup, start)
            source_pool.append(prev)

        heading = rng.uniform(0, math.tau)
        steps = rng.randint(5, 12)
        for _ in range(steps):
            length = rng.uniform(10, 26)
            heading += rng.uniform(-organic_curvature, organic_curvature)
            px, py = nodes[prev]
            nx = clamp(px + math.cos(heading) * length, min_x, max_x)
            ny = clamp(py + math.sin(heading) * length, min_y, max_y)
            if math.dist((px, py), (nx, ny)) < 8:
                continue
            nxt = ensure_node(nodes, node_lookup, (nx, ny))
            if try_add_local_edge(prev, nxt):
                source_pool.append(nxt)
                prev = nxt

            if grid_nodes and rng.random() < 0.45:
                probe = rng.choice(grid_nodes)
                if math.dist(nodes[prev], nodes[probe]) < 45:
                    try_add_local_edge(prev, probe)

    local_candidates = list(set(grid_nodes + source_pool))
    # Seed deterministic local points near the center of each ring and connect
    # them through gate nodes so rings don't stay empty of local streets.
    ring_gate_targets: List[int] = []
    for ring_nodes in ring_nodes_by_ring:
        if not ring_nodes:
            continue
        gate_nodes = [n for n in ring_nodes if n in access_indices]
        if not gate_nodes:
            gate_nodes = ring_nodes[: min(3, len(ring_nodes))]
        ring_gate_targets.extend(gate_nodes)

        ring_cx = sum(nodes[n][0] for n in ring_nodes) / len(ring_nodes)
        ring_cy = sum(nodes[n][1] for n in ring_nodes) / len(ring_nodes)
        interior_points: List[int] = []
        for _ in range(5):
            jitter_r = rng.uniform(18.0, 70.0)
            theta = rng.uniform(0.0, math.tau)
            px = clamp(ring_cx + math.cos(theta) * jitter_r, x0 + safe_pad * 0.45, x1 - safe_pad * 0.45)
            py = clamp(ring_cy + math.sin(theta) * jitter_r, y0 + safe_pad * 0.45, y1 - safe_pad * 0.45)
            interior_points.append(ensure_node(nodes, node_lookup, (px, py)))
        for i in range(len(interior_points)):
            try_add_local_edge(interior_points[i], interior_points[(i + 1) % len(interior_points)])
        for gate in gate_nodes[:3]:
            target = min(interior_points, key=lambda idx: math.dist(nodes[idx], nodes[gate]))
            try_add_local_edge(gate, target)
        local_candidates.extend(interior_points)
    for access in access_indices:
        if not local_candidates:
            break
        near = sorted(local_candidates, key=lambda idx: math.dist(nodes[idx], nodes[access]))[:10]
        for target in near:
            if math.dist(nodes[access], nodes[target]) < 430:
                try_add_local_edge(access, target)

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
        if math.dist(nodes[b_idx], nodes[target]) < 320:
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
