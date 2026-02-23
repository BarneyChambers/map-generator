from .geometry import stable_mix


def motorway_primary_axis(global_seed: int, macro_cx: int, macro_cy: int) -> int:
    return stable_mix(global_seed, 942, macro_cx, macro_cy) % 2


def motorway_lane_t(global_seed: int, axis: int, cx: int, cy: int, lane_id: int) -> float:
    if axis == 0:
        return 0.20 + 0.60 * ((stable_mix(global_seed, 951, 1, cy, lane_id) % 1000) / 999.0)
    return 0.20 + 0.60 * ((stable_mix(global_seed, 951, 2, cx, lane_id) % 1000) / 999.0)


def motorway_secondary_corridor_chance(motorway_strength_t: float) -> int:
    return int(6 + motorway_strength_t * 24)
