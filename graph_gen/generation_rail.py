import random
from typing import List, Tuple

from .geometry import stable_mix


def rail_boundary_anchors(global_seed: int, axis: str, line_index: int, orth_index: int) -> List[float]:
    axis_flag = 21 if axis == "v" else 22
    rng = random.Random(stable_mix(global_seed, 1400, axis_flag, line_index, orth_index))
    count = rng.randint(1, 2)
    values = [rng.uniform(0.14, 0.86) for _ in range(count)]
    values.sort()
    return values


def rail_macro_axis(global_seed: int, macro_cx: int, macro_cy: int) -> int:
    return stable_mix(global_seed, 2420, macro_cx, macro_cy) % 2


def rail_lane_t(global_seed: int, axis: int, cx: int, cy: int) -> float:
    if axis == 0:
        return 0.16 + 0.68 * ((stable_mix(global_seed, 2421, 1, cy) % 1000) / 999.0)
    return 0.16 + 0.68 * ((stable_mix(global_seed, 2421, 2, cx) % 1000) / 999.0)


def rail_hub_chunk(global_seed: int, cx: int, cy: int, hub_cell: int = 8) -> Tuple[bool, int, int]:
    hub_macro_x = cx // hub_cell
    hub_macro_y = cy // hub_cell
    hub_cx = hub_macro_x * hub_cell + (stable_mix(global_seed, 2430, hub_macro_x, hub_macro_y) % hub_cell)
    hub_cy = hub_macro_y * hub_cell + (stable_mix(global_seed, 2431, hub_macro_x, hub_macro_y) % hub_cell)
    return cx == hub_cx and cy == hub_cy, hub_cx, hub_cy
