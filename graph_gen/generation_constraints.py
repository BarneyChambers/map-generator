import math

from .generation_boundaries import sample_city_centrality
from .generation_types import ConstraintContext
from .generation_water import ctx_sample_river_metrics, sample_river_metrics
from .geometry import clamp, stable_mix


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
    p1 = ((stable_mix(global_seed, 990) & 0xFFFF) / 65535.0) * math.tau
    p2 = ((stable_mix(global_seed, 991) & 0xFFFF) / 65535.0) * math.tau
    p3 = ((stable_mix(global_seed, 992) & 0xFFFF) / 65535.0) * math.tau
    p4 = ((stable_mix(global_seed, 994) & 0xFFFF) / 65535.0) * math.tau
    low_a = 0.5 + 0.5 * math.sin(x * 0.00085 + p1) * math.cos(y * 0.00078 + p2)
    low_b = 0.5 + 0.5 * math.sin((x + y) * 0.00042 + p3)
    low_c = 0.5 + 0.5 * math.cos(x * 0.00031 - y * 0.00027 + p4)
    score = 0.45 * low_a + 0.35 * low_b + 0.20 * low_c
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
    blend = clamp(constraint_strength / 100.0, 0.0, 2.2)
    return clamp(1.0 - (1.0 - constrained) * blend, 0.03, 1.0)


def sample_land_multiplier_ctx(
    ctx: ConstraintContext,
    x: float,
    y: float,
    constraint_strength: int,
) -> float:
    global_seed = ctx.global_seed
    p1 = ((stable_mix(global_seed, 990) & 0xFFFF) / 65535.0) * math.tau
    p2 = ((stable_mix(global_seed, 991) & 0xFFFF) / 65535.0) * math.tau
    p3 = ((stable_mix(global_seed, 992) & 0xFFFF) / 65535.0) * math.tau
    p4 = ((stable_mix(global_seed, 994) & 0xFFFF) / 65535.0) * math.tau
    low_a = 0.5 + 0.5 * math.sin(x * 0.00085 + p1) * math.cos(y * 0.00078 + p2)
    low_b = 0.5 + 0.5 * math.sin((x + y) * 0.00042 + p3)
    low_c = 0.5 + 0.5 * math.cos(x * 0.00031 - y * 0.00027 + p4)
    score = 0.45 * low_a + 0.35 * low_b + 0.20 * low_c
    if score < 0.12:
        base = 0.18
    elif score < 0.28:
        base = 0.40
    elif score < 0.45:
        base = 0.70
    else:
        base = 1.0
    river_d, river_w = ctx_sample_river_metrics(ctx, x, y)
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
    blend = clamp(constraint_strength / 100.0, 0.0, 2.2)
    return clamp(1.0 - (1.0 - constrained) * blend, 0.03, 1.0)
