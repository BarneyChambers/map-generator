from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

from .config import Node

WaterSegment = Tuple[float, float, float, float, float]
WaterChannel = Tuple[List[Node], float, int]
WaterProfile = Literal["riverCorridor", "deltaEstuary", "lagoonCanal"]


@dataclass(frozen=True)
class ConstraintContext:
    global_seed: int
    river_rarity: int
    river_complexity: int
    water_cell_size: float
    water_bins: Dict[Tuple[int, int], List[WaterSegment]]
    water_segments: List[WaterSegment]
    bridge_cell_size: float
    bridge_bins: Dict[Tuple[int, int], List[Node]]
    bridge_nodes: List[Node]
    bridge_tangents: Dict[Tuple[int, int], Node]
