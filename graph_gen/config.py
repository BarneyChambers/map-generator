from typing import List, Literal, Tuple

WIDTH, HEIGHT = 1200, 800
UI_HEIGHT = 80
FPS = 60
CHUNK_SIZE = 1200
VISIBLE_PAD = 1
MAX_CHUNK_RADIUS = 5
MIN_ZOOM = 0.06
MAX_ZOOM = 4.0
ZOOM_BUCKET_STEP = 0.05

# Runtime performance tuning.
CHUNK_SUBMIT_BUDGET_IDLE = 4
CHUNK_SUBMIT_BUDGET_PANNING = 2
CHUNK_SUBMIT_BUDGET_SLIDING = 2
CHUNK_CONSUME_BUDGET_IDLE = 6
CHUNK_CONSUME_BUDGET_MOVING = 3
SURFACE_BUDGET_IDLE = 4
SURFACE_BUDGET_PANNING = 2
SURFACE_BUDGET_SLIDING = 2
POST_MOTION_BURST_FRAMES = 18
POST_MOTION_CHUNK_BUDGET = 8
POST_MOTION_SURFACE_BUDGET = 8
WORKER_PROCESSES = 3
WORKER_MAX_IN_FLIGHT = 48
SHOW_PERF_HUD = False

# Sprint 0: baseline instrumentation and deterministic visual snapshots.
ENABLE_CHUNK_DEBUG_STATS = True
ENABLE_SNAPSHOT_MODE = False
SNAPSHOT_SEED = 1
SNAPSHOT_CIRCLE_LEVEL = 100
SNAPSHOT_ZOOM = 1.0
SNAPSHOT_OFFSET_X = WIDTH * 0.5
SNAPSHOT_OFFSET_Y = (HEIGHT + UI_HEIGHT) * 0.5

# Sprint 1: local-road geometry cleanup.
ENABLE_SPRINT1_GEOMETRY_CLEANUP = True
LOCAL_MIN_SEGMENT_LENGTH = 14.0
LOCAL_MIN_INTERSECTION_ANGLE_DEG = 26.0
LOCAL_MAX_DEGREE = 4
LOCAL_MAX_DEGREE_ACCESS = 6
LOCAL_MIN_JUNCTION_SPACING = 22.0

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (80, 170, 255)
MAP_BG = (238, 240, 242)
BUTTON_BG = (20, 20, 20)
BUTTON_HOVER = (45, 45, 45)

Node = Tuple[float, float]
Edge = Tuple[int, int]
RoadClass = Literal[
    "motorway",
    "arterial",
    "collector",
    "residential",
    "motorway_bridge",
    "arterial_bridge",
    "collector_bridge",
]
ClassedEdge = Tuple[int, int, RoadClass]
RailClass = Literal["regional_rail", "commuter_rail"]
ClassedRailEdge = Tuple[int, int, RailClass]
StationTier = Literal["regional_hub", "local_stop"]
Station = Tuple[int, StationTier, int]
ChunkData = Tuple[List[Node], List[ClassedEdge], List[ClassedEdge], List[ClassedRailEdge], List[Station]]
DistrictProfile = Tuple[float, float, float]
