"""map_data 包：地图加载、OCR、标题识别与小地图定位（Phase 2）。"""

from .map_loader import (
    Foothold,
    LadderRope,
    Portal,
    MobSpawn,
    MiniMapMeta,
    MapGeometry,
    MapData,
    MapLoadError,
    parse_map_dict,
    MapLoader,
)
from .ocr_worker import (
    OcrLine,
    OcrResult,
    IsolatedOcrWorker,
    normalize_engine_output,
    worker_main,
)
from .map_reader import (
    TitleMatch,
    MapCandidate,
    MapTitleReader,
    normalize_title,
    fuzzy_match_title,
    clamp_roi,
    index_titles_from_maps,
    load_title_index,
    save_title_index,
    candidates_from_titles,
)
from .minimap_tracker import (
    DotEvidence,
    Kalman1D,
    RopeAnchor,
    MinimapTracker,
    half_up_scale,
    native_to_world,
    reject_false_yellow_dot,
)

__all__ = [
    # map_loader
    "Foothold", "LadderRope", "Portal", "MobSpawn", "MiniMapMeta",
    "MapGeometry", "MapData", "MapLoadError", "parse_map_dict", "MapLoader",
    # ocr_worker
    "OcrLine", "OcrResult", "IsolatedOcrWorker", "normalize_engine_output", "worker_main",
    # map_reader
    "TitleMatch", "MapCandidate", "MapTitleReader", "normalize_title",
    "fuzzy_match_title", "clamp_roi",
    "index_titles_from_maps", "load_title_index", "save_title_index",
    "candidates_from_titles",
    # minimap_tracker
    "DotEvidence", "Kalman1D", "RopeAnchor", "MinimapTracker",
    "half_up_scale", "native_to_world", "reject_false_yellow_dot",
]
