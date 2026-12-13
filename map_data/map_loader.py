"""map_data/map_loader.py
=====================================================================
统一地图数据加载层（Phase 2 / Map Loader）。

严格实现 SKILL.md Step 3 / Phase 2-1 对地图数据的要求：

* 加载平台 footholds，保留精确的斜率线段 (x1,y1)->(x2,y2)、墙/边界提示
  (is_wall / force / forbid_fall_down) 与 prev/next 链接；
* 加载 ladderRopes，按 ID 上界排序 (upper-bound sorted IDs)，提供 bisect
  查询以便定位层用 ladder_id 做绳子锚定；
* 加载 portals（含 toMap / 名称 / 类型）、mob 出生点；
* 加载 miniMap 元数据：width / height / centerX / centerY / magnification
  以及可选 canvas（base64 PNG 或原始字节）与 canvasWidth/canvasHeight；
* 统一 WZ / JSON 两种来源：JSON 由配置文件导出的目录读取（纯 Python，
  零第三方依赖），WZ .img 后端延迟导入 wzpy，不存在时优雅降级/回退 JSON。

可移植性规则（Step 0）：所有外部路径由 ``root`` 参数或配置注入，
本模块不硬编码任何盘符、绝对路径或局域网地址。

设计取舍：数据解析核心是纯标准库实现，numpy/cv2 完全不在此模块导入，
因此单元测试可以在无重型依赖的环境下验证全部解析与查询逻辑。
"""

from __future__ import annotations

import base64
import bisect
import json
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "Foothold",
    "LadderRope",
    "Portal",
    "MobSpawn",
    "MiniMapMeta",
    "MapGeometry",
    "MapData",
    "MapLoadError",
    "numeric_sort_key",
    "parse_footholds",
    "parse_ladder_ropes",
    "parse_portals",
    "parse_mobs",
    "parse_minimap",
    "parse_map_dict",
    "MapLoader",
]


class MapLoadError(RuntimeError):
    """地图数据缺失或结构非法时抛出。"""


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Foothold:
    """一条平台线段。斜率由 (x1,y1)->(x2,y2) 精确保留。"""

    id: int
    x1: int
    y1: int
    x2: int
    y2: int
    prev: int = 0
    next: int = 0
    layer: int = 0
    group: int = 0
    force: int = 0
    forbid_fall_down: int = 0

    @property
    def is_wall(self) -> bool:
        """x1 == x2 表示垂直墙/边界（不可站立的上表面）。"""
        return self.x1 == self.x2

    @property
    def dx(self) -> int:
        return self.x2 - self.x1

    @property
    def dy(self) -> int:
        return self.y2 - self.y1

    @property
    def slope(self) -> Optional[float]:
        """平台斜率 dy/dx；垂直墙返回 None。"""
        if self.dx == 0:
            return None
        return self.dy / self.dx

    def y_at(self, x: float) -> float:
        """线性插值求平台上任意 x 处的 y（垂直墙返回两端 y 的较小值）。"""
        if self.dx == 0:
            return float(min(self.y1, self.y2))
        t = (float(x) - self.x1) / self.dx
        return self.y1 + t * self.dy

    def x_bounds(self) -> Tuple[int, int]:
        return (self.x1, self.x2) if self.x1 <= self.x2 else (self.x2, self.x1)

    def contains_x(self, x: float) -> bool:
        lo, hi = self.x_bounds()
        return lo <= x <= hi


@dataclass(frozen=True)
class LadderRope:
    """一条梯子/绳索。``y1`` 为上端（较小 y），``y2`` 为下端。"""

    id: int
    x: int
    y1: int
    y2: int
    is_ladder: bool = False
    uf: int = 0
    page: int = 0

    @property
    def top(self) -> int:
        return min(self.y1, self.y2)

    @property
    def bottom(self) -> int:
        return max(self.y1, self.y2)


@dataclass(frozen=True)
class Portal:
    """地图传送门。"""

    id: int
    x: int
    y: int
    portal_type: int = 0
    to_map: int = 0
    portal_name: str = ""
    to_name: str = ""

    @property
    def is_spawn(self) -> bool:
        """type==0 通常是出生点/内侧传送点（不触发跨图）。"""
        return self.portal_type == 0


@dataclass(frozen=True)
class MobSpawn:
    """怪物出生点。WZ life 常只给 id，坐标可选。"""

    id: int
    x: int = 0
    y: int = 0
    foothold_id: int = 0


@dataclass(frozen=True)
class MiniMapMeta:
    """小地图世界几何元数据。``magnification`` 即 Phase 2 的 mag。"""

    width: int = 0
    height: int = 0
    center_x: int = 0
    center_y: int = 0
    magnification: int = 0
    canvas_width: int = 0
    canvas_height: int = 0
    canvas_raw: Optional[bytes] = None  # 解码后的 PNG 原始字节（可选）

    def is_valid(self) -> bool:
        return (
            self.width > 0
            and self.height > 0
            and self.canvas_width > 0
            and self.canvas_height > 0
        )


@dataclass
class MapGeometry:
    """经``minimap_tracker``使用的世界坐标换算参数集合。"""

    center_x: float
    center_y: float
    magnification: int
    feet_offset: float = 56.0

    @property
    def world_scale(self) -> float:
        """WZ miniMap 反演比例 = 2 ** mag（SKILL.md Phase 2-2）。"""
        return float(2 ** int(self.magnification))

    @classmethod
    def from_minimap(cls, meta: MiniMapMeta, feet_offset: float = 56.0) -> "MapGeometry":
        return cls(
            center_x=float(meta.center_x),
            center_y=float(meta.center_y),
            magnification=int(meta.magnification),
            feet_offset=float(feet_offset),
        )


@dataclass
class MapData:
    """一张地图的完整解析结果。"""

    map_id: int
    name: str = ""
    street_name: str = ""
    footholds: List[Foothold] = field(default_factory=list)
    ladder_ropes: List[LadderRope] = field(default_factory=list)
    portals: List[Portal] = field(default_factory=list)
    mobs: List[MobSpawn] = field(default_factory=list)
    minimap: MiniMapMeta = field(default_factory=MiniMapMeta)
    vr_bounds: Optional[Dict[str, int]] = None
    hide_minimap: bool = False
    source: str = ""
    source_path: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    # -- 派生索引 ---------------------------------------------------------
    _rope_index: List[Tuple[int, LadderRope]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.rebuild_indexes()

    def rebuild_indexes(self) -> None:
        """重建绳子 ID 上界索引（供 bisect 查询，保持 id->rope 正确映射）。"""
        self._rope_index = sorted(
            ((r.id, r) for r in self.ladder_ropes), key=lambda pair: pair[0]
        )

    def rope_by_id(self, ladder_id: int) -> Optional[LadderRope]:
        """按 ID 精确查找绳索；不存在返回 None。"""
        target = int(ladder_id)
        ids = [pair[0] for pair in self._rope_index]
        idx = bisect.bisect_left(ids, target)
        if idx < len(ids) and ids[idx] == target:
            return self._rope_index[idx][1]
        return None

    def rope_for_x(self, x: float, tol: float = 8.5) -> Optional[LadderRope]:
        """查找与给定世界 x 最接近且在容差内的绳索（用于绳子锚定）。"""
        best: Optional[LadderRope] = None
        best_d = float("inf")
        for rope in self.ladder_ropes:
            d = abs(rope.x - float(x))
            if d <= float(tol) and d < best_d:
                best, best_d = rope, d
        return best

    def foothold_by_id(self, fh_id: int) -> Optional[Foothold]:
        for fh in self.footholds:
            if fh.id == int(fh_id):
                return fh
        return None


# ---------------------------------------------------------------------------
# 纯解析函数（零第三方依赖）
# ---------------------------------------------------------------------------
def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    """WZ 节点名排序键：纯数字按数值排，其余按字符串排。"""
    text = str(value)
    try:
        return (0, int(text))
    except (TypeError, ValueError):
        return (1, text)


def _as_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _sorted_items(node: Any) -> List[Tuple[str, Any]]:
    """对 dict 或 (name, value) 序列按 numeric_sort_key 排序。"""
    if isinstance(node, Mapping):
        items = list(node.items())
    elif isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
        items = []
        for entry in node:
            if isinstance(entry, Mapping) and "name" in entry:
                items.append((str(entry["name"]), entry))
            elif isinstance(entry, (tuple, list)) and len(entry) == 2:
                items.append((str(entry[0]), entry[1]))
    else:
        return []
    return sorted(items, key=lambda kv: numeric_sort_key(kv[0]))


def parse_footholds(node: Any) -> List[Foothold]:
    """解析 footholds。

    兼容两种 JSON 形态：
    1. 扁平列表 ``[{"id":..,"x1":..}, ...]``；
    2. WZ 风格嵌套 ``{layer: {group: {line: {...}}}}``。
    """
    entries: List[Tuple[int, int, int, Mapping[str, Any]]] = []

    def collect(obj: Any, layer: int, group: int, piece: int) -> None:
        if isinstance(obj, Mapping) and all(k in obj for k in ("x1", "y1", "x2", "y2")):
            entries.append((layer, group, piece, obj))
            return
        for name, child in _sorted_items(obj):
            if isinstance(obj, Mapping) and name in ("x1", "y1", "x2", "y2", "prev", "next", "force", "forbidFallDown"):
                continue
            collect(child, layer if layer else _as_int(name, layer), group, piece)

    _FH_KEYS = ("x1", "y1", "x2", "y2")
    if isinstance(node, Mapping) and all(k in node for k in _FH_KEYS):
        # 单个 foothold dict
        entries.append((0, 0, 0, node))
    elif (
        isinstance(node, Sequence)
        and not isinstance(node, (str, bytes))
        and all(isinstance(e, Mapping) and all(k in e for k in _FH_KEYS) for e in node)
    ):
        # 扁平列表形态：[{x1..}, ...]
        for piece, item in enumerate(node):
            entries.append((0, 0, piece, item))
    else:
        for layer_name, layer_node in _sorted_items(node):
            layer_id = _as_int(layer_name)
            if isinstance(layer_node, Mapping) and all(k in layer_node for k in _FH_KEYS):
                entries.append((layer_id, 0, 0, layer_node))
                continue
            for group_name, group_node in _sorted_items(layer_node):
                group_id = _as_int(group_name)
                if isinstance(group_node, Mapping) and all(k in group_node for k in _FH_KEYS):
                    entries.append((layer_id, group_id, 0, group_node))
                    continue
                for piece_name, piece_node in _sorted_items(group_node):
                    if isinstance(piece_node, Mapping) and all(k in piece_node for k in _FH_KEYS):
                        entries.append((layer_id, group_id, _as_int(piece_name), piece_node))

    result: List[Foothold] = []
    for idx, (layer, group, piece, values) in enumerate(entries, start=1):
        result.append(
            Foothold(
                id=_as_int(values.get("id"), idx),
                x1=_as_int(values.get("x1")),
                y1=_as_int(values.get("y1")),
                x2=_as_int(values.get("x2")),
                y2=_as_int(values.get("y2")),
                prev=_as_int(values.get("prev", values.get("previous")), 0),
                next=_as_int(values.get("next"), 0),
                layer=layer,
                group=group,
                force=_as_int(values.get("force"), 0),
                forbid_fall_down=_as_int(
                    values.get("forbidFallDown", values.get("forbid fall down")), 0
                ),
            )
        )
    return result


def parse_ladder_ropes(node: Any) -> List[LadderRope]:
    """解析 ladderRopes，按 ID 数值升序（上界索引就绪）。"""
    items: List[Tuple[str, Mapping[str, Any]]] = []
    if isinstance(node, Sequence) and not isinstance(node, (str, bytes, Mapping)):
        for entry in node:
            items.append((str(_as_int(entry.get("id"), len(items))), entry))
    else:
        items = [(str(k), v) for k, v in _sorted_items(node)]

    result: List[LadderRope] = []
    for name, values in items:
        if not isinstance(values, Mapping):
            continue
        if not all(k in values for k in ("x",)) or ("y1" not in values and "y2" not in values):
            continue
        is_ladder = bool(_as_int(values.get("l", values.get("isLadder")), 0))
        result.append(
            LadderRope(
                id=_as_int(values.get("id"), _as_int(name, len(result))),
                x=_as_int(values.get("x")),
                y1=_as_int(values.get("y1")),
                y2=_as_int(values.get("y2")),
                is_ladder=is_ladder,
                uf=_as_int(values.get("uf"), 0),
                page=_as_int(values.get("page"), 0),
            )
        )
    result.sort(key=lambda rope: rope.id)
    return result


def parse_portals(node: Any) -> List[Portal]:
    """解析 portals，含 toMap / 名称 / 类型别名。"""
    if isinstance(node, Mapping) and "x" in node:
        raw: List[Tuple[str, Mapping[str, Any]]] = [("0", node)]
    elif isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
        raw = [(str(_as_int(v.get("id"), i)), v) for i, v in enumerate(node) if isinstance(v, Mapping)]
    else:
        raw = [(str(k), v) for k, v in _sorted_items(node)]

    result: List[Portal] = []
    for name, values in raw:
        if not isinstance(values, Mapping) or "x" not in values or "y" not in values:
            continue
        portal_type = _as_int(
            values.get("pt", values.get("type", values.get("portal_type"))), 0
        )
        result.append(
            Portal(
                id=_as_int(values.get("id"), _as_int(name, len(result))),
                x=_as_int(values.get("x")),
                y=_as_int(values.get("y")),
                portal_type=portal_type,
                to_map=_as_int(values.get("tm", values.get("toMap")), 0),
                portal_name=str(values.get("pn", values.get("portalName", "")) or ""),
                to_name=str(values.get("tn", values.get("toName", "")) or ""),
            )
        )
    return result


def parse_mobs(node: Any) -> List[MobSpawn]:
    """解析 life -> mobs（type=='m'）。

    去重键为 ``(id, x, y)`` 而**非单一 id**：真实地图中同种怪物存在多个
    刷新点（实测 80 条 spawn 仅 2 个 id），按 id 去重会丢弃 91% 的刷怪点，
    直接导致 combat 阶段无目标可打。
    """
    if isinstance(node, Mapping) and "id" in node:
        raw: List[Mapping[str, Any]] = [node]
    elif isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
        raw = [v for v in node if isinstance(v, Mapping)]
    else:
        raw = [v for _k, v in _sorted_items(node)]

    result: List[MobSpawn] = []
    seen: set = set()
    for values in raw:
        if not isinstance(values, Mapping):
            continue
        nested = values.get("_raw")
        nested_map: Mapping[str, Any] = nested if isinstance(nested, Mapping) else {}
        life_type = str(values.get("type", nested_map.get("type", "m"))).lower()
        if life_type not in ("m", "monster", ""):
            continue
        mob_id = _as_int(values.get("id"), -1)
        if mob_id < 0:
            continue
        x = _as_int(values.get("x"), 0)
        y = _as_int(values.get("y"), 0)
        key = (mob_id, x, y)
        if key in seen:
            continue
        seen.add(key)
        result.append(
            MobSpawn(
                id=mob_id,
                x=x,
                y=y,
                foothold_id=_as_int(
                    values.get(
                        "fh",
                        values.get("foothold", values.get("footholdId", nested_map.get("fh"))),
                    ),
                    0,
                ),
            )
        )
    return result


def _decode_canvas_bytes(value: Any) -> Optional[bytes]:
    """将 JSON 中的 canvas 字段还原为 PNG 字节（可选，失败返回 None）。"""
    if value is None:
        return None
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        text = value.split(",", 1)[-1] if value.startswith("data:") else value
        try:
            return base64.b64decode(text, validate=True)
        except (ValueError, TypeError):
            return None
    return None


def _ceil_scale(value: int, scale: int) -> int:
    """按 2 的幂缩放并向上取整（WZ canvas 尺寸语义：``(v + s - 1) >> mag``）。"""
    if value <= 0 or scale <= 0:
        return 0
    return (int(value) + scale - 1) // scale


def parse_minimap(node: Any) -> MiniMapMeta:
    """解析 miniMap 元数据（world 尺寸 / 中心 / mag / canvas）。

    真实导出（MapleStory Classic WZJS v5）的 ``miniMap`` 只含
    ``width/height/centerX/centerY/magnification``，**不含 canvas 尺寸**。
    缺失时按 ``ceil(world / 2**mag)`` 推导——冒险岛客户端即以此缩小比例
    渲染小地图底图，向上取整可避免底图比实际视口小导致滚动上限被低估。
    """
    if not isinstance(node, Mapping):
        return MiniMapMeta()
    mag_value = _as_int(node.get("magnification", node.get("mag", 0)), 0)
    width = _as_int(node.get("width"), 0)
    height = _as_int(node.get("height"), 0)
    canvas_width = _as_int(node.get("canvasWidth", node.get("canvas_width")), 0)
    canvas_height = _as_int(node.get("canvasHeight", node.get("canvas_height")), 0)
    if canvas_width <= 0 or canvas_height <= 0:
        scale = 1 << max(0, mag_value)
        derived_w = _ceil_scale(width, scale)
        derived_h = _ceil_scale(height, scale)
        canvas_width = canvas_width if canvas_width > 0 else derived_w
        canvas_height = canvas_height if canvas_height > 0 else derived_h
    return MiniMapMeta(
        width=width,
        height=height,
        center_x=_as_int(node.get("centerX", node.get("center_x")), 0),
        center_y=_as_int(node.get("centerY", node.get("center_y")), 0),
        magnification=mag_value,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        canvas_raw=_decode_canvas_bytes(node.get("canvas")),
    )


def _vr_bounds_from_info(info: Mapping[str, Any]) -> Optional[Dict[str, int]]:
    """从 ``mapInfo.VRLeft/VRRight/VRTop/VRBottom`` 提取可视边界。

    真实导出无顶层 ``vrBounds``，但 431/738 张地图在 ``mapInfo`` 内提供这
    四个扁平键。输出格式与项目既有 WZ 读取路径（``wz_map_reader``）保持
    一致，便于下游统一消费。
    """
    keys = ("VRLeft", "VRRight", "VRTop", "VRBottom")
    if not all(isinstance(info.get(k), (int, float)) or str(info.get(k, "")).lstrip("-").isdigit() for k in keys):
        return None
    left = _as_int(info.get("VRLeft"))
    right = _as_int(info.get("VRRight"))
    top = _as_int(info.get("VRTop"))
    bottom = _as_int(info.get("VRBottom"))
    if right <= left or bottom <= top:
        return None
    return {
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "x": left,
        "y": top,
        "width": right - left,
        "height": bottom - top,
    }


def parse_map_dict(data: Mapping[str, Any], source: str = "json", source_path: str = "") -> MapData:
    """把统一 dict 结构解析为 :class:`MapData`（纯 Python，可单测）。

    该函数是 WZ 与 JSON 两条加载路径的共同汇聚点：上游只需产出相同键名
    的 dict，解析与索引构建逻辑完全一致。
    """
    if not isinstance(data, Mapping):
        raise MapLoadError("地图数据结构必须是映射对象")
    mini = parse_minimap(data.get("miniMap", data.get("minimap")))
    map_info = data.get("mapInfo")
    info: Mapping[str, Any] = map_info if isinstance(map_info, Mapping) else {}

    vr = data.get("vrBounds", data.get("vr_bounds"))
    vr_bounds: Optional[Dict[str, int]] = None
    if isinstance(vr, Mapping) and vr:
        vr_bounds = {str(k): _as_int(v) for k, v in vr.items()}
    else:
        vr_bounds = _vr_bounds_from_info(info)

    return MapData(
        map_id=_as_int(
            data.get("id", data.get("map_id", data.get("mapId"))), 0
        ),
        name=str(data.get("name", info.get("name", "")) or ""),
        street_name=str(
            data.get(
                "streetName",
                data.get("street_name", info.get("streetName", info.get("street_name", ""))),
            )
            or ""
        ),
        footholds=parse_footholds(data.get("footholds", [])),
        ladder_ropes=parse_ladder_ropes(data.get("ladderRopes", data.get("ladder_ropes", []))),
        portals=parse_portals(data.get("portals", [])),
        mobs=parse_mobs(data.get("mobs", data.get("life", []))),
        minimap=mini,
        vr_bounds=vr_bounds,
        hide_minimap=bool(_as_int(info.get("hideMinimap", data.get("hideMinimap")), 0)),
        source=source,
        source_path=source_path,
        raw=dict(data),
    )


# ---------------------------------------------------------------------------
# 加载器
# ---------------------------------------------------------------------------
class MapLoader:
    """统一地图加载器。

    ``root`` 为配置注入的地图根目录（相对工作区即可，遵循可移植性规则）。
    优先读取 JSON 导出（``<root>/json/<map_id>.json`` 或 ``<root>/<map_id>.json``），
    缺失时回退到 WZ .img（``<root>/Map/Map<n>/<9位id>.img``），WZ 解析后端
    延迟导入，缺库时抛 :class:`MapLoadError` 而不影响 JSON 路径。
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        iv_hex: str = "4D23C72B",
        parser_root: Optional[str | os.PathLike[str]] = None,
        feet_offset: float = 56.0,
    ) -> None:
        self.root = Path(root).expanduser()
        self.iv_hex = str(iv_hex)
        self.parser_root = Path(parser_root).expanduser() if parser_root else None
        self.feet_offset = float(feet_offset)
        self._cache: Dict[int, MapData] = {}
        self._lock = threading.RLock()
        self._wz_reader: Optional[Any] = None

    # -- 路径解析 ---------------------------------------------------------
    def _json_candidates(self, map_id: int) -> List[Path]:
        name = f"{int(map_id)}.json"
        return [
            self.root / "json" / name,
            self.root / "JSON" / name,
            self.root / name,
        ]

    def json_path(self, map_id: int) -> Path:
        for path in self._json_candidates(map_id):
            if path.is_file():
                return path
        return self._json_candidates(map_id)[0]

    def wz_path(self, map_id: int) -> Path:
        filename = f"{int(map_id):09d}.img"
        category = filename[0]
        return self.root / "Map" / f"Map{category}" / filename

    def source_signature(self, map_id: int) -> Tuple[Optional[int], Optional[int]]:
        """返回 (mtime_ns, size) 供上层判断地图数据是否变化。"""
        path = self.json_path(map_id)
        if not path.is_file():
            path = self.wz_path(map_id)
        try:
            stat = path.stat()
            return (int(stat.st_mtime_ns), int(stat.st_size))
        except OSError:
            return (None, None)

    # -- 加载 -------------------------------------------------------------
    def load_map(self, map_id: int, *, force: bool = False) -> MapData:
        """加载一张地图（带缓存）。JSON 优先，WZ 回退。"""
        map_id = int(map_id)
        with self._lock:
            if not force and map_id in self._cache:
                return self._cache[map_id]

            json_path = self.json_path(map_id)
            if json_path.is_file():
                try:
                    data = json.loads(json_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise MapLoadError(f"地图 JSON 解析失败 {json_path}: {exc}") from exc
                result = parse_map_dict(data, source="json", source_path=str(json_path))
                self._cache[map_id] = result
                return result

            wz_path = self.wz_path(map_id)
            if wz_path.is_file():
                data = self._load_wz_dict(map_id, wz_path)
                result = parse_map_dict(data, source="wz_img", source_path=str(wz_path))
                self._cache[map_id] = result
                return result

            raise MapLoadError(f"未找到地图数据：map_id={map_id}（checked JSON/WZ under {self.root}）")

    def _load_wz_dict(self, map_id: int, wz_path: Path) -> Dict[str, Any]:
        """延迟加载 wzpy 并把 .img 转成统一 dict。缺库时抛 MapLoadError。"""
        reader = self._get_wz_reader()
        try:
            return dict(reader.load_map(map_id))
        except Exception as exc:  # noqa: BLE001 - 第三方解析异常统一包装
            raise MapLoadError(f"WZ .img 解析失败 {wz_path}: {exc}") from exc

    def _get_wz_reader(self) -> Any:
        if self._wz_reader is not None:
            return self._wz_reader
        parser_root = self.parser_root or (self.root.parent / "wz_python_tool")
        if not parser_root.is_dir():
            raise MapLoadError(f"缺少 WZ 解析器目录：{parser_root}（请提供 JSON 导出或配置 parser_root）")
        try:
            from wzpy.crypto import WzKey  # type: ignore
            from wzpy.wz_image import WzImage  # type: ignore
        except ImportError as exc:  # pragma: no cover - 环境相关
            raise MapLoadError(f"WZ 解析器导入失败：{exc}") from exc
        self._wz_reader = _LazyWzReader(
            root=str(self.root),
            parser_root=str(parser_root),
            iv_hex=self.iv_hex,
            wz_key_cls=WzKey,
            wz_image_cls=WzImage,
        )
        return self._wz_reader

    def list_map_ids(self) -> Tuple[int, ...]:
        """列出根目录可用的地图 ID（JSON + WZ），稳定排序。"""
        found: set = set()
        for path in self.root.rglob("*.json"):
            stem = path.stem
            if stem.isdigit():
                found.add(int(stem))
        for path in self.root.rglob("*.img"):
            stem = path.stem
            if stem.isdigit():
                found.add(int(stem))
        return tuple(sorted(found))

    def clear_cache(self, map_id: Optional[int] = None) -> None:
        with self._lock:
            if map_id is None:
                self._cache.clear()
            else:
                self._cache.pop(int(map_id), None)


class _LazyWzReader:
    """对参考项目 wzpy 的最小适配封装（仅在 WZ 路径使用）。"""

    REQUIRED = ("info", "miniMap", "portal", "ladderRope", "foothold", "life")

    def __init__(
        self,
        root: str,
        parser_root: str,
        iv_hex: str,
        wz_key_cls: Any,
        wz_image_cls: Any,
    ) -> None:
        import sys

        if parser_root not in sys.path:
            sys.path.insert(0, parser_root)
        self.root = Path(root)
        self.key_cls = wz_key_cls
        self.image_cls = wz_image_cls
        clean = "".join(str(iv_hex).split())
        self.iv = bytes.fromhex(clean)
        if len(self.iv) != 4:
            raise MapLoadError("WZ 字符串密钥必须恰好 4 字节")

    @staticmethod
    def _children(node: Any) -> List[Any]:
        if node is None:
            return []
        try:
            return list(node.children())
        except Exception:
            return []

    @classmethod
    def _child(cls, node: Any, name: str) -> Any:
        if node is None:
            return None
        try:
            return node.child(str(name))
        except Exception:
            return None

    @classmethod
    def _value(cls, node: Any, name: str, default: Any = None) -> Any:
        child = cls._child(node, name)
        if child is None:
            return default
        try:
            value = child.value
        except Exception:
            return default
        return default if value is None else value

    @classmethod
    def _scalars(cls, node: Any) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for child in cls._children(node):
            if cls._children(child):
                continue
            try:
                value = child.value
            except Exception:
                continue
            if isinstance(value, (str, int, float, bool)) or value is None:
                result[str(child.name)] = value
        return result

    def _path(self, map_id: int) -> Path:
        filename = f"{int(map_id):09d}.img"
        category = filename[0]
        return self.root / "Map" / f"Map{category}" / filename

    def load_map(self, map_id: int) -> Dict[str, Any]:
        path = self._path(map_id)
        if not path.is_file():
            raise MapLoadError(f"缺少本地地图 IMG：{path}")
        image = self.image_cls.from_bytes(
            path.read_bytes(), key=self.key_cls(self.iv), name=path.name
        )
        root = image.parse_partial(only=self.REQUIRED)
        info = self._scalars(self._child(root, "info"))
        mini_node = self._child(root, "miniMap")
        mini_values = self._scalars(mini_node)
        canvas_node = self._child(mini_node, "canvas")

        mini_map: Dict[str, Any] = {
            "width": _as_int(mini_values.get("width")),
            "height": _as_int(mini_values.get("height")),
            "centerX": _as_int(mini_values.get("centerX")),
            "centerY": _as_int(mini_values.get("centerY")),
            "magnification": _as_int(mini_values.get("mag")),
            "canvasWidth": _as_int(getattr(canvas_node, "width", 0)),
            "canvasHeight": _as_int(getattr(canvas_node, "height", 0)),
        }

        vr_bounds = None
        if all(k in info for k in ("VRLeft", "VRRight", "VRTop", "VRBottom")):
            left, right = _as_int(info["VRLeft"]), _as_int(info["VRRight"])
            top, bottom = _as_int(info["VRTop"]), _as_int(info["VRBottom"])
            vr_bounds = {
                "left": left, "right": right, "top": top, "bottom": bottom,
                "x": left, "y": top, "width": right - left, "height": bottom - top,
            }

        return {
            "id": int(map_id),
            "name": f"Map_{int(map_id)}",
            "streetName": "WZ",
            "footholds": self._footholds(self._child(root, "foothold")),
            "ladderRopes": self._ropes(self._child(root, "ladderRope")),
            "portals": self._portals(self._child(root, "portal")),
            "mobs": self._life(self._child(root, "life")),
            "miniMap": mini_map,
            "vrBounds": vr_bounds,
        }

    def _footholds(self, root: Any) -> List[Dict[str, Any]]:
        entries: List[Tuple[int, int, int, Any]] = []
        for layer in sorted(self._children(root), key=lambda n: numeric_sort_key(n.name)):
            for group in sorted(self._children(layer), key=lambda n: numeric_sort_key(n.name)):
                for line in sorted(self._children(group), key=lambda n: numeric_sort_key(n.name)):
                    if any(self._child(line, k) is None for k in ("x1", "y1", "x2", "y2")):
                        continue
                    entries.append((
                        _as_int(layer.name), _as_int(group.name), _as_int(line.name), line,
                    ))
        return [
            {
                "id": idx,
                "x1": _as_int(self._value(line, "x1")),
                "y1": _as_int(self._value(line, "y1")),
                "x2": _as_int(self._value(line, "x2")),
                "y2": _as_int(self._value(line, "y2")),
                "prev": _as_int(self._value(line, "prev")),
                "next": _as_int(self._value(line, "next")),
                "force": _as_int(self._value(line, "force")),
                "forbidFallDown": _as_int(self._value(line, "forbidFallDown")),
            }
            for idx, (_l, _g, _p, line) in enumerate(entries, start=1)
        ]

    def _ropes(self, root: Any) -> List[Dict[str, Any]]:
        result = []
        for node in sorted(self._children(root), key=lambda n: numeric_sort_key(n.name)):
            values = self._scalars(node)
            if "x" not in values:
                continue
            result.append({
                "id": _as_int(node.name, len(result)),
                "x": _as_int(values.get("x")),
                "y1": _as_int(values.get("y1")),
                "y2": _as_int(values.get("y2")),
                "l": _as_int(values.get("l")),
                "uf": _as_int(values.get("uf")),
                "page": _as_int(values.get("page")),
            })
        return result

    def _portals(self, root: Any) -> List[Dict[str, Any]]:
        result = []
        for node in sorted(self._children(root), key=lambda n: numeric_sort_key(n.name)):
            values = self._scalars(node)
            if "x" not in values or "y" not in values:
                continue
            result.append({
                "id": _as_int(node.name, len(result)),
                "x": _as_int(values.get("x")),
                "y": _as_int(values.get("y")),
                "pt": _as_int(values.get("pt")),
                "tm": _as_int(values.get("tm")),
                "pn": str(values.get("pn", "") or ""),
                "tn": str(values.get("tn", "") or ""),
            })
        return result

    def _life(self, root: Any) -> List[Dict[str, Any]]:
        result, seen = [], set()
        for node in sorted(self._children(root), key=lambda n: numeric_sort_key(n.name)):
            values = self._scalars(node)
            if str(values.get("type", "")).lower() not in ("m", ""):
                continue
            mob_id = _as_int(values.get("id"), -1)
            if mob_id < 0 or mob_id in seen:
                continue
            seen.add(mob_id)
            result.append({"id": mob_id})
        return result
