"""map_data/map_reader.py
=====================================================================
地图标题 ROI 检测 + 模糊匹配 + 画布消歧（Phase 2 / Map Reader）。

严格实现 SKILL.md Step 3 / Phase 2-1 对地图标题识别的要求：

* 标题 ROI 在做文本签名检查之前**严格 clamp**（防止明亮天空把 OCR 裁剪框
  撑大），归一化坐标与像素坐标互转；
* 罗马数字同名异形归一化：``I/II/III/IV/1/l/|`` 等混淆形态统一，
  ``V/X`` 与阿拉伯数字互转，消除 OCR 常见的 1↔l↔I 误识；
* 去掉尾缀歧义（频道号、括号备注、空白/标点噪声）；
* 对 aliases JSON 做模糊匹配（编辑距离 + 归一化相等优先），返回带分数的
  候选列表；
* 多候选同名地图用画布匹配做消歧（canvas-match fallback/verification），
  画布比对函数通过回调注入，核心决策为纯 Python。

可测试性：所有归一化、编辑距离、候选匹配、ROI clamp 都是纯 Python 函数，
不导入 cv2/numpy；图像侧（签名、OCR）通过构造参数注入。
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "TitleMatch",
    "MapCandidate",
    "normalize_roman_token",
    "normalize_title",
    "edit_distance",
    "similarity",
    "clamp_roi",
    "normalized_roi_to_pixels",
    "title_text_signature",
    "load_aliases",
    "fuzzy_match_title",
    "disambiguate_by_canvas",
    "MapTitleReader",
    "index_titles_from_maps",
    "load_title_index",
    "save_title_index",
    "candidates_from_titles",
]


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TitleMatch:
    """一次标题匹配结果。"""

    map_id: int
    canonical: str
    score: float
    raw_title: str = ""
    method: str = ""


@dataclass(frozen=True)
class MapCandidate:
    """可供识别的地图候选（来自地图索引）。"""

    map_id: int
    names: Tuple[str, ...] = ()  # 规范化后的别名（已含主名）
    canvas_key: str = ""  # 画布消歧键（可选）

    def __post_init__(self) -> None:  # pragma: no cover - dataclass frozen 校验位
        if self.map_id < 0:
            raise ValueError("map_id 不能为负")


# ---------------------------------------------------------------------------
# 归一化（纯 Python）
# ---------------------------------------------------------------------------
# OCR 常见混淆：小写 l、竖线、数字 1 都视为罗马 I 的候选形态。
# 逐字符 -> 罗马位值；连续罗马段整体按标准减法规则解析（IV=4, IX=9）。
_ROMAN_CHAR_VALUE: Dict[str, int] = {
    "i": 1, "l": 1, "|": 1, "Ⅰ": 1, "ⅰ": 1, "ｌ": 1,
    "v": 5, "Ⅴ": 5, "ⅴ": 5, "Ｖ": 5,
    "x": 10, "Ⅹ": 10, "ⅹ": 10, "Ｘ": 10,
}
_ROMAN_VALUE_CHAR = {1: "I", 5: "V", 10: "X"}
# 仅 I/V/X 组合（地图标题常见序号范围），完整匹配以保护普通单词。
_VALID_ROMAN_RE = re.compile(r"X{0,3}(?:IX|IV|V?I{0,3})\Z")

# 尾缀噪声：频道、行数标记、括号备注等。
_SUFFIX_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"[\(（][^\)）]*[\)）]\s*$"),
    re.compile(r"\[[^\]]*\]\s*$"),
    re.compile(r"\bch(?:annel)?\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"\s*第\s*\d+\s*线\s*$"),
)


def _roman_value(segment: str) -> Optional[int]:
    """把连续罗马字符段按标准减法规则求值；非法段返回 None。

    ``segment`` 内每个字符须来自 ``_ROMAN_CHAR_VALUE``（i/l/|/v/x 及其
    Unicode 形近体）。先用位值序列拼成标准罗马串并用正则验证，避免把
    普通英文单词（如 ``"mix"``）误判为数字。
    """
    if not segment:
        return None
    values = [_ROMAN_CHAR_VALUE.get(ch) for ch in segment.lower()]
    if any(v is None for v in values):
        return None
    std = "".join(_ROMAN_VALUE_CHAR[int(v)] for v in values)  # type: ignore[arg-type]
    if _VALID_ROMAN_RE.fullmatch(std) is None:
        return None
    total = 0
    nums = [int(v) for v in values]
    for idx, value in enumerate(nums):
        if idx + 1 < len(nums) and value < nums[idx + 1]:
            total -= value
        else:
            total += value
    return total


def normalize_roman_token(token: str) -> str:
    """把 token 中的罗马/混淆数字归一为阿拉伯数字串。

    连续罗马字符先成段（如 ``IV``、``III``、``l``），按标准罗马规则整体
    求值；阿拉伯数字串原样保留；普通字母原样保留。
    例：``"III"``->``"3"``、``"IV"``->``"4"``、``"神木村l"``->``"神木村1"``。
    """
    text = token.strip()
    if not text:
        return ""
    out: List[str] = []
    i = 0
    chars = list(text)
    while i < len(chars):
        ch = chars[i]
        if ch.lower() in _ROMAN_CHAR_VALUE:
            # 聚合成连续罗马段（仅 i/l/|/v/x 及形近体）。
            j = i + 1
            while j < len(chars) and chars[j].lower() in _ROMAN_CHAR_VALUE:
                j += 1
            segment = "".join(chars[i:j])
            value = _roman_value(segment)
            if value is not None:
                out.append(str(value))
            else:
                out.append(segment)
            i = j
        elif ch.isdigit():
            j = i + 1
            while j < len(chars) and chars[j].isdigit():
                j += 1
            out.append("".join(chars[i:j]))
            i = j
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def normalize_title(raw: str, aliases: Optional[Mapping[str, str]] = None) -> str:
    """规范化地图标题，供模糊匹配使用。

    步骤：Unicode NFKC -> 去尾缀噪声 -> 小写化 -> 逐 token 罗马数字归一 ->
    去非字母数字空白 -> 应用别名表（键为规范化形态，值为规范名）。
    """
    if not isinstance(raw, str):
        return ""
    text = unicodedata.normalize("NFKC", raw).strip()
    for pattern in _SUFFIX_PATTERNS:
        text = pattern.sub("", text).strip()
    text = text.lower()
    # 按非字母数字切分，逐段归一后拼接（去掉分隔噪声）；竖线 | 是罗马 I
    # 的 OCR 形近体，必须保留在段内而非当作分隔符。
    parts = re.split(r"[^\w\u4e00-\u9fff|]+", text, flags=re.UNICODE)
    normalized = "".join(normalize_roman_token(part) for part in parts if part)
    if aliases:
        normalized = str(aliases.get(normalized, aliases.get(normalized.upper(), normalized)))
        normalized = normalized.lower()
    return normalized


def edit_distance(a: str, b: str) -> int:
    """Levenshtein 编辑距离（纯 Python，O(len(a)*len(b))）。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + cost,
            ))
        previous = current
    return previous[-1]


def similarity(a: str, b: str) -> float:
    """归一相似度 0..1（1 - 编辑距离/最大长度）。"""
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - edit_distance(a, b) / longest


# ---------------------------------------------------------------------------
# ROI clamp（纯 Python）
# ---------------------------------------------------------------------------
def clamp_roi(
    roi: Sequence[float],
    frame_size: Tuple[int, int],
    *,
    max_h_ratio: float = 0.18,
    min_size: int = 8,
) -> Tuple[int, int, int, int]:
    """严格钳制标题 ROI 到帧内并限制最大高度，防止亮天空撑大 OCR 裁剪。

    ``roi`` 可为像素 ``(x,y,w,h)`` 或归一化 ``(nx,ny,nw,nh)``（当所有分量
    <=1 时视为归一化）。返回像素 ``(x,y,w,h)``。
    """
    if len(roi) != 4:
        raise ValueError("ROI 必须为 (x, y, w, h) 四元")
    fw, fh = int(frame_size[0]), int(frame_size[1])
    if fw <= 0 or fh <= 0:
        raise ValueError("帧尺寸必须为正")
    values = [float(v) for v in roi]
    if all(0.0 <= v <= 1.0 for v in values):
        x, y = values[0] * fw, values[1] * fh
        w, h = values[2] * fw, values[3] * fh
    else:
        x, y, w, h = values
    x = max(0, min(fw - 1, math.floor(x + 0.5)))
    y = max(0, min(fh - 1, math.floor(y + 0.5)))
    w = max(min_size, min(fw - x, math.floor(w + 0.5)))
    max_h = max(min_size, math.floor(fh * float(max_h_ratio) + 0.5))
    h = max(min_size, min(max_h, fh - y, math.floor(h + 0.5)))
    return (x, y, w, h)


def normalized_roi_to_pixels(roi: Sequence[float], frame_size: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """归一化 ``(nx,ny,nw,nh)`` 转像素 ROI（半进位），不做高度特化钳制。"""
    fw, fh = int(frame_size[0]), int(frame_size[1])
    nx, ny, nw, nh = (float(v) for v in roi)
    x = max(0, min(fw - 1, math.floor(nx * fw + 0.5)))
    y = max(0, min(fh - 1, math.floor(ny * fh + 0.5)))
    w = max(1, min(fw - x, math.floor(nw * fw + 0.5)))
    h = max(1, min(fh - y, math.floor(nh * fh + 0.5)))
    return (x, y, w, h)


def title_text_signature(lines: Sequence[Any]) -> str:
    """把 OCR 行结果拼成稳定文本签名（用于判断标题是否变化）。"""
    parts: List[str] = []
    for line in lines:
        if isinstance(line, Mapping):
            text = str(line.get("text", ""))
        elif hasattr(line, "text"):
            text = str(line.text)
        else:
            text = str(line)
        if text.strip():
            parts.append(text.strip())
    return "|".join(parts)


# ---------------------------------------------------------------------------
# 别名与模糊匹配
# ---------------------------------------------------------------------------
def load_aliases(path: str | Path) -> Dict[str, str]:
    """加载别名 JSON。支持 ``{"alias":"canonical"}`` 或 ``{"aliases":{...}}``。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("别名 JSON 顶层必须是对象")
    table = data.get("aliases", data)
    if not isinstance(table, Mapping):
        raise ValueError("aliases 字段必须是对象")
    normalized: Dict[str, str] = {}
    for key, value in table.items():
        normalized[normalize_title(str(key))] = str(value)
    return normalized


def index_titles_from_maps(
    root: str | Path,
    *,
    max_maps: Optional[int] = None,
) -> Dict[int, List[str]]:
    """扫描地图 JSON 索引，提取 ``地图 ID -> 标题别名`` 表。

    只读 ``name`` / ``mapInfo.mapName`` / ``mapInfo.streetName`` 三个字段；
    缺失标题的地图不入表（大多数导出只有 ``miniMap`` 与 ``footholds``）。
    解析失败的单个文件跳过，不影响整表构建。
    """
    base = Path(root)
    titles: Dict[int, List[str]] = {}
    count = 0
    files = sorted(base.glob("*.json")) if base.is_dir() else []
    for path in files:
        if max_maps is not None and count >= int(max_maps):
            break
        count += 1
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        info = data.get("mapInfo") or {}
        try:
            map_id = int(data.get("mapId") or path.stem)
        except (TypeError, ValueError):
            continue
        names: List[str] = []
        for value in (
            data.get("name"),
            info.get("mapName") if isinstance(info, Mapping) else None,
            info.get("streetName") if isinstance(info, Mapping) else None,
        ):
            text = str(value or "").strip()
            if text and text not in names:
                names.append(text)
        if names:
            titles[map_id] = names
    return titles


def load_title_index(path: str | Path) -> Dict[int, List[str]]:
    """读取标题索引文件；缺失或损坏返回空表（不阻断启动）。"""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, Mapping):
        return {}
    table = data.get("titles", data)
    if not isinstance(table, Mapping):
        return {}
    out: Dict[int, List[str]] = {}
    for key, value in table.items():
        try:
            map_id = int(key)
        except (TypeError, ValueError):
            continue
        if isinstance(value, str):
            names = [value]
        elif isinstance(value, (list, tuple)):
            names = [str(v).strip() for v in value if str(v).strip()]
        else:
            continue
        if names:
            out[map_id] = names
    return out


def save_title_index(path: str | Path, titles: Mapping[int, Sequence[str]]) -> bool:
    """原子写回标题索引（``tmp + replace``）；失败返回 False，不抛异常。

    索引属于可重建的缓存：磁盘只读、权限不足等情况下静默失败即可，
    识别功能退化为「每次启动重新扫描地图 JSON」。
    """
    p = Path(path)
    payload = {
        "version": 1,
        "titles": {
            str(int(k)): [str(v) for v in values]
            for k, values in sorted(titles.items(), key=lambda kv: int(kv[0]))
        },
    }
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(p)
    except OSError:
        return False
    return True


def candidates_from_titles(titles: Mapping[int, Sequence[str]]) -> List[MapCandidate]:
    """把标题表转成 ``MapCandidate`` 列表（空名过滤）。"""
    out: List[MapCandidate] = []
    for map_id, names in sorted(titles.items(), key=lambda kv: int(kv[0])):
        cleaned = tuple(str(n).strip() for n in names if str(n).strip())
        if cleaned:
            out.append(MapCandidate(int(map_id), cleaned))
    return out


def fuzzy_match_title(
    raw_title: str,
    candidates: Sequence[MapCandidate],
    *,
    aliases: Optional[Mapping[str, str]] = None,
    threshold: float = 0.55,
) -> List[TitleMatch]:
    """对候选地图做模糊匹配，返回按分数降序的结果列表。

    * 归一化完全相等得满分 1.0；
    * 否则对候选每个别名计算 ``similarity``，取最高分；
    * ``aliases`` 同时作用于标题与候选名，消除 OCR 异形。
    """
    query = normalize_title(raw_title, aliases)
    if not query:
        return []
    results: List[TitleMatch] = []
    for candidate in candidates:
        best = 0.0
        best_name = ""
        for name in candidate.names:
            norm = normalize_title(name, aliases)
            if not norm:
                continue
            score = 1.0 if norm == query else similarity(query, norm)
            # 前缀包含关系给予较强信号（标题常被截断）。
            if norm in query or query in norm:
                score = max(score, 0.85)
            if score > best:
                best, best_name = score, name
        if best >= float(threshold):
            results.append(TitleMatch(
                map_id=candidate.map_id,
                canonical=best_name,
                score=best,
                raw_title=raw_title,
                method="exact" if best == 1.0 else "fuzzy",
            ))
    results.sort(key=lambda m: (-m.score, m.map_id))
    return results


def disambiguate_by_canvas(
    matches: Sequence[TitleMatch],
    candidates: Sequence[MapCandidate],
    canvas_score_fn: Callable[[int], float],
    *,
    min_score: float = 0.6,
) -> Optional[TitleMatch]:
    """当多个候选同名/近名时，用画布匹配分数消歧。

    ``canvas_score_fn(map_id)`` 返回该地图画布与当前帧的匹配分（0..1）。
    分数最高且超过 ``min_score`` 的候选胜出；无候选达标返回 None。
    """
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    by_id = {c.map_id: c for c in candidates}
    best: Optional[TitleMatch] = None
    best_score = float("-inf")
    for match in matches:
        candidate = by_id.get(match.map_id)
        if candidate is None or not candidate.canvas_key:
            continue
        try:
            score = float(canvas_score_fn(match.map_id))
        except Exception:  # noqa: BLE001 - 画布比对失败不阻断
            continue
        combined = score * 0.7 + match.score * 0.3
        if score >= float(min_score) and combined > best_score:
            best, best_score = match, combined
    return best


# ---------------------------------------------------------------------------
# 编排器
# ---------------------------------------------------------------------------
class MapTitleReader:
    """标题识别编排：OCR -> 归一化 -> 模糊匹配 -> 画布消歧。

    图像裁剪与 OCR 通过构造参数注入，保持本类与 cv2/rapidocr 解耦：

    * ``crop_fn(frame, roi) -> image``：从帧裁出标题区域（注入）；
    * ``ocr_callable(image) -> lines``：同步 OCR（注入，通常是 worker 的轻量适配器）；
    * ``canvas_score_fn(map_id) -> float``：画布消歧打分（注入，可选）。
    """

    def __init__(
        self,
        candidates: Sequence[MapCandidate],
        *,
        aliases_path: Optional[str | Path] = None,
        aliases: Optional[Mapping[str, str]] = None,
        roi: Sequence[float] = (0.0, 0.0, 0.35, 0.08),
        max_h_ratio: float = 0.18,
        threshold: float = 0.55,
        crop_fn: Optional[Callable[[Any, Tuple[int, int, int, int]], Any]] = None,
        ocr_callable: Optional[Callable[[Any], Any]] = None,
        canvas_score_fn: Optional[Callable[[int], float]] = None,
    ) -> None:
        self.candidates = tuple(candidates)
        self.aliases: Dict[str, str] = dict(aliases or {})
        if aliases_path is not None:
            self.aliases.update(load_aliases(aliases_path))
        self.roi = tuple(roi)
        self.max_h_ratio = float(max_h_ratio)
        self.threshold = float(threshold)
        self._crop_fn = crop_fn
        self._ocr_callable = ocr_callable
        self._canvas_score_fn = canvas_score_fn
        self._last_signature = ""
        self._last_match: Optional[TitleMatch] = None

    def crop_title(self, frame: Any, frame_size: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """计算并（若注入 crop_fn）裁出严格 clamp 后的标题 ROI。"""
        clamped = clamp_roi(self.roi, frame_size, max_h_ratio=self.max_h_ratio)
        if self._crop_fn is not None:
            self._crop_fn(frame, clamped)
        return clamped

    def identify(self, frame: Any, frame_size: Tuple[int, int]) -> Optional[TitleMatch]:
        """执行一次完整识别。OCR 不可用时返回上一次结果。"""
        roi = self.crop_title(frame, frame_size)
        if self._crop_fn is None or self._ocr_callable is None:
            return self._last_match
        image = self._crop_fn(frame, roi)
        lines = self._ocr_callable(image)
        signature = title_text_signature(
            [{"text": l.text} if hasattr(l, "text") else l for l in (lines or ())]
        )
        if not signature:
            return self._last_match
        # 无论是否匹配成功都留存原文：网页端要能显示「识别到什么标题」，
        # 否则索引未覆盖时用户只能看到一个空字段，无法判断是 OCR 还是匹配的问题。
        self._last_signature = signature
        raw_title = signature.replace("|", " ")
        matches = fuzzy_match_title(
            raw_title, self.candidates, aliases=self.aliases, threshold=self.threshold
        )
        if not matches:
            return self._last_match
        chosen = matches[0]
        if len(matches) > 1 and self._canvas_score_fn is not None:
            disambiguated = disambiguate_by_canvas(
                matches, self.candidates, self._canvas_score_fn
            )
            if disambiguated is not None:
                chosen = disambiguated
        self._last_match = chosen
        return chosen

    @property
    def last_signature(self) -> str:
        """最近一次 OCR 文本签名（匹配失败时也保留）。"""
        return self._last_signature

    @property
    def last_match(self) -> Optional[TitleMatch]:
        return self._last_match
