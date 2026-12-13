"""navigation/physics.py
===================================================================
标定物理参数与可达性数学（Phase 3 / PhysicsProfile）。

按 SKILL.md Phase 3-1 实现：

* 参数化 ``gravity`` (~2000 px/s^2)、``jump_vy0`` (~-555 px/s)、
  ``max_fall_speed`` (~670)、``walk_speed`` (125 px/s，按
  ``character_speed_pct`` 在 [50..200] 缩放)、``feet_offset`` (~56 px)、
  ``obs_lag_sec`` (~0.115s)、``teleport_dist_x/y`` (40..500 px)，
  以及 ``down_jump`` 的 press/hold 时序。
* 提供可达性数学：最大跳跃高度、滞空时间、水平跳跃/下落可达距离，
  供 platform_graph 生成边、navigator 估算按键时长。
* ``from_json`` 从配置注入路径加载；遵循可移植性规则——本模块不
  硬编码任何盘符或绝对路径，调用方传入 path。

纯标准库实现，可在无 numpy/cv2 环境下完整单测。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

__all__ = [
    "PhysicsProfile",
    "DEFAULT_PHYSICS",
    "clamp",
    "effective_walk_speed",
    "max_jump_height",
    "jump_apex_time",
    "jump_flight_time",
    "jump_reach_x",
    "fall_time",
    "climb_time",
    "teleport_distance",
    "horizontal_hold_time",
]


# 参数允许区间（SKILL.md Phase 3-1）
SPEED_PCT_MIN = 50.0
SPEED_PCT_MAX = 200.0
TELEPORT_MIN = 40.0
TELEPORT_MAX = 500.0


def clamp(value: float, lo: float, hi: float) -> float:
    """把 value 钳制到 [lo, hi]。"""
    return max(float(lo), min(float(hi), float(value)))


@dataclass
class PhysicsProfile:
    """一整套标定后的角色物理参数。

    所有时间单位为秒、距离单位为像素、速度 px/s、加速度 px/s^2。
    默认值取自 SKILL.md Phase 3-1 的推荐标定值。
    """

    gravity: float = 2000.0
    jump_vy0: float = -555.0          # 起跳初速度（向上为负，屏幕坐标 y 向下）
    max_fall_speed: float = 670.0
    walk_speed: float = 125.0
    character_speed_pct: float = 100.0
    feet_offset: float = 56.0
    obs_lag_sec: float = 0.115
    teleport_dist_x: float = 140.0
    teleport_dist_y: float = 120.0
    down_jump_press_ms: int = 40
    down_jump_hold_ms: int = 90
    # 边构建/导航用的安全裕度（SKILL.md Phase 3-2 cliff safety 8.5–11.5px）
    cliff_margin_px: float = 10.0
    post_jump_lockout_ms: int = 150
    settle_rest_ms: int = 80
    # 跳跃可达性安全系数：<1 表示留出余量，避免贴边跳失败
    jump_reach_safety: float = 0.90

    def __post_init__(self) -> None:
        self.character_speed_pct = clamp(
            self.character_speed_pct, SPEED_PCT_MIN, SPEED_PCT_MAX
        )
        self.teleport_dist_x = clamp(
            self.teleport_dist_x, TELEPORT_MIN, TELEPORT_MAX
        )
        self.teleport_dist_y = clamp(
            self.teleport_dist_y, TELEPORT_MIN, TELEPORT_MAX
        )
        # 物理非负约束，防止除零/负时间
        self.gravity = max(1e-6, float(self.gravity))
        self.max_fall_speed = max(1e-6, float(self.max_fall_speed))
        self.walk_speed = max(0.0, float(self.walk_speed))
        self.feet_offset = float(self.feet_offset)
        self.obs_lag_sec = max(0.0, float(self.obs_lag_sec))
        self.jump_reach_safety = clamp(self.jump_reach_safety, 0.5, 1.0)

    # -- 派生量 ------------------------------------------------------------
    @property
    def effective_walk_speed(self) -> float:
        """按 character_speed_pct 缩放后的实际水平速度。"""
        return effective_walk_speed(self.walk_speed, self.character_speed_pct)

    def eff_wx(self, wx: float, vx: float) -> float:
        """观测延迟补偿后的有效世界 X（SKILL.md Phase 3-2 绳索抓取）。"""
        return float(wx) + float(vx) * self.obs_lag_sec

    def teleport_distance(self) -> float:
        """合成传送距离（欧氏），供可达性判定。"""
        return math.hypot(self.teleport_dist_x, self.teleport_dist_y)

    # -- 可达性数学 --------------------------------------------------------
    def max_jump_height(self) -> float:
        """从起跳点可达的最大上升高度（像素，恒为正）。"""
        return max_jump_height(self.jump_vy0, self.gravity)

    def jump_apex_time(self) -> float:
        """到达跳跃顶点所需时间（秒）。"""
        return jump_apex_time(self.jump_vy0, self.gravity)

    def flight_time_to(self, dy: float) -> float:
        """起跳后落到相对高度 dy（向上为正）所需的时间（秒）。

        dy > 0 表示目标高于起跳点；返回 None 语义由调用方用 inf 表达——
        这里当目标高于最大跳跃高度时返回 ``math.inf`` 表示不可达。
        """
        return jump_flight_time(self.jump_vy0, self.gravity, dy)

    def jump_reach_x(self, dy: float = 0.0) -> float:
        """起跳并落到相对高度 dy 时可覆盖的水平距离（含安全系数）。"""
        return jump_reach_x(
            self.jump_vy0,
            self.gravity,
            dy,
            self.effective_walk_speed,
            self.jump_reach_safety,
        )

    def fall_time(self, drop_px: float) -> float:
        """从静止下落 drop_px 的时间（考虑 max_fall_speed 限速）。"""
        return fall_time(drop_px, self.gravity, self.max_fall_speed)

    def climb_time(self, vertical_px: float) -> float:
        """沿绳/梯爬升 vertical_px 的粗略时间（默认 120px/s 爬速）。"""
        return climb_time(vertical_px)

    # -- 配置序列化 --------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "PhysicsProfile":
        """从 dict/Mapping 构造，忽略未知键，缺失键用默认值。"""
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        return cls(**kwargs)

    @classmethod
    def from_json(cls, path: str | Path) -> "PhysicsProfile":
        """从 JSON 文件加载；路径由调用方注入（不硬编码）。"""
        p = Path(path)
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, Mapping):
            raise ValueError("physics profile JSON must be an object")
        return cls.from_mapping(data)


# 默认档位（供无配置文件时直接构造）
DEFAULT_PHYSICS = PhysicsProfile()


# ---------------------------------------------------------------------------
# 纯函数形式的可达性数学（便于直接单测）
# ---------------------------------------------------------------------------
def effective_walk_speed(base_speed: float, speed_pct: float) -> float:
    """base_speed 按 speed_pct 缩放，speed_pct 钳制在 [50,200]。"""
    pct = clamp(speed_pct, SPEED_PCT_MIN, SPEED_PCT_MAX)
    return max(0.0, float(base_speed)) * pct / 100.0


def max_jump_height(jump_vy0: float, gravity: float) -> float:
    """v0^2 / (2g)，返回正的上升高度。"""
    v0 = abs(float(jump_vy0))
    g = max(1e-6, float(gravity))
    return (v0 * v0) / (2.0 * g)


def jump_apex_time(jump_vy0: float, gravity: float) -> float:
    """|v0| / g。"""
    return abs(float(jump_vy0)) / max(1e-6, float(gravity))


def jump_flight_time(jump_vy0: float, gravity: float, dy: float) -> float:
    """求跳跃落到相对高度 dy 的时刻（向下为正的屏幕坐标系）。

    v0 = |jump_vy0| 为向上初速大小。以向下为正建立位移方程：

        s(t) = -v0*t + 0.5*g*t^2

    目标相对起跳点的位移 s = -dy（dy 向上为正，故落到更高处 dy>0
    对应负位移）。解 0.5*g*t^2 - v0*t + dy = 0 的较大正根：

        t = (v0 + sqrt(v0^2 - 2*g*dy)) / g

    当 dy > 最大上升高度时判别式为负、无物理解，返回 ``math.inf``。
    dy=0 时 t=2*v0/g（落回原高度），dy=h 时 t=v0/g（顶点），
    目标越高滞空越短——与物理直觉一致。
    """
    v0 = abs(float(jump_vy0))
    g = max(1e-6, float(gravity))
    h = (v0 * v0) / (2.0 * g)
    if float(dy) > h:
        return math.inf
    disc = v0 * v0 - 2.0 * g * float(dy)
    disc = max(0.0, disc)
    return (v0 + math.sqrt(disc)) / g


def jump_reach_x(
    jump_vy0: float,
    gravity: float,
    dy: float,
    walk_speed: float,
    safety: float = 0.90,
) -> float:
    """水平可达距离 = 落点滞空时间 * 水平速度 * 安全系数。"""
    t = jump_flight_time(jump_vy0, gravity, dy)
    if math.isinf(t):
        return 0.0
    return max(0.0, float(walk_speed)) * t * clamp(safety, 0.0, 1.0)


def fall_time(drop_px: float, gravity: float, max_fall_speed: float) -> float:
    """从静止下落 drop_px 的时间，考虑终端速度限速。

    先匀加速到 max_fall_speed，之后匀速。
    """
    d = max(0.0, float(drop_px))
    g = max(1e-6, float(gravity))
    vmax = max(1e-6, float(max_fall_speed))
    t_accel = vmax / g
    d_accel = 0.5 * g * t_accel * t_accel
    if d <= d_accel:
        return math.sqrt(2.0 * d / g)
    return t_accel + (d - d_accel) / vmax


def climb_time(vertical_px: float, climb_speed: float = 120.0) -> float:
    """沿绳/梯爬升距离的时间（速度默认 120px/s）。"""
    return max(0.0, float(vertical_px)) / max(1e-6, float(climb_speed))


def teleport_distance(dist_x: float, dist_y: float) -> float:
    """合成传送距离（欧氏）。两分量会按 [40,500] 钳制。"""
    x = clamp(dist_x, TELEPORT_MIN, TELEPORT_MAX)
    y = clamp(dist_y, TELEPORT_MIN, TELEPORT_MAX)
    return math.hypot(x, y)


def horizontal_hold_time(distance_px: float, walk_speed: float) -> float:
    """水平移动 distance_px 需要按住方向键的时长（秒）。"""
    return max(0.0, float(distance_px)) / max(1e-6, float(walk_speed))
