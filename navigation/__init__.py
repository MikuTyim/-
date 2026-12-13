"""navigation 包：物理、平台图、寻路与导航 FSM（Phase 3）。"""

from .physics import PhysicsProfile, DEFAULT_PHYSICS
from .platform_graph import PlatformGraph, build_platform_graph, GraphNode, GraphEdge
from .path_planner import PathPlanner, PathResult, PathStep, plan_path
from .navigator import (
    PlatformNavigator,
    NavState,
    NavCommand,
    NavObservation,
    NavIntent,
)
from .world_graph import WorldGraph, WorldRoute, WorldEdge, WorldNode, build_world_graph
from .world_navigator import (
    WorldNavigator,
    WorldNavState,
    WorldNavIntent,
    build_world_navigator,
)

__all__ = [
    "PhysicsProfile",
    "DEFAULT_PHYSICS",
    "PlatformGraph",
    "build_platform_graph",
    "GraphNode",
    "GraphEdge",
    "PathPlanner",
    "PathResult",
    "PathStep",
    "plan_path",
    "PlatformNavigator",
    "NavState",
    "NavCommand",
    "NavObservation",
    "NavIntent",
    "WorldGraph",
    "WorldRoute",
    "WorldEdge",
    "WorldNode",
    "build_world_graph",
    "WorldNavigator",
    "WorldNavState",
    "WorldNavIntent",
    "build_world_navigator",
]
