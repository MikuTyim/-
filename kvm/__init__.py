"""kvm 包：帧捕获、HID 输出端与高优接管（Phase 1 / 单机窗口模式）。"""

from .shm_capture import KvmFrameGrabber, ShmFrameSource, LocalWindowFrameSource
from .window_capture import WindowFrameSource, WindowInfo, WindowNotFoundError
from .hid_client import HidClient, InputEvent, TcpHidGateway
from .local_input import LocalInputBackend
from .character_actions import CharacterActions
from .override_server import KvmOverrideServer, KvmOverrideMover, NullMouseSink

__all__ = [
    "KvmFrameGrabber",
    "ShmFrameSource",
    "LocalWindowFrameSource",
    "WindowFrameSource",
    "WindowInfo",
    "WindowNotFoundError",
    "HidClient",
    "InputEvent",
    "TcpHidGateway",
    "LocalInputBackend",
    "CharacterActions",
    "KvmOverrideServer",
    "KvmOverrideMover",
    "NullMouseSink",
]
