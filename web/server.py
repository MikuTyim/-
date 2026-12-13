"""web/server.py — 仅回环的本地控制平面（Phase 7-1）。

设计要点（对应 SKILL.md Phase 7-1 与 Step 1 的安全不变量）：

1. **只绑回环**：构造期校验绑定地址必须是 ``127.0.0.1`` / ``localhost`` /
   ``::1``，否则直接 ``ValueError``——不存在「误配 0.0.0.0 把控制面板暴露到
   局域网」的路径。
2. **三重请求头校验**：
   * ``Host`` 必须精确等于本机回环 + 实际监听端口。这是抵御 DNS rebinding
     的唯一有效手段（浏览器会带攻击者域名作为 Host）。
   * ``Origin`` 若存在必须同源；``null``（``file://`` / sandbox iframe）一律
     拒绝。
   * ``Sec-Fetch-Site`` 若存在只能是 ``same-origin`` / ``none``；``cross-site``
     与 ``same-site``（同站不同端口 = 不同源）都拒绝。
3. **命令白名单 + 数值有限性**：动作名先过服务端白名单，再交给引擎的
   ``apply_command``（引擎侧同样白名单）。``NaN`` / ``Infinity`` 无论以 JSON
   常量（``NaN`` 字面量）还是字符串（``"nan"``）形式出现都拒绝——否则
   ``round(nan)`` 会污染坐标、物理参数与 HID 计算。
4. **刷新语义**：``/api/frame`` 与 ``/api/minimap_frame`` 支持客户端带
   ``?seq=N``，未变化回 ``204``（零字节、零编码）；接管期回
   ``204 + X-Override-Active: 1``；尚无帧回 ``503 + Retry-After``。
5. **零空转**：``/api/frame`` 每次请求续租预览 lease，无人观看时引擎的 JPEG
   编码线程自动休眠；小地图按请求、按帧序号编码并复用。

本模块纯标准库（图像编码由 ``RuntimeEngine`` 负责），可无 cv2/numpy 单测。
"""

from __future__ import annotations

import ipaddress
import json
import math
import numbers
import os
import socket
import socketserver
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

__all__ = [
    "WebConfig",
    "WebControlServer",
    "create_server",
    "is_loopback_host",
    "ALLOWED_ACTIONS",
]

# ``/api/command`` 的动作白名单。必须与 ``RuntimeEngine.apply_command`` 保持
# 同步：服务端先挡一层，引擎再挡一层，任何一侧漏掉都不会导致越权执行。
ALLOWED_ACTIONS = frozenset({
    "combat.auto",
    "combat.mode",
    "combat.sweeps",
    "combat.waypoints",
    "engine.pause",
    "engine.resume",
    "keys.release_all",
    "keys.test",
    "localization.reset",
    "nav.goal",
    "physics.update",
    "skills.update",
    "vision.config",
    "vision.facing",
})

# 静态资源白名单：显式枚举文件名与 MIME，彻底规避目录穿越。
STATIC_FILES: Dict[str, str] = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}

JSON_TYPE = "application/json; charset=utf-8"
LOOPBACK_NAMES = ("127.0.0.1", "localhost")
_NON_FINITE_TOKENS = frozenset({
    "nan", "+nan", "-nan",
    "inf", "+inf", "-inf",
    "infinity", "+infinity", "-infinity",
})
_CSP = (
    "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; "
    "script-src 'self'; connect-src 'self'; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'"
)


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class WebConfig:
    """控制平面配置（对应 ``bot_config.json["web"]``）。"""

    host: str = "127.0.0.1"
    port: int = 8080
    static_root: str = "web/static"
    max_body_bytes: int = 65536
    max_workers: int = 16

    @classmethod
    def from_json(cls, path: str | Path) -> "WebConfig":
        """从 ``bot_config.json`` 的 ``web`` 段装载；损坏/缺失退回默认值。"""
        cfg = cls()
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cfg
        if not isinstance(raw, dict):
            return cfg
        web = raw.get("web")
        if not isinstance(web, dict):
            return cfg
        try:
            if web.get("host"):
                cfg.host = str(web["host"])
            if web.get("port") is not None:
                cfg.port = int(web["port"])
            if web.get("static_dir"):
                cfg.static_root = str(web["static_dir"])
            if web.get("max_body_bytes") is not None:
                cfg.max_body_bytes = int(web["max_body_bytes"])
            if web.get("max_workers") is not None:
                cfg.max_workers = int(web["max_workers"])
        except (TypeError, ValueError):
            return cls()
        return cfg


def is_loopback_host(host: str) -> bool:
    """判断绑定地址是否为回环地址（含 ``localhost``）。"""
    text = str(host or "").strip()
    if not text:
        return False
    if text.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(text.strip("[]")).is_loopback
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# JSON 卫生
# ---------------------------------------------------------------------------
def _sanitize(value: Any, depth: int = 0) -> Any:
    """把任意运行态对象转成可安全 JSON 序列化的结构。

    非有限浮点（``NaN``/``Inf``）一律转 ``None``：宁可前端显示 ``--``，也不能
    让 ``json.dumps`` 生成非法 JSON 或让下游 ``round()`` 拿到 NaN。
    """
    if depth > 24:
        return None
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize(v, depth + 1) for v in value]
    return str(value)


def _contains_non_finite(value: Any, depth: int = 0) -> bool:
    """递归检查请求体是否含非有限数或 ``"nan"``/``"inf"`` 之类字符串。"""
    if depth > 16:
        return True
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _NON_FINITE_TOKENS:
            return True
        # "1e9999" / "-1e400" 这类字面量本身有限但 float() 溢出为正负无穷，
        # 下游 clamp/round 会拿到 inf，必须在入口挡住。
        try:
            return not math.isfinite(float(text))
        except (TypeError, ValueError):
            return False
    if value is None or isinstance(value, (bool, int)):
        return False
    if isinstance(value, Mapping):
        return any(_contains_non_finite(v, depth + 1) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_non_finite(v, depth + 1) for v in value)
    return True


def _reject_constant(token: str) -> Any:
    """``json.loads(parse_constant=...)``：拒绝 ``NaN``/``Infinity`` 字面量。"""
    raise ValueError(f"non-finite json constant: {token}")


# ---------------------------------------------------------------------------
# HTTP 服务器
# ---------------------------------------------------------------------------
class _BoundedHTTPServer(ThreadingHTTPServer):
    """线程数受限的 ThreadingHTTPServer。

    ``ThreadingHTTPServer`` 默认按连接数无上限建线程，浏览器一开多个标签页 +
    预览轮询就可能把线程数顶到几百。用信号量把并发请求钉在固定上限，超限的
    连接立刻关闭（客户端会重试），避免线程/内存雪崩。
    """

    daemon_threads = True
    # Windows 上 SO_REUSEADDR 允许绑定他人已监听的端口（劫持控制平面），
    # 因此仅在 POSIX 复用；Windows 改用排他绑定，占用时立即失败并上抛。
    allow_reuse_address = os.name != "nt"
    request_queue_size = 64
    address_family = socket.AF_INET

    def __init__(self, address, handler, *, max_workers: int = 16) -> None:
        self._slots = threading.BoundedSemaphore(max(2, int(max_workers)))
        super().__init__(address, handler)

    def server_bind(self) -> None:
        # Windows：排他绑定，拒绝与他人共享端口（防劫持/防误占）。
        if os.name == "nt":
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if exclusive is not None:
                try:
                    self.socket.setsockopt(socket.SOL_SOCKET, exclusive, 1)
                except OSError:
                    pass
        # 跳过 HTTPServer.server_bind 里的 getfqdn()：DNS 反查既慢又可能把
        # 本机主机名泄露进响应头。
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

    def process_request(self, request, client_address) -> None:
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request, client_address) -> None:
        """客户端提前断开是轮询/刷新的常态，不要往控制台打整段 traceback。"""
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class _BoundedHTTPServer6(_BoundedHTTPServer):
    address_family = socket.AF_INET6


class WebControlServer:
    """本地控制平面：路由、校验、静态资源与生命周期。"""

    def __init__(
        self,
        engine: Any,
        config: Optional[WebConfig] = None,
        *,
        static_root: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        if engine is None:
            raise ValueError("engine 不能为空")
        self.engine = engine
        self.config = config or WebConfig()
        host = str(self.config.host or "127.0.0.1")
        if not is_loopback_host(host):
            raise ValueError(
                f"web 控制平面只允许绑定回环地址（127.0.0.1/localhost/::1），收到 {host!r}"
            )
        self._clock = clock
        self._log_fn = log
        self._static_root = Path(static_root or self.config.static_root)
        self._static_cache: Dict[str, Tuple[float, int, bytes]] = {}
        self._static_lock = threading.Lock()
        self._req_lock = threading.Lock()
        self._requests = 0
        self._started_at = 0.0
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._serving = False

        use_v6 = host.strip("[]") == "::1" or (
            host.lower() != "localhost"
            and _ip_version(host) == 6
        )
        base = _BoundedHTTPServer6 if use_v6 else _BoundedHTTPServer
        self._httpd = base(
            (host, int(self.config.port)),
            _make_handler(self),
            max_workers=int(self.config.max_workers),
        )

    # -- 生命周期 ----------------------------------------------------------
    @property
    def bound_port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.bound_port}/"

    @property
    def serving(self) -> bool:
        return bool(self._serving)

    def start(self) -> int:
        """后台线程启动服务，返回实际监听端口。"""
        if self._thread is not None and self._thread.is_alive():
            return self.bound_port
        self._started_at = self._clock()
        self._serving = True
        self._thread = threading.Thread(
            target=self._serve, name="web-control", daemon=True
        )
        self._thread.start()
        self._log(f"Web 控制平面就绪 {self.url}")
        return self.bound_port

    def _serve(self) -> None:
        try:
            self._httpd.serve_forever(poll_interval=0.2)
        except Exception as exc:  # noqa: BLE001 - 停机竞态下 shutdown 会抛
            if not self._closed:
                self._log(f"Web 控制平面异常退出: {exc!r}")
        finally:
            self._serving = False

    def shutdown(self, timeout: float = 3.0) -> None:
        """幂等关闭（可在任意线程调用）。"""
        if self._closed:
            return
        self._closed = True
        self._serving = False
        try:
            self._httpd.shutdown()
        except Exception:
            pass
        try:
            self._httpd.server_close()
        except Exception:
            pass
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout)
        self._thread = None
        self._log("Web 控制平面已关闭")

    close = shutdown

    def _log(self, message: str) -> None:
        if self._log_fn is not None:
            try:
                self._log_fn(message)
                return
            except Exception:
                pass
        log = getattr(self.engine, "log", None)
        if callable(log):
            try:
                log(message)
            except Exception:
                pass

    # -- 计数与信息 --------------------------------------------------------
    def now(self) -> float:
        """与引擎共享的单调时钟（帧年龄计算用）。"""
        return float(self._clock())

    def count_request(self) -> int:
        with self._req_lock:
            self._requests += 1
            return self._requests

    def info(self) -> Dict[str, Any]:
        with self._req_lock:
            requests = self._requests
        return {
            "bound_port": self.bound_port,
            "url": self.url,
            "requests": int(requests),
            "uptime_s": round(max(0.0, self._clock() - self._started_at), 1)
            if self._started_at
            else 0.0,
            "max_workers": int(self.config.max_workers),
        }

    # -- 请求头校验 --------------------------------------------------------
    def host_ok(self, header: Optional[str]) -> bool:
        if not header:
            return False
        return str(header).strip().lower() in self._allowed_hosts()

    def _allowed_hosts(self) -> set:
        port = self.bound_port
        names: List[str] = list(LOOPBACK_NAMES)
        if self._httpd.address_family == socket.AF_INET6:
            names.extend(("::1", "[::1]"))
        hosts = {f"{n}:{port}" for n in names}
        if port == 80:
            hosts.update(names)
        return hosts

    def origin_ok(self, origin: Optional[str]) -> bool:
        text = str(origin or "").strip()
        if not text or text.lower() == "null":
            return False
        try:
            parts = urlsplit(text)
        except ValueError:
            return False
        if parts.scheme != "http":
            return False
        host = (parts.hostname or "").lower()
        if host not in ("127.0.0.1", "localhost", "::1"):
            return False
        port = parts.port if parts.port is not None else 80
        return int(port) == self.bound_port

    # -- 静态资源 ----------------------------------------------------------
    def static_bytes(self, name: str) -> Optional[Tuple[bytes, str, float]]:
        """返回 ``(body, content_type, mtime)``；不在白名单/不存在则 ``None``。"""
        ctype = STATIC_FILES.get(name)
        if ctype is None:
            return None
        path = self._static_root / name
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        with self._static_lock:
            hit = self._static_cache.get(name)
            if hit is not None and hit[0] == mtime:
                return hit[2], ctype, mtime
        try:
            body = path.read_bytes()
        except OSError:
            return None
        with self._static_lock:
            self._static_cache[name] = (mtime, len(body), body)
        return body, ctype, mtime


def _ip_version(host: str) -> int:
    try:
        return ipaddress.ip_address(host.strip("[]")).version
    except ValueError:
        return 4


# ---------------------------------------------------------------------------
# 请求处理
# ---------------------------------------------------------------------------
class _ControlHandler(BaseHTTPRequestHandler):
    """控制平面请求处理器（由 ``_make_handler`` 绑定到具体 server）。"""

    server_version = "KVMControl/1.0"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 20

    server_control: WebControlServer  # 由 _make_handler 注入

    # -- 基础设施 ----------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        """静默访问日志：轮询级流量写日志只会污染 engine 日志环。"""
        return

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch("HEAD")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_PUT(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def _dispatch(self, method: str) -> None:
        control = self.server_control
        control.count_request()
        if not self._headers_ok():
            return
        try:
            parsed = urlsplit(self.path)
            path = parsed.path or "/"
            query = parse_qs(parsed.query, keep_blank_values=True)
            if method == "HEAD":
                # HEAD 只用于探活静态资源，绝不为 HEAD 续预览租约。
                if path in ("/", "/index.html"):
                    self._serve_static("index.html", head_only=True)
                else:
                    self._json(405, {"ok": False, "error": "method_not_allowed"},
                               headers={"Allow": "GET, POST"})
                return
            if path == "/api/command":
                if method != "POST":
                    self._json(405, {"ok": False, "error": "method_not_allowed"},
                               headers={"Allow": "POST"})
                    return
                self._api_command()
                return
            get_routes = {
                "/api/state": self._api_state,
                "/api/logs": self._api_logs,
                "/api/topology": self._api_topology,
                "/api/topology/live": self._api_topology_live,
                "/api/frame": self._api_frame,
                "/api/minimap_frame": self._api_minimap,
            }
            handler = get_routes.get(path)
            if handler is not None:
                if method != "GET":
                    self._json(405, {"ok": False, "error": "method_not_allowed"},
                               headers={"Allow": "GET"})
                    return
                handler(query)
                return
            if method == "GET" and path in ("/", "/index.html"):
                self._serve_static("index.html")
                return
            if method == "GET" and path.startswith("/static/"):
                name = path[len("/static/"):]
                if not name or "/" in name or "\\" in name or ".." in name:
                    self._json(404, {"ok": False, "error": "not_found"})
                    return
                self._serve_static(name)
                return
            if method == "GET" and path == "/favicon.ico":
                self._no_content()
                return
            self._json(404, {"ok": False, "error": "not_found"})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:  # noqa: BLE001 - 任何异常都不能掀掉服务
            self.server_control._log(f"Web 请求处理异常 {self.path}: {exc!r}")
            self._json(500, {"ok": False, "error": "internal"})

    # -- 校验 --------------------------------------------------------------
    def _headers_ok(self) -> bool:
        control = self.server_control
        if not control.host_ok(self.headers.get("Host")):
            self._json(403, {"ok": False, "error": "bad_host"})
            return False
        origin = self.headers.get("Origin")
        if origin is not None and not control.origin_ok(origin):
            self._json(403, {"ok": False, "error": "bad_origin"})
            return False
        site = self.headers.get("Sec-Fetch-Site")
        if site is not None and str(site).strip().lower() not in ("same-origin", "none"):
            self._json(403, {"ok": False, "error": "bad_fetch_site"})
            return False
        return True

    # -- 响应 --------------------------------------------------------------
    def _base_headers(self, cache: str = "no-store") -> None:
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")

    def _respond(
        self,
        status: int,
        body: bytes = b"",
        content_type: str = JSON_TYPE,
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.send_response(int(status))
        if body:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._base_headers()
        for key, value in (headers or {}).items():
            self.send_header(str(key), str(value))
        self.end_headers()
        if body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    def _json(
        self,
        status: int,
        payload: Any,
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        try:
            body = json.dumps(
                _sanitize(payload),
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError):
            body = b'{"ok":false,"error":"encode_failed"}'
            status = 500
        self._respond(int(status), body, JSON_TYPE, headers)

    def _no_content(self, headers: Optional[Mapping[str, str]] = None) -> None:
        """204：无 body、无 Content-Type（HTTP/1.1 下 204 必须零字节）。"""
        self.send_response(204)
        self._base_headers()
        for key, value in (headers or {}).items():
            self.send_header(str(key), str(value))
        self.end_headers()

    def _not_modified(self, etag: str) -> None:
        """304：同样禁止携带 body；不回 Content-Length 以免客户端误判。"""
        self.send_response(304)
        self._base_headers("no-cache")
        self.send_header("ETag", etag)
        self.end_headers()

    def _method_not_allowed(self) -> None:
        self._json(405, {"ok": False, "error": "method_not_allowed"},
                   headers={"Allow": "GET, POST"})

    def _abort(self, status: int, payload: Any) -> None:
        """拒绝请求并断开连接（body 可能尚未消费）。"""
        self.close_connection = True
        self._json(status, payload)

    # -- 端点：状态与日志 --------------------------------------------------
    def _api_state(self, query: Dict[str, List[str]]) -> None:
        data = self.server_control.engine.state()
        if not isinstance(data, dict):
            self._json(500, {"ok": False, "error": "bad_state"})
            return
        data["web"] = self.server_control.info()
        self._json(200, data)

    def _api_logs(self, query: Dict[str, List[str]]) -> None:
        limit = _qint(query, "limit", default=200)
        limit = max(1, min(400, limit))
        engine = self.server_control.engine
        try:
            lines = list(engine.logs(limit))
        except Exception:
            lines = []
        self._json(200, {
            "ok": True,
            "lines": lines,
            "count": len(lines),
            "limit": limit,
        })

    # -- 端点：拓扑 --------------------------------------------------------
    def _api_topology(self, query: Dict[str, List[str]]) -> None:
        data = self.server_control.engine.topology_static()
        if not isinstance(data, dict):
            self._json(500, {"ok": False, "error": "bad_topology"})
            return
        if _qint(query, "edges", default=1) == 0 and isinstance(data.get("edges"), list):
            # 边只用于调试叠图；地图大时省掉它能把首屏体积减半。
            data = dict(data)
            data["edges"] = []
            data["edges_omitted"] = True
        self._json(200, data)

    def _api_topology_live(self, query: Dict[str, List[str]]) -> None:
        data = self.server_control.engine.topology_live()
        if not isinstance(data, dict):
            self._json(500, {"ok": False, "error": "bad_topology"})
            return
        self._json(200, data)

    # -- 端点：帧 ----------------------------------------------------------
    def _api_frame(self, query: Dict[str, List[str]]) -> None:
        engine = self.server_control.engine
        status = engine.frame_status()
        if status.get("override"):
            # 接管期画面被小游戏占用：既不编码也不返回旧帧，前端据此挂静态卡片。
            self._no_content({
                "X-Override-Active": "1",
                "X-Frame-Seq": str(status.get("seq", 0)),
            })
            return
        engine.acquire_preview_lease()
        jpeg, seq, at = engine.preview_snapshot()
        if jpeg is None:
            # 预览线程按 preview_hz（默认 10Hz）+ 50ms 唤醒周期产出首帧，这里
            # 有界等待一次，避免刷新页面后的第一个请求必然 503。等待只发生在
            # HTTP 线程，不触碰抓帧/主循环。
            deadline = self.server_control.now() + 0.3
            while jpeg is None and self.server_control.now() < deadline:
                time.sleep(0.01)
                jpeg, seq, at = engine.preview_snapshot()
        if jpeg is None:
            self._json(503, {"ok": False, "error": "waiting", "seq": int(seq)},
                       headers={"Retry-After": "1"})
            return
        want = _qint(query, "seq", default=-1)
        if want >= 0 and want == int(seq):
            self._no_content({"X-Frame-Seq": str(seq)})
            return
        age_ms = max(0.0, (self.server_control.now() - float(at)) * 1000.0)
        self._respond(200, jpeg, "image/jpeg", {
            "X-Frame-Seq": str(seq),
            "X-Frame-Age-Ms": f"{age_ms:.0f}",
        })

    def _api_minimap(self, query: Dict[str, List[str]]) -> None:
        engine = self.server_control.engine
        status = engine.frame_status()
        if status.get("override"):
            self._no_content({
                "X-Override-Active": "1",
                "X-Frame-Seq": str(status.get("seq", 0)),
            })
            return
        jpeg = engine.minimap_jpeg()
        seq = int(engine.minimap_seq())
        if jpeg is None:
            self._json(503, {"ok": False, "error": "waiting"}, headers={"Retry-After": "1"})
            return
        want = _qint(query, "seq", default=-1)
        if want >= 0 and want == seq:
            self._no_content({"X-Frame-Seq": str(seq)})
            return
        self._respond(200, jpeg, "image/jpeg", {"X-Frame-Seq": str(seq)})

    # -- 端点：命令 --------------------------------------------------------
    def _api_command(self) -> None:
        ctype = str(self.headers.get("Content-Type", "")).split(";")[0].strip().lower()
        if ctype != "application/json":
            self._abort(415, {"ok": False, "error": "bad_content_type"})
            return
        raw_len = self.headers.get("Content-Length")
        try:
            length = int(raw_len) if raw_len is not None else -1
        except (TypeError, ValueError):
            length = -1
        max_len = int(self.server_control.config.max_body_bytes)
        if length <= 0:
            self._abort(400, {"ok": False, "error": "empty_body"})
            return
        if length > max_len:
            # body 未消费，必须断开连接，否则残余字节会被当成下一个请求解析。
            self._abort(413, {"ok": False, "error": "body_too_large", "max": max_len})
            return
        try:
            raw = self.rfile.read(length)
        except (socket.timeout, OSError):
            self._json(400, {"ok": False, "error": "body_read_failed"})
            return
        if len(raw) != length:
            self._json(400, {"ok": False, "error": "body_truncated"})
            return
        try:
            obj = json.loads(
                raw.decode("utf-8"),
                parse_constant=_reject_constant,
            )
        except (UnicodeDecodeError, ValueError):
            self._json(400, {"ok": False, "error": "bad_json"})
            return
        if not isinstance(obj, dict):
            self._json(400, {"ok": False, "error": "bad_json"})
            return
        extra = set(obj) - {"action", "payload"}
        if extra:
            self._json(400, {"ok": False, "error": "unknown_field"})
            return
        action = obj.get("action")
        if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
            self._json(400, {"ok": False, "error": "unknown_action"})
            return
        payload = obj.get("payload")
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            self._json(400, {"ok": False, "error": "bad_payload"})
            return
        if _contains_non_finite(payload):
            self._json(400, {"ok": False, "error": "non_finite"})
            return
        engine = self.server_control.engine
        try:
            result = engine.apply_command(action, payload)
        except Exception as exc:  # noqa: BLE001 - 命令失败不得掀服务
            self.server_control._log(f"命令执行异常 {action}: {exc!r}")
            self._json(500, {"ok": False, "error": "command_failed"})
            return
        ok = bool(result.get("ok")) if isinstance(result, dict) else False
        body: Dict[str, Any] = {"ok": ok, "action": action}
        if isinstance(result, dict):
            for key, value in result.items():
                if key != "ok":
                    body[key] = value
        self._json(200 if ok else 400, body)

    # -- 静态资源 ----------------------------------------------------------
    def _serve_static(self, name: str, *, head_only: bool = False) -> None:
        hit = self.server_control.static_bytes(name)
        if hit is None:
            self._json(404, {"ok": False, "error": "not_found"})
            return
        body, ctype, mtime = hit
        etag = f'"{int(mtime)}-{len(body)}"'
        if self.headers.get("If-None-Match") == etag:
            self._not_modified(etag)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self._base_headers("no-cache")
        self.send_header("ETag", etag)
        if ctype.startswith("text/html"):
            self.send_header("Content-Security-Policy", _CSP)
        self.end_headers()
        if not head_only:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True


def _qint(query: Dict[str, List[str]], key: str, *, default: int) -> int:
    try:
        values = query.get(key)
        if not values:
            return default
        return int(float(values[0]))
    except (TypeError, ValueError):
        return default


def _make_handler(control: WebControlServer) -> type:
    """把 server 实例绑到 handler 类属性上（httpd 会按需实例化 handler）。"""
    return type("_BoundControlHandler", (_ControlHandler,), {"server_control": control})


def create_server(
    engine: Any,
    config: Optional[WebConfig] = None,
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
    static_root: Optional[str] = None,
    log: Optional[Callable[[str], None]] = None,
) -> WebControlServer:
    """构造控制平面（不启动）。``port=0`` 用于单测取随机端口。"""
    base = config or WebConfig()
    cfg = WebConfig(
        host=str(host) if host is not None else base.host,
        port=int(port) if port is not None else base.port,
        static_root=base.static_root,
        max_body_bytes=base.max_body_bytes,
        max_workers=base.max_workers,
    )
    return WebControlServer(engine, cfg, static_root=static_root, log=log)
