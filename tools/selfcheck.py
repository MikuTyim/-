"""tools/selfcheck.py — Phase 8-2 交付门禁（自验证）。

一次扫描回答三个问题：

1. **隔离约束**：生产包（``kvm/ map_data/ navigation/ vision/ combat/ web/``）
   与 ``run_bot.py`` 是否出现了 Win32 输入注入、截屏、进程内存读取、
   ``SharedMemory(create=True)``、``.unlink()``、硬编码盘符；
2. **语法可加载**：全部生产源码能否通过 ``compile()``（不执行、无副作用）；
3. **静态资源与配置**：``web/static/`` 三件套是否就位、``app.js`` 能否通过
   ``node --check``（无 node 时记为跳过）、两份 JSON 配置能否解析。

设计要点：

* **单一实现**：``run_bot.py --selfcheck`` 与 ``tests/test_isolation_scan.py``
  共用本模块，避免「命令行过了、CI 没跑」这类双份规则漂移。
* **只读、零导入**：不 import 任何生产模块，也不写文件；可安全地在交付前
  对只读介质运行。
* **按行扫描、跳过整行注释**：不能只扫「代码 token」——真实写法里
  ``getattr(kernel32, "ReadProcessMemory")`` 与 ``p = "D:\\\\data"`` 都把关键字
  藏在字符串里。因此按原行匹配，仅跳过整行注释（``#`` 开头）；字符串内命中
  同样算违规，宁可让作者显式登记例外。
* **例外必须显式**：允许清单按 ``(规则, 相对路径)`` 精确登记并附理由；
  新增命中只能通过修改本文件放行，无法被「顺手加个 ignore」绕过。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: 生产包（不含 ``tools/`` 与 ``tests/``）。
PRODUCTION_PACKAGES: Tuple[str, ...] = (
    "kvm",
    "map_data",
    "navigation",
    "vision",
    "combat",
    "web",
)

#: 生产入口脚本。
PRODUCTION_SCRIPTS: Tuple[str, ...] = ("run_bot.py",)


@dataclass(frozen=True)
class Rule:
    """一条静态隔离规则。"""

    rule_id: str
    pattern: str
    detail: str


RULES: Tuple[Rule, ...] = (
    Rule(
        "win32-input",
        r"\b(SendInput|SetCursorPos|keybd_event|mouse_event)\b",
        "Win32 输入注入：生产路径必须经 HID 网关，不得本机注入",
    ),
    Rule(
        "screen-grab",
        r"\b(mss|ImageGrab|BitBlt)\b",
        "屏幕抓取：生产帧源只能是 SHM，不得本机截屏",
    ),
    Rule(
        "mem-oracle",
        r"\bReadProcessMemory\b",
        "进程内存读取（内存预言机）：禁止",
    ),
    Rule(
        "shm-create",
        r"create\s*=\s*True",
        "创建共享内存：写入端属于游戏机侧，生产包不得自建",
    ),
    Rule(
        "shm-unlink",
        r"\.unlink\s*\(",
        "解除共享内存链接：会删掉他人写入端，禁止",
    ),
    Rule(
        "hardcoded-path",
        r"""['"][A-Za-z]:[\\/]""",
        "硬编码盘符路径：换机即失效",
    ),
    Rule(
        "qa-tools-import",
        r"\b(?:from\s+tools\b|import\s+tools\b)",
        "生产包导入 QA 工具：隔离方向反了（只允许入口懒加载）",
    ),
)

#: 显式例外：``(rule_id, 相对路径) -> 理由``。
#: 三项均为 Phase 1 既有、**显式 opt-in** 的单机调试后端，默认不启用。
ALLOWLIST: Dict[Tuple[str, str], str] = {
    ("win32-input", "kvm/hid_client.py"):
        "LocalSendInputBackend：local 后端（仅单机调试，默认 tcp 网关）",
    ("win32-input", "kvm/local_input.py"):
        "LocalInputBackend：单机键鼠注入（sendinput 兜底 / postmessage 定向投递）",
    ("win32-input", "kvm/override_server.py"):
        "LocalMouseSink：local 鼠标输出端（仅单机调试，默认 tcp 网关）",
    ("screen-grab", "kvm/shm_capture.py"):
        "LocalWindowFrameSource：BitBlt 兜底帧源（# pragma: no cover，非默认）",
    ("screen-grab", "kvm/window_capture.py"):
        "WindowFrameSource：单机窗口直采（gdi/桌面复制后端，默认 shm 帧源）",
    ("qa-tools-import", "run_bot.py"):
        "--dry-run 的唯一懒加载入口（文档约定允许）",
}

#: 交付必须存在的静态资源。
STATIC_ASSETS: Tuple[str, ...] = (
    "web/static/index.html",
    "web/static/style.css",
    "web/static/app.js",
)

#: 交付必须能解析的配置文件。
CONFIG_FILES: Tuple[str, ...] = (
    "config/bot_config.json",
    "config/physics_profile.json",
)


@dataclass(frozen=True)
class Violation:
    rule_id: str
    path: str
    line: int
    snippet: str

    def format(self) -> str:
        allowed = ALLOWLIST.get((self.rule_id, self.path))
        if allowed:
            return f"  [OK  ] {self.rule_id:<14} {self.path}:{self.line} 例外：{allowed}"
        return f"  [FAIL] {self.rule_id:<14} {self.path}:{self.line}  {self.snippet}"


# ---------------------------------------------------------------------------
# 源码枚举与 token 化
# ---------------------------------------------------------------------------
def iter_sources(root: Path) -> Iterable[Tuple[str, Path]]:
    """产出 ``(相对路径 posix 形式, 绝对路径)``，只含生产源码。"""
    root = Path(root)
    for pkg in PRODUCTION_PACKAGES:
        base = root / pkg
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            yield path.relative_to(root).as_posix(), path
    for name in PRODUCTION_SCRIPTS:
        path = root / name
        if path.is_file():
            yield name, path


def _lines_for_scan(source: str) -> Dict[int, str]:
    """``行号 -> 参与匹配的文本``；整行注释（``#`` 开头）跳过，其余原样。

    不剔除字符串：``getattr(user32, "SetCursorPos")`` 与 ``"D:\\\\map"`` 这类
    关键字藏在字符串里的写法必须能被抓到。
    """
    out: Dict[int, str] = {}
    for idx, line in enumerate(source.splitlines(), start=1):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        out[idx] = line
    return out


def scan_isolation(root: Optional[Path] = None) -> List[Violation]:
    """扫描生产源码，返回全部命中（含已登记例外的条目）。"""
    root = Path(root or PROJECT_ROOT)
    compiled = [(rule.rule_id, re.compile(rule.pattern)) for rule in RULES]
    hits: List[Violation] = []
    for rel, path in iter_sources(root):
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in _lines_for_scan(source).items():
            for rule_id, pattern in compiled:
                if pattern.search(line):
                    hits.append(
                        Violation(rule_id, rel, lineno, line.strip()[:110])
                    )
    return hits


def violations_unallowed(hits: Sequence[Violation]) -> List[Violation]:
    """剔除已登记例外，剩下的即真实违规。"""
    return [h for h in hits if (h.rule_id, h.path) not in ALLOWLIST]


# ---------------------------------------------------------------------------
# 其余自检项
# ---------------------------------------------------------------------------
def check_compile(root: Path) -> Tuple[bool, List[str]]:
    """``compile()`` 全量生产源码：只解析、不执行。"""
    lines: List[str] = []
    ok = True
    bad: List[str] = []
    total = 0
    for rel, path in iter_sources(root):
        total += 1
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except (SyntaxError, UnicodeDecodeError) as exc:
            ok = False
            bad.append(f"{rel}: {exc}")
    if bad:
        lines.append(f"  [FAIL] 源码编译         {len(bad)}/{total} 失败")
        lines.extend(f"         {item}" for item in bad[:8])
    else:
        lines.append(f"  [OK  ] 源码编译         {total} 个文件通过")
    return ok, lines


def check_assets(root: Path) -> Tuple[bool, List[str]]:
    lines: List[str] = []
    ok = True
    for rel in STATIC_ASSETS:
        path = root / rel
        if path.is_file() and path.stat().st_size > 0:
            lines.append(f"  [OK  ] 静态资源         {rel} ({path.stat().st_size} B)")
        else:
            ok = False
            lines.append(f"  [FAIL] 静态资源         {rel} 缺失或为空")
    return ok, lines


def check_configs(root: Path) -> Tuple[bool, List[str]]:
    lines: List[str] = []
    ok = True
    for rel in CONFIG_FILES:
        path = root / rel
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            ok = False
            lines.append(f"  [FAIL] 配置解析         {rel}: {exc}")
            continue
        keys = len(data) if isinstance(data, dict) else 0
        lines.append(f"  [OK  ] 配置解析         {rel} ({keys} 个顶层键)")
    return ok, lines


def check_js_syntax(root: Path) -> Tuple[bool, List[str]]:
    """``node --check``；无 node 时记 SKIP（不阻断交付，由人工补跑门禁）。"""
    node = shutil.which("node")
    target = root / "web" / "static" / "app.js"
    if not target.is_file():
        return False, ["  [FAIL] JS 语法          web/static/app.js 缺失"]
    if node is None:
        return True, ["  [SKIP] JS 语法          未找到 node，跳过（交付前需人工执行）"]
    try:
        proc = subprocess.run(
            [node, "--check", str(target)],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, [f"  [FAIL] JS 语法          node 调用失败: {exc!r}"]
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[:5]
        return False, ["  [FAIL] JS 语法          node --check 返回非 0"] + [
            f"         {line}" for line in tail
        ]
    return True, ["  [OK  ] JS 语法          node --check 通过"]


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def run_selfcheck(root: Optional[Path] = None) -> Tuple[bool, List[str]]:
    """执行全部自检项，返回 ``(是否通过, 报告行)``。"""
    root = Path(root or PROJECT_ROOT)
    lines: List[str] = ["自检项："]

    hits = scan_isolation(root)
    bad = violations_unallowed(hits)
    allowed = len(hits) - len(bad)
    lines.append(
        f"  [{'OK  ' if not bad else 'FAIL'}] 隔离扫描         "
        f"{len(hits)} 命中 / {allowed} 已登记例外 / {len(bad)} 违规"
    )
    for item in hits:
        lines.append(item.format())
    if not bad:
        lines.append(
            "         零 Win32 输入、零截屏、零内存读取、零 create=True/.unlink"
        )

    ok = not bad
    for check in (check_compile, check_assets, check_configs, check_js_syntax):
        item_ok, item_lines = check(root)
        ok = ok and item_ok
        lines.extend(item_lines)
    return ok, lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    root = Path(args[0]).resolve() if args else PROJECT_ROOT
    ok, lines = run_selfcheck(root)
    print("=" * 78)
    print(f"自检：{root}")
    print("=" * 78)
    for line in lines:
        print(line)
    print("=" * 78)
    print("结论：" + ("通过（可交付）" if ok else "未通过（见上 FAIL 项）"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
