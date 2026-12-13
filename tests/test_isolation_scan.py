"""静态隔离扫描（Phase 8-2 交付门禁）的可执行版本。

设计意图：把「人工 grep 一遍」变成回归锁。这里不仅断言「当前零违规」，还用
**注入式正反例**证明扫描器本身有效——否则一个永远返回空列表的扫描器也能
让门禁全绿。

覆盖：

* 真实仓库：零未登记违规、内存预言机零命中、允许清单与真实命中严格一致
  （防止规则或文件改名后清单变成死条目、悄悄失去约束力）；
* 扫描器有效性：含 ``ReadProcessMemory`` / ``create=True`` / 硬编码盘符的
  注入文件必须被抓到；整行注释必须被跳过；``tests/`` 与 ``tools/`` 必须不被扫描；
* 门禁其余项：静态资源齐全、配置可解析、``node --check`` 通过（无 node 则跳过）、
  ``run_selfcheck`` 整体通过。
"""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from tools.selfcheck import (
    ALLOWLIST,
    CONFIG_FILES,
    RULES,
    STATIC_ASSETS,
    check_assets,
    check_compile,
    check_configs,
    iter_sources,
    run_selfcheck,
    scan_isolation,
    violations_unallowed,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestRepositoryIsClean(unittest.TestCase):
    def test_no_unallowed_violations(self):
        bad = violations_unallowed(scan_isolation(PROJECT_ROOT))
        self.assertEqual(
            [(v.rule_id, v.path, v.line) for v in bad], [],
            "生产包出现未登记的隔离违规",
        )

    def test_memory_oracle_and_shm_are_absent_everywhere(self):
        hits = scan_isolation(PROJECT_ROOT)
        for rule_id in ("mem-oracle", "shm-create", "shm-unlink", "hardcoded-path"):
            self.assertEqual(
                [h for h in hits if h.rule_id == rule_id], [],
                f"{rule_id} 不得出现（无例外可登记）",
            )

    def test_allowlist_is_exact_and_live(self):
        """清单每一项都必须对应真实命中；真实命中必须全部在清单内。"""
        hits = scan_isolation(PROJECT_ROOT)
        observed = {(h.rule_id, h.path) for h in hits}
        self.assertEqual(observed, set(ALLOWLIST), "允许清单与真实命中不一致")

    def test_allowlisted_files_still_exist(self):
        for (rule_id, rel) in ALLOWLIST:
            self.assertTrue(
                (PROJECT_ROOT / rel).is_file(),
                f"清单条目已失效（文件不存在）：{rule_id} -> {rel}",
            )

    def test_every_rule_is_exercised_or_justified(self):
        """规则 ID 唯一，且每条都有说明（防止复制粘贴出同名规则）。"""
        ids = [rule.rule_id for rule in RULES]
        self.assertEqual(len(ids), len(set(ids)))
        for rule in RULES:
            self.assertTrue(rule.detail.strip(), rule.rule_id)

    def test_scan_covers_all_production_packages(self):
        rels = [rel for rel, _ in iter_sources(PROJECT_ROOT)]
        for pkg in ("kvm", "map_data", "navigation", "vision", "combat", "web"):
            self.assertTrue(any(r.startswith(pkg + "/") for r in rels), pkg)
        self.assertIn("run_bot.py", rels)
        self.assertFalse(any(r.startswith(("tests/", "tools/")) for r in rels))


class TestScannerEffectiveness(unittest.TestCase):
    """正向验证：注入的违规必须被抓到（否则门禁形同虚设）。"""

    def _tree(self, files):
        tmp = Path(self._tmp.name)
        for rel, text in files.items():
            path = tmp / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return tmp

    def setUp(self):
        from tempfile import TemporaryDirectory

        self._tmp = TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_detects_mem_oracle_without_rules_file(self):
        root = self._tree({"kvm/oracle.py": "def f(p):\n    return p.ReadProcessMemory(1, 2, 0, 4, 5)\n"})
        bad = violations_unallowed(scan_isolation(root))
        self.assertEqual([v.rule_id for v in bad], ["mem-oracle"])

    def test_detects_quoted_mem_oracle(self):
        root = self._tree({
            "map_data/probe.py": 'import ctypes\nfn = getattr(ctypes.windll.kernel32, "ReadProcessMemory")\n',
        })
        self.assertIn("mem-oracle", [v.rule_id for v in scan_isolation(root)])

    def test_detects_shm_create_and_unlink(self):
        root = self._tree({
            "kvm/bad_shm.py": (
                "from multiprocessing.shared_memory import SharedMemory\n"
                "shm = SharedMemory(name='x', create=True, size=64)\n"
                "shm.unlink()\n"
            ),
        })
        ids = [v.rule_id for v in scan_isolation(root)]
        self.assertIn("shm-create", ids)
        self.assertIn("shm-unlink", ids)

    def test_detects_hardcoded_drive_path(self):
        root = self._tree({"vision/paths.py": 'ROOT = "D:\\\\maps\\\\100040100"\n'})
        self.assertIn("hardcoded-path", [v.rule_id for v in scan_isolation(root)])

    def test_detects_win32_input_and_screen_grab(self):
        root = self._tree({
            "kvm/inject.py": "ctypes.windll.user32.SetCursorPos(1, 2)\n",
            "vision/grab.py": "import mss\n",
        })
        ids = {v.rule_id for v in scan_isolation(root)}
        self.assertIn("win32-input", ids)
        self.assertIn("screen-grab", ids)

    def test_detects_qa_tools_import_from_production(self):
        root = self._tree({"web/bad.py": "from tools.synthetic_harness import SyntheticFrameSource\n"})
        self.assertIn("qa-tools-import", [v.rule_id for v in scan_isolation(root)])

    def test_skips_whole_line_comments(self):
        root = self._tree({
            "kvm/notes.py": (
                "# 我们不用 SetCursorPos / ReadProcessMemory / mss\n"
                "VALUE = 1\n"
            ),
        })
        self.assertEqual(scan_isolation(root), [])

    def test_ignores_tests_and_tools_directories(self):
        root = self._tree({
            "tests/test_fake.py": "x = ReadProcessMemory\n",
            "tools/fake.py": "shm = SharedMemory(create=True)\n",
        })
        self.assertEqual(scan_isolation(root), [])

    def test_allowlist_applies_per_file(self):
        root = self._tree({"kvm/hid_client.py": "user32.SendInput(1, 0, 0)\n"})
        hits = scan_isolation(root)
        self.assertEqual(len(hits), 1)
        self.assertEqual(violations_unallowed(hits), [], "已登记文件应被放行")

    def test_unregistered_file_in_same_rule_fails(self):
        root = self._tree({
            "kvm/hid_client.py": "user32.SendInput(1, 0, 0)\n",
            "kvm/other.py": "user32.SendInput(1, 0, 0)\n",
        })
        bad = violations_unallowed(scan_isolation(root))
        self.assertEqual([(v.rule_id, v.path) for v in bad], [("win32-input", "kvm/other.py")])


class TestGateItems(unittest.TestCase):
    def test_static_assets_present(self):
        ok, lines = check_assets(PROJECT_ROOT)
        self.assertTrue(ok, "\n".join(lines))
        self.assertEqual(len(lines), len(STATIC_ASSETS))

    def test_configs_parse(self):
        ok, lines = check_configs(PROJECT_ROOT)
        self.assertTrue(ok, "\n".join(lines))
        for rel in CONFIG_FILES:
            data = json.loads((PROJECT_ROOT / rel).read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)

    def test_production_sources_compile(self):
        ok, lines = check_compile(PROJECT_ROOT)
        self.assertTrue(ok, "\n".join(lines))

    def test_js_syntax(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("node 不可用")
        proc = subprocess.run(
            [node, "--check", str(PROJECT_ROOT / "web" / "static" / "app.js")],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])

    def test_selfcheck_overall_passes(self):
        ok, lines = run_selfcheck(PROJECT_ROOT)
        self.assertTrue(ok, "\n".join(lines))

    def test_selfcheck_fails_on_broken_tree(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kvm").mkdir()
            (root / "kvm" / "bad.py").write_text("x = ReadProcessMemory\n", encoding="utf-8")
            (root / "web" / "static").mkdir(parents=True)
            ok, lines = run_selfcheck(root)
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("mem-oracle", text)
        self.assertIn("静态资源", text)


if __name__ == "__main__":
    unittest.main()
