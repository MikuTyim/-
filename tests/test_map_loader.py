"""tests/test_map_loader.py — 统一地图加载器单元测试（零第三方依赖）。"""
import json
import tempfile
import unittest
from pathlib import Path

from map_data.map_loader import (
    Foothold,
    LadderRope,
    MapGeometry,
    MapLoadError,
    MapLoader,
    numeric_sort_key,
    parse_footholds,
    parse_ladder_ropes,
    parse_map_dict,
    parse_minimap,
    parse_mobs,
    parse_portals,
)


def flat_map_dict(**overrides):
    data = {
        "id": 100,
        "name": "TestMap",
        "streetName": "Town",
        "footholds": [
            {"id": 1, "x1": 0, "y1": 100, "x2": 100, "y2": 100, "prev": 0, "next": 2},
            {"id": 2, "x1": 100, "y1": 100, "x2": 200, "y2": 120, "prev": 1, "next": 0},
            {"id": 3, "x1": 300, "y1": 50, "x2": 300, "y2": 150},
        ],
        "ladderRopes": [
            {"id": 10, "x": 250, "y1": 0, "y2": 100, "l": 1},
            {"id": 2, "x": 50, "y1": 0, "y2": 80, "l": 0},
        ],
        "portals": [
            {"id": 0, "x": 10, "y": 20, "pt": 2, "tm": 101, "pn": "to101", "tn": "Next"},
        ],
        "mobs": [
            {"id": 1, "type": "m", "x": 30},
            {"id": 2, "type": "n"},
            {"id": 1, "type": "m", "x": 75},
            {"id": 1, "type": "m", "x": 30},
        ],
        "miniMap": {
            "width": 800, "height": 600, "centerX": 400, "centerY": 300,
            "mag": 2, "canvasWidth": 200, "canvasHeight": 150,
        },
        "vrBounds": {"left": -500, "right": 500, "top": -300, "bottom": 300},
    }
    data.update(overrides)
    return data


class NumericSortKeyTests(unittest.TestCase):
    def test_numeric_before_string(self):
        self.assertEqual(numeric_sort_key("10"), (0, 10))
        self.assertEqual(numeric_sort_key("abc"), (1, "abc"))

    def test_sort_order(self):
        names = ["10", "2", "1", "x"]
        self.assertEqual(sorted(names, key=numeric_sort_key), ["1", "2", "10", "x"])


class FootholdTests(unittest.TestCase):
    def test_slope_and_interpolation(self):
        fh = Foothold(id=1, x1=100, y1=100, x2=200, y2=120)
        self.assertAlmostEqual(fh.slope, 0.2)
        self.assertAlmostEqual(fh.y_at(150), 110.0)

    def test_wall_has_none_slope(self):
        wall = Foothold(id=3, x1=300, y1=50, x2=300, y2=150)
        self.assertTrue(wall.is_wall)
        self.assertIsNone(wall.slope)
        self.assertEqual(wall.y_at(300), 50)

    def test_x_bounds_reversed(self):
        fh = Foothold(id=1, x1=200, y1=0, x2=100, y2=0)
        self.assertEqual(fh.x_bounds(), (100, 200))
        self.assertTrue(fh.contains_x(150))


class ParserTests(unittest.TestCase):
    def test_parse_footholds_flat(self):
        fhs = parse_footholds(flat_map_dict()["footholds"])
        self.assertEqual(len(fhs), 3)
        self.assertEqual(fhs[0].next, 2)
        self.assertTrue(fhs[2].is_wall)

    def test_parse_footholds_nested(self):
        node = {"0": {"0": {"0": {"x1": 0, "y1": 0, "x2": 10, "y2": 0},
                              "1": {"x1": 10, "y1": 0, "x2": 20, "y2": 5}}}}
        fhs = parse_footholds(node)
        self.assertEqual(len(fhs), 2)
        self.assertAlmostEqual(fhs[1].slope, 0.5)

    def test_parse_ropes_sorted_by_id(self):
        ropes = parse_ladder_ropes(flat_map_dict()["ladderRopes"])
        self.assertEqual([r.id for r in ropes], [2, 10])
        self.assertTrue(ropes[0].x == 50)

    def test_parse_portals_aliases(self):
        portals = parse_portals({"0": {"x": 1, "y": 2, "pt": 2, "tm": 9, "pn": "a", "tn": "b"}})
        self.assertEqual(portals[0].to_map, 9)
        self.assertEqual(portals[0].portal_name, "a")

    def test_parse_mobs_dedup_and_type_filter(self):
        mobs = parse_mobs(flat_map_dict()["mobs"])
        # 同种怪多个刷新点必须保留；type='n' 过滤；完全重复的 (id,x,y) 才去除。
        self.assertEqual([m.id for m in mobs], [1, 1])
        self.assertEqual([m.x for m in mobs], [30, 75])

    def test_parse_minimap_fields(self):
        mini = parse_minimap(flat_map_dict()["miniMap"])
        self.assertTrue(mini.is_valid())
        self.assertEqual(mini.magnification, 2)
        self.assertEqual(mini.center_x, 400)

    def test_parse_map_dict_full(self):
        m = parse_map_dict(flat_map_dict())
        self.assertEqual(m.map_id, 100)
        self.assertEqual(len(m.footholds), 3)
        self.assertEqual(len(m.ladder_ropes), 2)
        self.assertEqual(len(m.portals), 1)
        self.assertEqual(len(m.mobs), 2)
        self.assertIsNotNone(m.vr_bounds)


class MapDataIndexTests(unittest.TestCase):
    def test_rope_by_id_and_for_x(self):
        m = parse_map_dict(flat_map_dict())
        self.assertEqual(m.rope_by_id(10).x, 250)
        self.assertIsNone(m.rope_by_id(999))
        self.assertEqual(m.rope_for_x(52, tol=5).id, 2)
        self.assertIsNone(m.rope_for_x(999, tol=5))

    def test_foothold_by_id(self):
        m = parse_map_dict(flat_map_dict())
        self.assertEqual(m.foothold_by_id(2).id, 2)
        self.assertIsNone(m.foothold_by_id(99))

    def test_rebuild_indexes(self):
        m = parse_map_dict(flat_map_dict())
        m.ladder_ropes.append(LadderRope(id=1, x=5, y1=0, y2=10))
        m.rebuild_indexes()
        self.assertEqual(m.rope_by_id(1).x, 5)


class MapGeometryTests(unittest.TestCase):
    def test_world_scale_power_of_two(self):
        m = parse_map_dict(flat_map_dict())
        geom = MapGeometry.from_minimap(m.minimap)
        self.assertEqual(geom.world_scale, 4.0)

    def test_various_magnification(self):
        for mag, expected in [(0, 1.0), (1, 2.0), (2, 4.0), (4, 16.0)]:
            geom = MapGeometry(center_x=0, center_y=0, magnification=mag)
            self.assertEqual(geom.world_scale, expected)


class MapLoaderFileTests(unittest.TestCase):
    def test_load_from_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "json").mkdir()
            (root / "json" / "100.json").write_text(
                json.dumps(flat_map_dict()), encoding="utf-8"
            )
            loader = MapLoader(root)
            m = loader.load_map(100)
            self.assertEqual(m.source, "json")
            self.assertEqual(m.map_id, 100)

    def test_cache_and_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "100.json"
            path.write_text(json.dumps(flat_map_dict(name="v1")), encoding="utf-8")
            loader = MapLoader(root)
            self.assertEqual(loader.load_map(100).name, "v1")
            path.write_text(json.dumps(flat_map_dict(name="v2")), encoding="utf-8")
            self.assertEqual(loader.load_map(100).name, "v1")  # cached
            self.assertEqual(loader.load_map(100, force=True).name, "v2")

    def test_missing_map_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            loader = MapLoader(tmp)
            with self.assertRaises(MapLoadError):
                loader.load_map(999)

    def test_list_map_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "5.json").write_text("{}", encoding="utf-8")
            (root / "10.json").write_text("{}", encoding="utf-8")
            self.assertEqual(MapLoader(root).list_map_ids(), (5, 10))

    def test_source_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "1.json").write_text("{}", encoding="utf-8")
            mt, size = MapLoader(root).source_signature(1)
            self.assertIsNotNone(mt)
            self.assertGreater(size, 0)


class RealExportTests(unittest.TestCase):
    """真实导出（MapleStory Classic WZJS v5）回归基线。

    样本 ``map_data/samples/100040100.json`` 来自实际导出文件，用于锁定
    真实结构的解析契约——合成 fixture 无法覆盖以下形态差异。
    """

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parent.parent / "map_data" / "samples" / "100040100.json"
        if not path.exists():
            raise unittest.SkipTest(f"缺少真实样本: {path}")
        cls.data = json.loads(path.read_text(encoding="utf-8"))

    def test_map_id_from_mapId_key(self):
        # 真实键为 mapId，非 id
        m = parse_map_dict(self.data)
        self.assertEqual(m.map_id, 100040100)

    def test_canvas_size_derived_when_absent(self):
        # 真实 miniMap 无 canvasWidth/Height，须按 ceil(world / 2**mag) 推导
        m = parse_map_dict(self.data)
        self.assertTrue(m.minimap.is_valid())
        self.assertEqual(m.minimap.magnification, 4)
        self.assertEqual(m.minimap.canvas_width, 135)   # ceil(2151/16)=135
        self.assertEqual(m.minimap.canvas_height, 196)  # ceil(3132/16)=196
        self.assertAlmostEqual(m.minimap.width / m.minimap.canvas_width, 16, delta=0.5)

    def test_mobs_keep_multiple_spawn_points(self):
        m = parse_map_dict(self.data)
        self.assertEqual(len(m.mobs), 58)
        distinct = len({mob.id for mob in m.mobs})
        # 58 个刷怪点仅 3 种怪物：按 id 去重会丢掉 55 个
        self.assertEqual(distinct, 3)
        self.assertLess(distinct, len(m.mobs))

    def test_mob_foothold_link_resolved(self):
        # 真实键为 footholdId，须解析到非零平台
        m = parse_map_dict(self.data)
        self.assertTrue(all(mob.foothold_id > 0 for mob in m.mobs))

    def test_foothold_next_chain_closed(self):
        m = parse_map_dict(self.data)
        self.assertEqual(len(m.footholds), 280)
        ids = {fh.id for fh in m.footholds}
        dangling = [fh for fh in m.footholds if fh.next and fh.next not in ids]
        self.assertEqual(dangling, [])

    def test_vr_bounds_from_map_info(self):
        # 若样本含 VR* 字段则须解析为 8 键格式；不含则应为 None 而非异常
        m = parse_map_dict(self.data)
        vr = m.vr_bounds
        if vr is not None:
            self.assertEqual(
                set(vr), {"left", "right", "top", "bottom", "x", "y", "width", "height"}
            )
            self.assertEqual(vr["width"], vr["right"] - vr["left"])

    def test_hide_minimap_flag(self):
        m = parse_map_dict(self.data)
        self.assertIsInstance(m.hide_minimap, bool)


class VrBoundsTests(unittest.TestCase):
    def test_extract_from_map_info(self):
        data = flat_map_dict(
            vrBounds=None,
            mapInfo={"VRLeft": -100, "VRRight": 900, "VRTop": -50, "VRBottom": 550},
        )
        m = parse_map_dict(data)
        self.assertEqual(m.vr_bounds["width"], 1000)
        self.assertEqual(m.vr_bounds["height"], 600)
        self.assertEqual(m.vr_bounds["x"], -100)

    def test_explicit_vr_bounds_wins(self):
        data = flat_map_dict(vrBounds={"left": 0, "right": 10, "top": 0, "bottom": 10})
        m = parse_map_dict(data)
        self.assertEqual(m.vr_bounds["right"], 10)

    def test_inverted_vr_rejected(self):
        data = flat_map_dict(
            vrBounds=None,
            mapInfo={"VRLeft": 100, "VRRight": 0, "VRTop": 0, "VRBottom": 100},
        )
        self.assertIsNone(parse_map_dict(data).vr_bounds)

    def test_missing_vr_is_none(self):
        self.assertIsNone(parse_map_dict(flat_map_dict(vrBounds=None)).vr_bounds)


if __name__ == "__main__":
    unittest.main()
