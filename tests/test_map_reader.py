"""tests/test_map_reader.py — 地图标题识别单元测试（纯 Python，无 cv2）。"""
import json
import tempfile
import unittest
from pathlib import Path

from map_data.map_reader import (
    MapCandidate,
    MapTitleReader,
    TitleMatch,
    clamp_roi,
    disambiguate_by_canvas,
    edit_distance,
    fuzzy_match_title,
    load_aliases,
    normalize_roman_token,
    normalize_title,
    normalized_roi_to_pixels,
    similarity,
    title_text_signature,
    candidates_from_titles,
    index_titles_from_maps,
    load_title_index,
    save_title_index,
)


class RomanNormalizeTests(unittest.TestCase):
    def test_roman_tokens(self):
        cases = {
            "I": "1", "II": "2", "III": "3", "IV": "4",
            "V": "5", "IX": "9", "X": "10", "l": "1", "|": "1",
        }
        for token, expected in cases.items():
            self.assertEqual(normalize_roman_token(token), expected, token)

    def test_subtractive_forms(self):
        self.assertEqual(normalize_title("村IV"), normalize_title("村4"))
        self.assertEqual(normalize_title("村IX"), normalize_title("村9"))
        self.assertEqual(normalize_title("村X"), normalize_title("村10"))

    def test_lookalikes_unified(self):
        # 同为「1」的各形近体应归一一致；II/2 是「2」不在本组。
        variants = ["神木村I", "神木村1", "神木村ｌ", "神木村l", "神木村|"]
        normalized = {normalize_title(v) for v in variants}
        self.assertEqual(len(normalized), 1, normalized)
        self.assertEqual(normalize_title("神木村II"), normalize_title("神木村2"))

    def test_plain_word_not_digit(self):
        # 普通英文单词不应被当成罗马数字整体转换。
        self.assertNotIn("3", normalize_title("mix"))

    def test_arabic_preserved(self):
        self.assertEqual(normalize_title("村2024"), "村2024")

    def test_suffix_removed(self):
        self.assertEqual(normalize_title("英雄岛 (频道3)"), normalize_title("英雄岛"))
        self.assertEqual(normalize_title("魔法密林-2"), normalize_title("魔法密林2"))

    def test_aliases_applied(self):
        self.assertEqual(normalize_title("史乌", {"史乌": "神木村"}), "神木村")


class DistanceTests(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance("abc", "abc"), 0)

    def test_similarity(self):
        self.assertEqual(similarity("abc", "abc"), 1.0)
        self.assertEqual(similarity("", ""), 1.0)
        self.assertLess(similarity("abc", "xyz"), 0.01)


class ClampTests(unittest.TestCase):
    def test_pixel_roi_clamped(self):
        roi = clamp_roi((10, 5, 500, 900), (1920, 1080), max_h_ratio=0.2)
        x, y, w, h = roi
        self.assertGreaterEqual(x, 0)
        self.assertGreaterEqual(y, 0)
        self.assertLessEqual(x + w, 1920)
        self.assertLessEqual(h, 216 + 1)

    def test_normalized_roi_converted(self):
        roi = clamp_roi((0.1, 0.05, 0.5, 0.9), (1920, 1080), max_h_ratio=0.18)
        self.assertEqual(roi[0], 192)
        self.assertLessEqual(roi[3], 195)

    def test_bright_sky_capped(self):
        # 高度占比极大时应被截断，防止天空撑大 OCR crop。
        roi = clamp_roi((0, 0, 1.0, 1.0), (1920, 1080), max_h_ratio=0.1)
        self.assertLessEqual(roi[3], 109)

    def test_normalized_roi_to_pixels(self):
        self.assertEqual(
            normalized_roi_to_pixels((0.0, 0.0, 0.5, 0.5), (1920, 1080)),
            (0, 0, 960, 540),
        )

    def test_invalid_frame_size(self):
        with self.assertRaises(ValueError):
            clamp_roi((0, 0, 1, 1), (0, 0))


class SignatureTests(unittest.TestCase):
    def test_from_dict_lines(self):
        sig = title_text_signature([{"text": "神木村"}, {"text": "2"}])
        self.assertEqual(sig, "神木村|2")

    def test_from_objects(self):
        class L:
            def __init__(self, t): self.text = t
        self.assertEqual(title_text_signature([L("A"), L("B")]), "A|B")


class AliasTests(unittest.TestCase):
    def test_load_flat(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.json"
            p.write_text(json.dumps({"史乌": "神木村"}), encoding="utf-8")
            self.assertEqual(load_aliases(p), {"史乌": "神木村"})

    def test_load_nested(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.json"
            p.write_text(json.dumps({"aliases": {"a": "b"}}), encoding="utf-8")
            self.assertEqual(load_aliases(p), {"a": "b"})

    def test_load_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.json"
            p.write_text(json.dumps([1, 2]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_aliases(p)


class FuzzyMatchTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            MapCandidate(1, ("神木村2",)),
            MapCandidate(2, ("神木村4",)),
            MapCandidate(3, ("魔法密林",)),
        ]

    def test_exact_after_normalize(self):
        matches = fuzzy_match_title("神木村II (频道1)", self.candidates)
        self.assertEqual(matches[0].map_id, 1)
        self.assertEqual(matches[0].score, 1.0)
        self.assertEqual(matches[0].method, "exact")

    def test_fuzzy_result(self):
        matches = fuzzy_match_title("神木村3", self.candidates, threshold=0.5)
        self.assertTrue(matches)
        self.assertEqual(matches[0].map_id, 1)  # 3 更接近 2

    def test_below_threshold(self):
        matches = fuzzy_match_title("完全无关的地名", self.candidates, threshold=0.9)
        self.assertEqual(matches, [])

    def test_empty_title(self):
        self.assertEqual(fuzzy_match_title("", self.candidates), [])

    def test_alias_applied_to_query_and_candidate(self):
        cands = [MapCandidate(9, ("神木村",))]
        matches = fuzzy_match_title("史乌", cands, aliases={"史乌": "神木村"})
        self.assertEqual(matches[0].map_id, 9)


class CanvasDisambiguationTests(unittest.TestCase):
    def test_single_match_returned_directly(self):
        match = TitleMatch(1, "x", 1.0)
        self.assertIs(disambiguate_by_canvas([match], [], lambda mid: 0.0), match)

    def test_pick_highest_canvas_score(self):
        matches = [TitleMatch(1, "x", 1.0), TitleMatch(2, "x", 1.0)]
        cands = [MapCandidate(1, ("x",), "c1"), MapCandidate(2, ("x",), "c2")]
        winner = disambiguate_by_canvas(matches, cands, lambda mid: 0.9 if mid == 2 else 0.2)
        self.assertEqual(winner.map_id, 2)

    def test_no_candidate_passes(self):
        matches = [TitleMatch(1, "x", 1.0), TitleMatch(2, "x", 1.0)]
        cands = [MapCandidate(1, ("x",), "c1"), MapCandidate(2, ("x",), "c2")]
        self.assertIsNone(disambiguate_by_canvas(matches, cands, lambda mid: 0.1))


class MapTitleReaderTests(unittest.TestCase):
    def test_identify_end_to_end(self):
        cands = [MapCandidate(1, ("神木村2",)), MapCandidate(2, ("魔法密林",))]
        calls = []

        def crop_fn(frame, roi):
            calls.append(roi)
            return frame

        def ocr_fn(image):
            return [{"text": "神木村II"}]

        reader = MapTitleReader(
            cands, crop_fn=crop_fn, ocr_callable=ocr_fn, roi=(0, 0, 0.4, 0.9)
        )
        result = reader.identify(object(), (1920, 1080))
        self.assertEqual(result.map_id, 1)
        self.assertLessEqual(calls[0][3], 195)  # ROI 已被 clamp

    def test_no_ocr_returns_last(self):
        reader = MapTitleReader([MapCandidate(1, ("a",))])
        self.assertIsNone(reader.identify(object(), (1920, 1080)))
        self.assertIsNone(reader.last_match)

    def test_empty_ocr_keeps_last(self):
        reader = MapTitleReader(
            [MapCandidate(1, ("a",))],
            crop_fn=lambda f, r: f,
            ocr_callable=lambda img: [],
        )
        reader.identify(object(), (1920, 1080))
        self.assertIsNone(reader.last_match)


class TitleIndexTests(unittest.TestCase):
    """标题索引：从地图 JSON 提取、落盘、读回、转候选。"""

    def test_index_from_maps_extracts_names(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "1.json").write_text(json.dumps({
                "mapId": 1, "name": "神木村",
                "mapInfo": {"streetName": "天空之城"},
            }), encoding="utf-8")
            (root / "2.json").write_text(json.dumps({
                "mapId": 2, "mapInfo": {"mapName": "魔法密林"},
            }), encoding="utf-8")
            (root / "3.json").write_text(json.dumps({"mapId": 3}), encoding="utf-8")
            (root / "4.json").write_text("{broken", encoding="utf-8")
            titles = index_titles_from_maps(root)
        self.assertEqual(titles[1], ["神木村", "天空之城"])
        self.assertEqual(titles[2], ["魔法密林"])
        self.assertNotIn(3, titles)          # 无标题不入表
        self.assertNotIn(4, titles)          # 坏文件跳过

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "idx.json"
            self.assertTrue(save_title_index(path, {10: ["甲"], 2: ["乙", "丙"]}))
            loaded = load_title_index(path)
        self.assertEqual(loaded[10], ["甲"])
        self.assertEqual(loaded[2], ["乙", "丙"])

    def test_load_missing_or_broken_returns_empty(self):
        self.assertEqual(load_title_index("/no/such/index.json"), {})
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.json"
            bad.write_text("{oops", encoding="utf-8")
            self.assertEqual(load_title_index(bad), {})

    def test_candidates_from_titles_sorted_and_filtered(self):
        cands = candidates_from_titles({5: ["b"], 1: ["a", " "], 3: []})
        self.assertEqual([c.map_id for c in cands], [1, 5])
        self.assertEqual(cands[0].names, ("a",))


if __name__ == "__main__":
    unittest.main()