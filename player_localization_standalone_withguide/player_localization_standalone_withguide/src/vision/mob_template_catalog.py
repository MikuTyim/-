"""Explicit, non-destructive selection of additional original mob frames."""
from __future__ import annotations
import io
import os
import re
import sys
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import requests
from PIL import Image
from src.vision.asset_downloader import AssetDownloader, HEADERS, _public_error
from src.vision.template_resolution import MONSTER_MANIFEST, record_sources

ACTION_NAMES = {"stand": "站立", "move": "移动", "hit1": "受击", "jump": "跳跃", "fly": "飞行", "die1": "死亡", "die2": "死亡"}
_write_lock = threading.Lock()

@dataclass
class MobSourceFrame:
    action: str
    index: int
    image: Image.Image
    first: bool = False

    def key(self, direction):
        # Keep the first-frame filenames used by the existing downloader.
        suffix = "" if self.action == "stand" and self.first else "_" + self.action
        if not self.first:
            suffix += "_frame" + str(self.index)
        return "mob" + suffix + "_" + direction

    def label(self, direction):
        warning = " ⚠ 死亡帧，可能误识别尸体" if self.action.startswith("die") else ""
        return f"{ACTION_NAMES.get(self.action, self.action)} ({self.action}) · 帧 {self.index} / {'右' if direction == 'right' else '左'}{warning}"

def _mark_first(frames):
    first = {}
    for frame in frames:
        first[frame.action] = min(first.get(frame.action, frame.index), frame.index)
    for frame in frames:
        frame.first = frame.index == first[frame.action]
    return sorted(frames, key=lambda frame: (frame.action, frame.index))

def load_mob_source_frames(downloader, mob_id):
    """Prefer local IMG, falling back to the original PNG archive only."""
    reader = getattr(downloader, 'resource_reader', None)
    if reader is not None:
        frames = [MobSourceFrame(action, index, pixels) for action, index, pixels in reader.mob_frames(int(mob_id))]
        if not frames:
            raise ValueError('当前客户端没有可用怪物动作帧')
        return _mark_first(frames), '当前客户端本地 WZ'
    frames = []
    path = downloader._local_mob_path(int(mob_id))
    local_error = None
    if os.path.isfile(path):
        try:
            if downloader.parser_root not in sys.path:
                sys.path.insert(0, downloader.parser_root)
            from wzpy.crypto import WzKey
            from wzpy.wz_image import WzImage
            from wzpy.canvas import decode_canvas
            img = WzImage.from_bytes(Path(path).read_bytes(), key=WzKey(downloader.wz_iv), name=Path(path).name)
            root = img.parse()
            if getattr(img, "truncated", False):
                raise ValueError("本地怪物 IMG 数据不完整")
            for action_node in root.children():
                action = str(action_node.name)
                if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9]*", action):
                    continue
                resolved = downloader._resolve_local_uol(action_node)
                if resolved is None:
                    continue
                for child in resolved.children():
                    if not str(child.name).isdigit():
                        continue
                    canvas = downloader._resolve_local_uol(child)
                    if getattr(canvas, "type_name", "") == "Canvas":
                        frames.append(MobSourceFrame(action, int(child.name), decode_canvas(canvas, region="GMS").convert("RGBA")))
            if frames:
                return _mark_first(frames), "本地 IMG"
        except Exception as exc:
            local_error = _public_error(exc)
            frames = []  # Never mix a partially decoded IMG with another revision.
    if not getattr(downloader, 'allow_online', True):
        raise ValueError('当前客户端没有可用本地动作帧，禁止混用旧版本在线模板')
    try:
        response = requests.get(f"{downloader.base_url}/mob/{int(mob_id)}/download", headers=HEADERS, timeout=(5, 20))
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            seen = set()
            for entry in archive.infolist():
                match = re.fullmatch(r"([a-zA-Z][a-zA-Z0-9]*)_(\d+)\.png", Path(entry.filename).name, re.I)
                if not match or entry.file_size > 8_000_000:
                    continue
                action, index = match[1].lower(), int(match[2])
                if (action, index) in seen:
                    continue
                with Image.open(io.BytesIO(archive.read(entry))) as image:
                    frames.append(MobSourceFrame(action, index, image.convert("RGBA")))
                seen.add((action, index))
        if not frames:
            raise ValueError("原始动作资源中没有可用帧")
        return _mark_first(frames), "在线原始动作包"
    except Exception as exc:
        detail = f"；本地解析：{local_error}" if local_error else ""
        raise ValueError("无法加载怪物原始帧：" + _public_error(exc) + detail) from exc

def available_mob_frames(frames, template_dir):
    """Orphan files count as present: never overwrite hand-edited features."""
    directory = Path(template_dir)
    result = []
    for frame in frames:
        for direction in ("right", "left"):
            key = frame.key(direction)
            if ((directory / (key + ".png")).exists()
                    or (directory / (key.replace("mob_", "mob_global_", 1) + ".png")).exists()):
                continue
            result.append((key, frame, direction))
    return result

def source_frame_image(frame, direction):
    return frame.image if direction == "right" else frame.image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

def add_mob_frames(frames, template_dir, keys):
    if not isinstance(keys, list) or not keys or len(keys) > 128 or any(not isinstance(key, str) for key in keys):
        raise ValueError("请选择 1–128 个模板")
    catalog = {frame.key(direction): (frame, direction) for frame in frames for direction in ("right", "left")}
    keys = list(dict.fromkeys(keys))
    if any(key not in catalog for key in keys):
        raise ValueError("原始帧已变化或所选模板无效，请重新加载")
    directory = Path(template_dir)
    added = []
    encoded = []
    for key in keys:
        frame, direction = catalog[key]
        image = source_frame_image(frame, direction)
        bgra = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGBA2BGRA)
        full = io.BytesIO(); image.save(full, "PNG")
        ok, feature = cv2.imencode(".png", AssetDownloader._extract_feature_sprite(bgra))
        if not ok:
            raise ValueError("生成特征图失败")
        encoded.append((key, full.getvalue(), feature.tobytes()))
    with _write_lock:
        directory.mkdir(parents=True, exist_ok=True)
        created = []
        try:
            for key, full, feature in encoded:
                full_path = directory / (key.replace("mob_", "mob_global_", 1) + ".png")
                feature_path = directory / (key + ".png")
                if full_path.exists() or feature_path.exists():
                    continue
                for target, data in ((full_path, full), (feature_path, feature)):
                    with target.open("xb") as output:
                        created.append(target)
                        output.write(data)
                added.append(key)
            if created:
                record_sources(directory,[p.name for p in created],filename=MONSTER_MANIFEST,kind='resource')
        except Exception:
            for target in created:
                target.unlink(missing_ok=True)
            raise
    return added
