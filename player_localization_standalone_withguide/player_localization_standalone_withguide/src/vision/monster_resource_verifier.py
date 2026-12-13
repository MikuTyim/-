"""Read-only native-WZ provenance for existing monster PNGs.

Only run on template reload, never on frames. Missing metadata is not a reason
to reject an exact native sprite, but conflicting metadata must not be bypassed.
"""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


def local_monster_frame_provider(downloader):
    # Never mutate the shared downloader's online setting or download resources
    # as a side effect of loading an existing template library.
    local = SimpleNamespace(allow_online=False)
    for name in ('resource_reader', 'parser_root', 'wz_iv', '_local_mob_path', '_resolve_local_uol'):
        if hasattr(downloader, name):
            setattr(local, name, getattr(downloader, name))

    def load(mob_id):
        from src.vision.mob_template_catalog import load_mob_source_frames
        frames, _ = load_mob_source_frames(local, mob_id)
        return frames
    return load


def _key(image):
    return image.shape, hashlib.sha256(image.tobytes()).digest()


def verify_missing_sources(matcher, mob_id, provider):
    """Adopt exact full sprites AND their exact feature crops, in memory only."""
    sources = matcher.template_sources
    if provider is None or sources.metadata_error:
        return 0
    pending = []
    for item in matcher.templates:
        full = getattr(item, 'global_file_path', item.file_path)
        names = {Path(item.file_path).name, Path(full).name}
        if id(item) not in matcher.source_entries and not any(n in sources.entries for n in names):
            pending.append((item, full, names))
    if not pending:
        return 0
    try:
        frames = provider(int(mob_id))
        index = {}
        for frame in frames:
            image = cv2.cvtColor(np.asarray(frame.image.convert('RGBA')), cv2.COLOR_RGBA2BGRA)
            for mirrored in (False, True):
                native = cv2.flip(image, 1) if mirrored else image
                proof = dict(source_action=frame.action, source_frame=frame.index, mirrored=mirrored)
                for pixels in (native, native[:, :, :3]):
                    index.setdefault(_key(pixels), (pixels, proof))
    except Exception as exc:
        sources.warn(f'Mob {mob_id}：本地 WZ 核验不可用（{type(exc).__name__}），未知模板保持原比例')
        return 0

    images = {}
    verified = 0
    resolved = set()
    def read(path):
        if path not in images:
            images[path] = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return images[path]

    for item, full, names in pending:
        native = read(full)
        match = index.get(_key(native)) if native is not None else None
        if match is None or not np.array_equal(native, match[0]):
            sources.warn(f'{Path(full).name}：与当前客户端 WZ 原生帧不一致，保持原比例')
            continue
        x, y = item.offset_x, item.offset_y
        w, h = item.feature_w, item.feature_h
        crop = native[y:y+h, x:x+w]
        feature = read(item.file_path) if full != item.file_path else crop
        # RGB-only crops may inherit the full sprite's alpha, as the matcher
        # already does. If alpha is saved explicitly it must agree as well.
        comparable = crop[:, :, :3] if feature is not None and feature.ndim == 3 and feature.shape[2] == 3 else crop
        if (feature is None or not np.array_equal(feature, comparable)
                or not np.array_equal(item.bgr, native[:, :, :3])
                or not np.array_equal(item.match_bgr, crop[:, :, :3])):
            sources.warn(f'{Path(item.file_path).name}：特征不是原图对应位置的精确裁剪，保持原比例')
            continue
        matcher.source_entries[id(item)] = dict(kind='resource', pixel_scale=1.,
            scale_rule='height', client_size=None, verification='wz_pixel_exact', **match[1])
        verified += 1
        resolved.update(names)
    missing = {f'{name}：缺少来源尺寸，保持原像素；请重新标定或补录' for name in resolved}
    sources.warnings[:] = [warning for warning in sources.warnings if warning not in missing]
    return verified
