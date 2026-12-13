"""Template provenance and non-cumulative render scaling (no capture or input)."""
from pathlib import Path
import hashlib
import json
import math

import cv2

from src.core.client_profiles import atomic_json

MANIFEST = 'player_template_sources.json'
MONSTER_MANIFEST = 'monster_template_sources.json'
SOURCE_MARKER = '__source_'
PLAYER_GROUPS = {
    'name': ('player_nametag.png','player_medal.png'),
    'feature': ('player_body.png','player_hat.png','player_costume.png','player_facing_right.png',
                'player_facing_left.png','player_feature_right.png','player_feature_left.png',
                'player_feature_mask_right.png','player_feature_mask_left.png'),
}


def client_size(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('请填写标定时游戏客户区的宽和高（不是显示器分辨率）')
    if any(isinstance(v, bool) or not isinstance(v, int) or not 200 <= v <= 16384 for v in value):
        raise ValueError('客户区宽高必须是 200–16384 的整数')
    return list(value)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(directory, filename=MANIFEST):
    path = Path(directory) / filename
    if not path.is_file():
        return dict(version=1, assets={})
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data,dict) or data.get('version') != 1 or not isinstance(data.get('assets'), dict):
        raise ValueError('模板来源记录损坏，请重新标定或补录来源')
    return data


def record_sources(directory, names, size=None, *, rule='height', filename=MANIFEST,
                   kind='screenshot', pixel_scale=1.):
    """Keep canonical files and immutable, resolution-labelled originals.

    Publish metadata last. Readers verify canonical AND original bytes, so a
    partial save never silently reuses the previous calibration's source size.
    """
    directory = Path(directory)
    data = load_manifest(directory, filename)
    if size is not None:
        size = client_size(size)
    if rule not in ('height', 'native'):
        raise ValueError('不支持的模板缩放规则')
    if kind not in ('screenshot', 'resource') or not math.isfinite(pixel_scale) or pixel_scale <= 0:
        raise ValueError('模板来源或原始倍率无效')
    for name in names:
        path = directory / name
        if Path(name).name != name or path.suffix.lower() != '.png':
            raise ValueError('模板文件名无效')
        if not path.is_file():
            continue
        if kind == 'screenshot' and size is None:
            data['assets'].pop(name, None)
            continue
        digest = _digest(path)
        label = f'{size[0]}x{size[1]}' if kind == 'screenshot' else f'resource_{pixel_scale:g}x'
        original = f'{path.stem}{SOURCE_MARKER}{label}_{digest[:12]}.png'
        target = directory / original
        if not target.exists():
            with target.open('xb') as output:
                output.write(path.read_bytes())
        elif _digest(target) != digest:
            raise ValueError('原始模板校验失败；未覆盖原图')
        data['assets'][name] = dict(kind=kind, client_size=size, scale_rule=rule,
            pixel_scale=float(pixel_scale), original=original, sha256=digest)
        if name in PLAYER_GROUPS['feature'] and (directory/'player_profile.json').is_file():
            data['assets'][name]['geometry_sha256'] = _digest(directory/'player_profile.json')
    atomic_json(directory / filename, data)
    return data


class TemplateSources:
    """Loaded only on reload/size transition; no per-match disk I/O."""
    def __init__(self, directory, filename=MANIFEST):
        self.directory = Path(directory)
        self.warnings = []
        self.native = {}
        self.entries = {}
        self.checked = {}
        self.metadata_error = False
        try:
            self.entries = load_manifest(directory, filename)['assets']
        except (ValueError, OSError, TypeError) as exc:
            self.metadata_error = True
            self.warn(str(exc))
        self.scales = {}

    def warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)

    def entry(self, name):
        if name in self.checked:
            return self.checked[name]
        path = self.directory / name
        self.checked[name] = None
        if not path.is_file():
            return None  # Deleted canonical templates must NEVER be resurrected.
        entry = self.entries.get(name)
        if not entry:
            self.warn(f'{name}：缺少来源尺寸，保持原像素；请重新标定或补录')
            return None
        try:
            original = entry['original']
            if Path(original).name != original or SOURCE_MARKER not in original:
                raise ValueError()
            if entry['kind'] == 'screenshot':
                w, h = client_size(entry['client_size'])
                if f'{SOURCE_MARKER}{w}x{h}_' not in original:
                    raise ValueError()
            elif entry['kind'] != 'resource':
                raise ValueError()
            if entry['scale_rule'] not in ('height', 'native'):
                raise ValueError()
            if _digest(path) != entry['sha256'] or _digest(self.directory / original) != entry['sha256']:
                raise ValueError()
            if entry.get('geometry_sha256') and _digest(self.directory/'player_profile.json') != entry['geometry_sha256']:
                raise ValueError()
            if entry['kind']=='resource' and not (isinstance(entry.get('pixel_scale'),(float,int))
                    and math.isfinite(entry['pixel_scale']) and entry['pixel_scale']>0):
                raise ValueError()
            if entry['kind']=='resource' and f"{SOURCE_MARKER}resource_{entry['pixel_scale']:g}x_" not in original:
                raise ValueError()
            self.checked[name] = entry
            return entry
        except (ValueError, KeyError, OSError, TypeError):
            self.warn(f'{name}：文件名、来源记录或原图不一致，已禁用自动缩放')
            return None

    def scale(self, name, shape):
        key = (name, tuple(shape[:2]) if shape is not None else None)
        if key in self.scales:
            return self.scales[key]
        entry = self.entry(name)
        factor = 1.
        if entry and shape is not None:
            if entry['kind'] == 'screenshot' and entry['scale_rule'] == 'height':
                factor = shape[0] / entry['client_size'][1]
        self.scales[key] = factor
        return factor

    def read(self, name, shape=None, flags=cv2.IMREAD_COLOR):
        key = (name, flags)
        if key not in self.native:
            entry = self.entry(name)
            path = self.directory / (entry['original'] if entry else name)
            self.native[key] = cv2.imread(str(path), flags) if path.is_file() else None
        image = self.native[key]
        if image is None:
            return None
        factor = self.scale(name, shape)
        if abs(factor - 1.) < 1e-9:
            return image
        size = (max(1, round(image.shape[1] * factor)), max(1, round(image.shape[0] * factor)))
        if shape is not None and (size[0]>shape[1] or size[1]>shape[0]):
            self.warn(f'{name}：换算后大于当前客户区，跳过该模板')
            return None
        interpolation = cv2.INTER_NEAREST if 'mask' in name else (cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
        return cv2.resize(image, size, interpolation=interpolation)

    def check_player_geometry(self, shape):
        names=[name for name in PLAYER_GROUPS['feature'] if (self.directory/name).is_file()
               and name not in ('player_hat.png','player_costume.png','player_facing_right.png','player_facing_left.png')]
        if not names:return
        entries=[self.entry(name) for name in names]
        bases={(tuple(e.get('client_size') or []),e.get('scale_rule'),e.get('geometry_sha256')) for e in entries if e}
        if len(bases)>1 or any(e is None for e in entries):
            self.warn('身体、特征、掩膜的来源不一致：整组保持原像素，请重新标定或整组补录')
            for name in PLAYER_GROUPS['feature']:
                self.scales[(name,tuple(shape[:2]) if shape is not None else None)] = 1.

    def status(self, shape=None):
        assets = {name:dict(client_size=e.get('client_size'),kind=e.get('kind'),
            scale=self.scale(name,shape)) for name,e in self.entries.items()
            if (self.directory/name).is_file() and isinstance(e,dict)}
        return dict(client_size=list(reversed(shape[:2])) if shape is not None else None,
            warnings=list(self.warnings), assets=assets)


def scale_profile(profile, factor):
    result = dict(profile)
    for key in ('char_w','char_h','feature_w','feature_h','offset_from_feet_y','offset_from_center_x'):
        if isinstance(result.get(key),(float,int)):
            result[key] = result[key] * factor if key == 'offset_from_center_x' else round(result[key] * factor)
    for key in ('feature_polygon_right','feature_polygon_left'):
        if result.get(key):
            result[key] = [[round(x*factor),round(y*factor)] for x,y in result[key]]
    if 'feature_mask_pixels' in result:
        result['feature_mask_pixels'] = round(result['feature_mask_pixels']*factor*factor)
    return result


def canonical_pngs(directory):
    return sorted(p for p in Path(directory).glob('*.png') if SOURCE_MARKER not in p.name)


def record_derived_source(target, source):
    """A manually recropped monster feature inherits its unchanged full sprite."""
    target,source=Path(target),Path(source)
    entry=TemplateSources(source.parent,MONSTER_MANIFEST).entry(source.name)
    if entry:
        record_sources(target.parent,[target.name],entry.get('client_size'),rule=entry['scale_rule'],
            kind=entry['kind'],pixel_scale=entry['pixel_scale'],filename=MONSTER_MANIFEST)
    else:
        record_sources(target.parent,[target.name],filename=MONSTER_MANIFEST)
