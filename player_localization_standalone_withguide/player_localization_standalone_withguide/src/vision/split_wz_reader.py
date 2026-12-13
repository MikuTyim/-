"""Lazy reader for MSCW's hierarchical, BMS-encrypted WZ archives.

779 is the archive's offset/hash parameter, not a game release number.
Only the required property archive and linked minimap canvas are opened.
"""
from pathlib import Path
import re
import sys
import threading

from src.core.client_profiles import atomic_json
from src.vision.wz_map_reader import WzMapReader, WzMapReadError


class SplitWzReader:
    def __init__(self, data_root, parser_root, version=779):
        self.data_root = Path(data_root).resolve() if data_root else None
        self.parser_root = str(parser_root)
        self.version = version
        self.lock = threading.RLock()
        self._maps = {}
        self._names = None
        self._mobs = None
        self._ids = None

    def _backend(self):
        if self.parser_root not in sys.path:
            sys.path.insert(0, self.parser_root)
        from wzpy.wz_file import WzFile
        return WzFile

    def _archives(self, relative):
        if self.data_root is None:
            raise ValueError('尚未设置资源目录，请手动选择 Data 目录')
        directory = self.data_root / relative
        return sorted(p for p in directory.glob('*.wz')
                      if re.search(r'_\d+\.wz$', p.name))

    def _image(self, relative, filename, callback):
        with self.lock:
            for path in self._archives(relative):
                with self._backend().open(str(path), region='BMS', version=self.version,
                                          writable=False) as archive:
                    image = archive.root.images.get(filename)
                    if image is not None:
                        return callback(image, path)
        raise FileNotFoundError(f'当前客户端缺少 {relative}/{filename}')

    def _canvas(self, node, image_root, seen=None):
        from wzpy.canvas import decode_canvas
        seen = set() if seen is None else seen
        if len(seen) > 8:
            raise WzMapReadError('Canvas 链接层数超限')
        link = node.child('_outlink')
        if link is not None:
            value = str(link.value)
            if value in seen:
                raise WzMapReadError('Canvas 链接循环')
            seen.add(value)
            parts = value.replace('\\', '/').split('/')
            if any(p in ('..', '') for p in parts):
                raise WzMapReadError('Canvas 链接无效')
            index = next((i for i, part in enumerate(parts) if part.endswith('.img')), None)
            if index is None:
                raise WzMapReadError('Canvas 链接缺少 IMG')
            def read(image, _):
                root = image.parse()
                target = root.get('/'.join(parts[index + 1:]))
                if target is None:
                    raise WzMapReadError('Canvas 链接目标不存在')
                return self._canvas(target, root, seen)
            return self._image('/'.join(parts[:index]), parts[index], read)
        link = node.child('_inlink')
        if link is not None:
            value = str(link.value)
            if value in seen:
                raise WzMapReadError('Canvas 链接循环')
            seen.add(value)
            return self._canvas(image_root.get(value), image_root, seen)
        return decode_canvas(node, region='BMS').convert('RGBA')

    def list_map_ids(self):
        if self.data_root is None:
            raise ValueError('尚未设置资源目录')
        with self.lock:
            if self._ids is None:
                ids = set()
                for directory in sorted((self.data_root / 'Map' / 'Map').glob('Map[0-9]')):
                    for path in self._archives(directory.relative_to(self.data_root)):
                        with self._backend().open(str(path), region='BMS', version=self.version,
                                                  writable=False) as archive:
                            ids.update(int(name[:-4]) for name in archive.root.images
                                       if re.fullmatch(r'\d{9}\.img', name))
                self._ids = tuple(sorted(ids))
            return self._ids

    def has_map(self, map_id):
        return int(map_id) in self.list_map_ids()

    def source_signature(self, map_id):
        category = f'{int(map_id):09d}'[0]
        result = {'split_wz_version': self.version}
        for relative in (f'Map/Map/Map{category}', f'Map/Map/Map{category}/_Canvas', 'String'):
            for path in self._archives(relative):
                stat = path.stat()
                result[str(path)] = [stat.st_mtime_ns, stat.st_size]
        return result

    def load_map(self, map_id):
        map_id = int(map_id)
        signature = self.source_signature(map_id)
        with self.lock:
            cached = self._maps.get(map_id)
            if cached and cached[0] == signature:
                return cached[1]
            name = f'{map_id:09d}.img'
            def read(image, path):
                root = image.parse_partial(only=WzMapReader.REQUIRED_TOP_LEVEL)
                dimensions = []
                def decode(node, **_):
                    pixels = self._canvas(node, root)
                    dimensions[:] = pixels.size
                    return pixels
                payload = WzMapReader._adapt_tree(root, map_id, str(path), canvas_decoder=decode)
                if dimensions:
                    payload['miniMap'].update(canvasWidth=dimensions[0], canvasHeight=dimensions[1])
                entry = next((n for n in self.map_names() if n['map_id'] == map_id), {})
                payload.update(name=entry.get('name_en', payload['name']),
                               streetName=entry.get('street', ''), _source='split_wz')
                return payload
            payload = self._image(f'Map/Map/Map{name[0]}', name, read)
            self._maps[map_id] = (signature, payload)
            return payload

    def map_names(self):
        with self.lock:
            if self._names is None:
                def read(image, _):
                    entries = []
                    for group in image.parse().children():
                        for item in group.children():
                            title = item.child('mapName')
                            street = item.child('streetName')
                            if item.name.isdigit() and title is not None:
                                entries.append({'map_id': int(item.name), 'name_cn': '',
                                                'name_en': str(title.value),
                                                'street': str(street.value) if street else '',
                                                'ocr_aliases': [], 'mob_ids': []})
                    return entries
                self._names = self._image('String', 'Map.img', read)
            return self._names

    def ensure_map_index(self, destination):
        destination = Path(destination)
        if not destination.exists():
            atomic_json(destination, {'version': 1, 'source': 'split_wz', 'maps': self.map_names()})

    def mob_names(self):
        with self.lock:
            if self._mobs is None:
                def read(image, _):
                    return [{'id': int(item.name), 'name': str(item.child('name').value)}
                            for item in image.parse().children()
                            if item.name.isdigit() and item.child('name') is not None]
                self._mobs = self._image('String', 'Mob.img', read)
            return self._mobs

    def mob_frames(self, mob_id):
        def read(image, _):
            root = image.parse()
            frames = []
            for action in root.children():
                if not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9]*', action.name):
                    continue
                for frame in action.children():
                    if frame.name.isdigit() and getattr(frame, 'type_name', '') == 'Canvas':
                        frames.append((action.name, int(frame.name), self._canvas(frame, root)))
            return frames
        return self._image('Mob/_Canvas', f'{int(mob_id):07d}.img', read)


def build_client_resources(profiles):
    """Construct scoped resources without importing any other client's files."""
    from src.vision.asset_downloader import AssetDownloader
    paths = profiles.paths()
    profile = profiles.active
    root = Path(profile['data_root']) if profile.get('data_root') else None
    parser = Path(__file__).resolve().parents[2] / 'wz_python_tool'
    for key in ('player_templates', 'monster_templates', 'maps', 'topology_cache'):
        paths[key].mkdir(parents=True, exist_ok=True)
    if profile['format'] == 'split_wz':
        reader = SplitWzReader(root, parser)
        # Names are small; no map canvases or full game archives at startup.
        try:
            reader.ensure_map_index(paths['local_maps'])
        except Exception as exc:
            print(f'[客户端配置] 本客户端地图表暂不可用：{exc}')
    else:
        reader = WzMapReader(str(root / 'Map'), parser_root=str(parser))
        if profiles.active_id != 'legacy' and not paths['local_maps'].exists():
            source = root / 'String' / 'Map.img'
            if source.exists():
                try:
                    WzKey, WzImage, _ = reader._load_backend()
                    image = WzImage.from_bytes(source.read_bytes(), key=WzKey(bytes.fromhex('4D23C72B')), name='Map.img')
                    entries = []
                    for group in image.parse().children():
                        for item in group.children():
                            title = item.child('mapName')
                            street = item.child('streetName')
                            if item.name.isdigit() and title is not None:
                                entries.append({'map_id':int(item.name), 'name_cn':'', 'name_en':str(title.value),
                                                'street':str(street.value) if street is not None else '',
                                                'ocr_aliases':[], 'mob_ids':[]})
                    if getattr(image, 'truncated', False) or not entries:
                        raise ValueError('String/Map.img 读取不完整或没有名称')
                    atomic_json(paths['local_maps'], {'version':1, 'source':'local_img', 'maps':entries})
                except Exception as exc:
                    print(f'[客户端配置] 本客户端地图名称表不可用，请手动指定地图 ID：{exc}')
    downloader = AssetDownloader(output_dir=str(paths['monster_templates']),
                                 local_mob_dir=str(root / 'Mob') if root else str(paths['base'] / 'Mob'), parser_root=str(parser),
                                 wz_iv_hex='00000000' if profile['format'] == 'split_wz' else '4D23C72B',
                                 allow_online=profiles.active_id == 'legacy' and bool(profile.get('allow_online', False)),
                                 resource_reader=reader if profile['format'] == 'split_wz' else None)
    return reader, downloader
