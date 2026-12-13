"""Client-scoped settings and assets; selection is applied only at startup."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import uuid


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class ClientProfiles:
    """Never copy another client's ROIs, routes, credentials or calibration."""
    def __init__(self, project_root):
        self.project_root = Path(project_root).resolve()
        self.directory = self.project_root / 'client_profiles'
        self.manifest = self.directory / 'profiles.json'
        self.lock = threading.RLock()
        self.data = {'version': 1, 'selected': 'legacy', 'profiles': [
            {'id': 'legacy', 'name': '原客户端', 'format': 'img',
             'data_root': str(self.project_root), 'allow_online': True},
            {'id': 'mscw', 'name': '英文客户端 MSCW', 'format': 'split_wz',
             'data_root': '',
             'allow_online': False},
        ]}
        if self.manifest.exists():
            # Corrupt selection must not silently load a different client's data.
            saved = json.loads(self.manifest.read_text(encoding='utf-8'))
            self._validate(saved)
            self.data = saved
        self.active_id = self.data['selected']
        self.active = self.get(self.active_id)

    @staticmethod
    def _validate(data):
        if not isinstance(data, dict) or data.get('version') != 1:
            raise ValueError('客户端配置清单格式错误')
        ids = set()
        for item in data.get('profiles', []):
            ident = item.get('id', '')
            if not re.fullmatch(r'[a-z0-9_-]{1,64}', ident) or ident in ids:
                raise ValueError('客户端配置 ID 无效或重复')
            if item.get('format') not in ('img', 'split_wz'):
                raise ValueError('未知客户端数据格式')
            ids.add(ident)
        if 'legacy' not in ids or data.get('selected') not in ids:
            raise ValueError('客户端选择不存在')

    def get(self, ident):
        for item in self.data['profiles']:
            if item['id'] == ident:
                return copy.deepcopy(item)
        raise ValueError('客户端配置不存在')

    def paths(self, ident=None):
        ident = ident or self.active_id
        self.get(ident)
        base = self.project_root if ident == 'legacy' else self.directory / ident
        return {'config': base / 'config.json', 'player_templates': base / 'assets' / 'templates',
                'monster_templates': base / 'templates', 'local_maps': base / 'assets' / 'local_maps.json',
                'custom_mobs': base / 'assets' / 'custom_map_mobs.json',
                'topology_cache': base / 'assets' / 'topology_cache',
                'maps': base / 'data' / 'maps', 'base': base}

    def defaults(self):
        if self.active_id == 'legacy':
            return {}
        return {'movement_base_speed_px_s': 150.0 if self.active['format'] == 'split_wz' else 125.0,
                'window_title': 'MapleStory', 'yellow_dot_algorithm':
                'outlined' if self.active['format'] == 'split_wz' else 'legacy',
                'patrol_platforms': '', 'single_patrol_positions': '50%',
                'patrol_position_overrides': {}, 'cross_map_patrol_maps': [],
                'cross_map_patrol_route': '', 'rest_platform_id': None,
                'reconnect_enabled': False, 'lie_detector_mouse_control_enabled': False}

    def packet(self):
        with self.lock:
            self.refresh()
            saved=self.get(self.active_id)
            resource_changed=(self._root_key(saved.get('data_root',''))!=self._root_key(self.active.get('data_root',''))
                              or saved['format']!=self.active['format'])
            return {'active_id': self.active_id, 'selected_id': self.data['selected'],
                    'restart_required': self.active_id != self.data['selected'] or resource_changed,
                    'resource_restart_required':resource_changed,'active_resource_root':self.active.get('data_root',''),
                    'profiles': copy.deepcopy(self.data['profiles']),
                    'directory': str(self.paths()['base'])}

    def select(self, ident):
        with self.lock:
            self.refresh()
            self.get(ident)
            updated = copy.deepcopy(self.data)
            updated['selected'] = ident
            atomic_json(self.manifest, updated)
            self.data = updated
        return self.packet()

    def create(self, name, data_root, data_format):
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60:
            raise ValueError('客户端名称需为 1～60 个字符')
        if data_format not in ('img', 'split_wz'):
            raise ValueError('未知客户端数据格式')
        if not isinstance(data_root, str) or not data_root.strip() or not Path(data_root).is_dir():
            raise ValueError('客户端数据目录不存在')
        with self.lock:
            self.refresh()
            if any(p['name'] == name.strip() for p in self.data['profiles']):
                raise ValueError('客户端名称已存在')
            item = {'id': 'client_' + uuid.uuid4().hex[:12], 'name': name.strip(),
                    'data_root': str(Path(data_root).resolve()), 'format': data_format,
                    'allow_online': False}
            updated = copy.deepcopy(self.data)
            updated['profiles'].append(item)
            atomic_json(self.manifest, updated)
            self.data = updated
            return item

    def set_resource_root(self, ident, data_root):
        """Explicitly chosen root only; retain calibration and profile identity."""
        if not isinstance(data_root,str) or not data_root.strip():
            raise ValueError('请手动选择资源目录')
        root=Path(data_root)
        if not root.is_absolute() or not root.is_dir():
            raise ValueError('资源目录必须是存在的绝对路径')
        with self.lock:
            self.get(ident)
            updated=json.loads(self.manifest.read_text(encoding='utf8')) if self.manifest.exists() else copy.deepcopy(self.data)
            self._validate(updated)
            item=next(p for p in updated['profiles'] if p['id']==ident)
            item['data_root']=str(root.resolve())
            atomic_json(self.manifest,updated)
            self.data=updated
        return self.get(ident)

    @staticmethod
    def _root_key(path):
        return os.path.normcase(str(Path(path).resolve())) if path else ''

    def refresh(self):
        # Observe changes made by the other frontend, without changing the
        # active reader/configuration underneath a running process.
        with self.lock:
            if self.manifest.exists():
                data=json.loads(self.manifest.read_text(encoding='utf-8'))
                self._validate(data)
                self.data=data

    def resource_target(self, root, fmt, origin_id):
        self.refresh();origin=self.get(origin_id)
        target=next((p for p in self.data['profiles'] if p['format']==fmt
                     and self._root_key(p.get('data_root',''))==self._root_key(root)),None)
        if target is None and origin['format']==fmt and not origin.get('data_root'):
            target=origin
        if target is None:
            ident='resource_'+hashlib.sha256((fmt+'|'+self._root_key(root)).encode()).hexdigest()[:20]
            if any(p['id']==ident for p in self.data['profiles']):raise ValueError('资源档案冲突，请检查配置清单')
            target=dict(id=ident,name=Path(root).parent.name if Path(root).name.lower()=='data' else Path(root).name,
                        format=fmt,data_root=root,allow_online=False)
        return copy.deepcopy(target)

    def commit_resources(self, checked, origin_id, *, index_writer=atomic_json):
        """Publish a checked root and derived name index; never copy calibration.

        Exact known directories reuse their profile. A different client gets
        a separate deterministic profile, even when its resource format agrees.
        """
        root=str(Path(checked['path']).resolve());fmt=checked['format']
        if fmt not in ('img','split_wz'):raise ValueError('未知资源格式')
        with self.lock:
            target=self.resource_target(root,fmt,origin_id);updated=copy.deepcopy(self.data)
            updated['profiles']=[p for p in updated['profiles'] if p['id']!=target['id']]+[target]
            target['data_root']=root
            updated['selected']=target['id']
            base=self.project_root if target['id']=='legacy' else self.directory/target['id']
            index_path=base/'assets'/'local_maps.json'
            previous=json.loads(index_path.read_text(encoding='utf8')) if index_path.exists() else None
            index=dict(version=1,source='split_wz' if fmt=='split_wz' else 'local_img',resource_root=root,maps=checked['names'])
            index_writer(index_path,index)
            try:atomic_json(self.manifest,updated)
            except Exception:
                if previous is not None:index_writer(index_path,previous)
                else:index_path.unlink(missing_ok=True)
                raise
            self.data=updated
            return copy.deepcopy(target)

    def save_config(self, config):
        with self.lock:
            atomic_json(self.paths()['config'], {k: v for k, v in config.items() if not k.startswith('_')})
