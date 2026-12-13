"""Independent loopback-only web debugger. No Tk imports or input injection."""
from __future__ import annotations
import argparse
from collections import deque
import copy
import ctypes
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import socket
from pathlib import Path
import sys
import threading
import time
import base64
import uuid
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
LAB = Path(__file__).resolve().parent
STATIC = LAB/'static'
import cv2
import numpy as np
from src.core.client_profiles import ClientProfiles, atomic_json
from player_localization_lab.locator import PlayerLocator, load_player_config, draw_predicted_feet
from player_localization_lab.auto_map import AutoMapReader
from player_localization_lab.geometry_loader import GeometryLoader
from player_localization_lab.calibration import CalibrationStore
from player_localization_lab.recording import FrameRecorder, wall_time
from player_localization_lab.native_hotkeys import NativeHotkeys
from player_localization_lab.resource_setup import ResourceSetup,browse


def defaults():
    profiles = ClientProfiles(ROOT)
    player_config = load_player_config(profiles.active_id,ROOT)
    # Never copy credentials or F6 settings into the experiment.
    return dict(profile=profiles.active_id,map_id='',auto_map=True,hwnd=0,capture_hz=30,player_hz=30,
        minimap_scale=1.,world_screen_scale=1.,world_screen_scale_auto=True,base_speed=150. if profiles.active['format']=='split_wz' else 125.,
        speed_percent=100.,feature_threshold=player_config.get('player_feature_entry_threshold', .58),
        yellow_algorithm='outlined',flow_resize_mode='two_stage',minimap_roi=None,excluded_rois=[],
        locate_yellow=True,locate_name=False,locate_feature=False,recording_mode='light',
        feature_identity_policy=player_config.get('player_feature_identity_policy','balanced'))


def validate(settings):
    base = defaults()
    if not isinstance(settings,dict) or set(settings)-set(base): raise ValueError('设置包含未知字段')
    base.update(settings)
    # Preserve an explicitly changed absolute factor from older lab configs.
    if 'world_screen_scale_auto' not in settings and settings.get('world_screen_scale',1.)!=1.:
        base['world_screen_scale_auto']=False
    # Old experiment configs used player_hz for BOTH capture and calculation.
    if 'capture_hz' not in settings and 'player_hz' in settings:
        base['capture_hz'] = settings['player_hz']
    if not isinstance(base['auto_map'],bool): raise ValueError('自动地图识别必须是勾选值')
    for key in ('locate_yellow','locate_name','locate_feature','world_screen_scale_auto'):
        if not isinstance(base[key],bool): raise ValueError('定位算法开关必须是勾选值')
    if not any(base[key] for key in ('locate_yellow','locate_name','locate_feature')):
        raise ValueError('至少勾选一种参与定位的算法')
    if not isinstance(base['recording_mode'],str) or base['recording_mode'] not in ('light','full'):
        raise ValueError('录制模式无效')
    if not isinstance(base['feature_identity_policy'],str) or base['feature_identity_policy'] not in ('balanced','strict'):
        raise ValueError('特征定位策略无效')
    ClientProfiles(ROOT).get(base['profile'])
    if not isinstance(base['map_id'],str) or (base['map_id'] and not base['map_id'].isdigit()) or len(base['map_id'])>10: raise ValueError('地图 ID 无效')
    for key,lo,hi in [('hwnd',0,2**63-1),('capture_hz',1,60),('player_hz',1,60),('minimap_scale',.25,4),
                     ('world_screen_scale',.25,4),('base_speed',10,1000),('speed_percent',1,200),('feature_threshold',.5,.99)]:
        v=base[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi: raise ValueError(key+' 超出范围')
    base['hwnd']=int(base['hwnd'])
    if base['yellow_algorithm'] not in ('legacy','outlined'): raise ValueError('黄点算法无效')
    if not isinstance(base['flow_resize_mode'],str) or base['flow_resize_mode'] not in ('area','two_stage'): raise ValueError('光流缩图方式无效')
    def roi(value):
        if not isinstance(value,list) or len(value)!=4 or any(isinstance(v,bool) or not isinstance(v,int) for v in value): raise ValueError('框选坐标格式无效')
        if min(value[:2])<0 or min(value[2:])<4 or max(value)>16384: raise ValueError('框选范围无效')
    if base['minimap_roi'] is not None: roi(base['minimap_roi'])
    if not isinstance(base['excluded_rois'],list) or len(base['excluded_rois'])>12: raise ValueError('排除区域过多')
    for box in base['excluded_rois']: roi(box)
    return base


def windows():
    from src.core.window import user32
    result=[]
    callback_type=ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
    def visit(hwnd,_):
        if user32.IsWindowVisible(hwnd):
            length=user32.GetWindowTextLengthW(hwnd)
            if length:
                name=ctypes.create_unicode_buffer(length+1)
                user32.GetWindowTextW(hwnd,name,length+1)
                rect=wintypes.RECT()
                user32.GetClientRect(hwnd,ctypes.byref(rect))
                if rect.right>100 and rect.bottom>100:
                    result.append(dict(hwnd=int(hwnd),title=name.value,width=rect.right,height=rect.bottom))
        return True
    callback=callback_type(visit)
    user32.EnumWindows(callback,0)
    return result


class ReadOnlyDirection:
    """Only left stick / left-right keys; D-pad is NOT movement input."""
    def __init__(self):
        self.dll=None
        for name in ('xinput1_4','xinput1_3','xinput9_1_0'):
            try: self.dll=ctypes.WinDLL(name); break
            except OSError: pass
        class Gamepad(ctypes.Structure):
            _fields_=[('buttons',wintypes.WORD),('lt',ctypes.c_ubyte),('rt',ctypes.c_ubyte),
                ('lx',ctypes.c_short),('ly',ctypes.c_short),('rx',ctypes.c_short),('ry',ctypes.c_short)]
        class State(ctypes.Structure):
            _fields_=[('packet',wintypes.DWORD),('gamepad',Gamepad)]
        self.State=State
        self.user32=ctypes.windll.user32
        self.user32.GetForegroundWindow.restype=wintypes.HWND
        self.f8_down = bool(self.user32.GetAsyncKeyState(0x77)&0x8000)
        self.f7_down = bool(self.user32.GetAsyncKeyState(0x76)&0x8000)

    def recording_pressed(self, hwnd):
        down = bool(self.user32.GetAsyncKeyState(0x76)&0x8000)
        pressed, self.f7_down = down and not self.f7_down, down
        modified = any(self.user32.GetAsyncKeyState(v)&0x8000 for v in (0x10,0x11,0x12,0x5B,0x5C))
        return bool(pressed and not modified and hwnd and self.user32.GetForegroundWindow()==hwnd)

    def prediction_test_pressed(self, hwnd):
        down = bool(self.user32.GetAsyncKeyState(0x77)&0x8000)
        pressed, self.f8_down = down and not self.f8_down, down
        modified = any(self.user32.GetAsyncKeyState(v)&0x8000 for v in (0x10,0x11,0x12,0x5B,0x5C))
        return bool(pressed and not modified and hwnd and self.user32.GetForegroundWindow()==hwnd)

    def read(self,hwnd):
        if not hwnd or self.user32.GetForegroundWindow()!=hwnd: return 0
        if self.dll:
            for index in range(4):
                state=self.State()
                if self.dll.XInputGetState(index,ctypes.byref(state))==0:
                    lx=state.gamepad.lx
                    if abs(lx)>8000: return 1 if lx>0 else -1
        return int(bool(self.user32.GetAsyncKeyState(0x27)&0x8000))-int(bool(self.user32.GetAsyncKeyState(0x25)&0x8000))


class Runtime:
    def __init__(self,demo=False,config_path=None):
        self.config_path=Path(config_path) if config_path else LAB/'state'/'config.json'
        self.settings=validate(json.loads(self.config_path.read_text(encoding='utf-8'))) if self.config_path.exists() else defaults()
        self.demo=demo
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.changed=threading.Event()
        self.ocr_requested=threading.Event()
        self.auto_reader=None
        self.ocr_details=dict(status='等待选择窗口',name='',map_id='',hits=0)
        self.map_asset_status='尚未载入地图'
        self.geometry_loader=GeometryLoader(ROOT,LAB/'state'/'geometry_cache')
        self.geometry_load=None
        self.calibration_store=CalibrationStore(self.config_path.parent/'calibration')
        self.template_revision=0
        self.calibration_pending=None
        self.calibration_frozen=None
        self.calibration_capture_key=None
        self.generation=0
        self.prediction_only=False
        self.prediction_revision=0
        self.native_hotkey_notice=''
        self.recorder=FrameRecorder(LAB/'recordings')
        self.state=dict(status='等待选择捕获窗口',source='none',demo=demo)
        self.frame=None
        self.frame_seq=0
        self.jpeg=None
        self.jpeg_seq=-1
        self.jpeg_lock=threading.Lock()
        self.frame_times=deque(maxlen=90)
        self.history=deque(maxlen=600)
        self.thread=threading.Thread(target=self.run,name='PlayerLocalizationLab',daemon=True)
        self.hotkeys=NativeHotkeys(self._hotkey_target,self._handle_native_hotkey)
        self.resource_setup=ResourceSetup(ROOT)

    def start(self):
        if not self.demo:self.hotkeys.start()
        self.thread.start()

    def _hotkey_target(self):
        with self.lock:return self.settings['hwnd'],self.generation

    def _handle_native_hotkey(self,event):
        expected=(event['hwnd'],event['generation'])
        try:
            result=(self.toggle_recording({},expected=expected) if event['key']=='F7'
                    else self.toggle_prediction_test({},expected=expected))
            enabled=result['active'] if event['key']=='F7' else result['prediction_only']
            print(f"[{wall_time()}] [实验快捷键] {event['key']} {'开启' if enabled else '关闭'}",flush=True)
        except (ValueError,OSError) as exc:
            with self.lock:self.native_hotkey_notice=str(exc)
            print(f"[{wall_time()}] [实验快捷键] {event['key']} 未执行：{exc}",flush=True)
            raise

    def _check_hotkey_target(self,expected):
        # Caller holds Runtime.lock: a queued press cannot control a newly
        # selected window, and shutdown cannot start a new recording.
        if expected is not None and (self.stop.is_set() or expected!=(self.settings['hwnd'],self.generation)):
            raise ValueError('窗口/实验设置已变化或正在关闭，本次快捷键已忽略')

    def configure(self,values):
        if not isinstance(values,dict): raise ValueError('设置必须是对象')
        with self.lock:
            settings=validate({**self.settings,**values})
            if settings['hwnd'] and not any(w['hwnd']==settings['hwnd'] for w in windows()): raise ValueError('窗口已关闭或不属于当前会话')
            atomic_json(self.config_path,settings)
            self.settings=settings
            self.generation+=1
            if self.calibration_pending:
                self.calibration_pending['error']='设置已变化，请重新截图'
                self.calibration_pending['event'].set();self.calibration_pending=None
            self.calibration_frozen=None;self.calibration_capture_key=None
            self.state=dict(status='正在应用实验设置',source='none',demo=self.demo)
            self.ocr_details=dict(status='等待新窗口首帧',name='',map_id='',hits=0)
            self.frame=None
            self.changed.set()
        return settings

    def snapshot(self):
        with self.lock:
            hotkeys=self.hotkeys.snapshot()
            profile=ClientProfiles(ROOT).get(self.settings['profile'])
            return copy.deepcopy(dict(self.state,settings=self.settings,frame_seq=self.frame_seq,
                resources=dict(path=profile.get('data_root',''),format=profile['format'],
                               test=self.resource_setup.snapshot()),
                prediction_only=self.prediction_only,prediction_revision=self.prediction_revision,
                recording=self.recorder.snapshot(),
                native_hotkeys=hotkeys,
                recording_notice=self.native_hotkey_notice or self.state.get('recording_notice','') or
                    (hotkeys.get('input_permissions') or {}).get('warning',''),
                map_ocr=self.ocr_details,map_asset_status=self.map_asset_status,
                map_geometry_load=self.geometry_load,
                calibration=dict(available=True,template_revision=self.template_revision,
                    source='experiment' if (self.calibration_store.directory(self.settings['profile'])/'current.json').exists() else 'client',
                    can_calibrate=bool(not self.demo and self.calibration_capture_key and not self.recorder.snapshot().get('active')
                                       and not self.recorder.snapshot().get('draining'))),
                width=self.frame.shape[1] if self.frame is not None else 0,
                height=self.frame.shape[0] if self.frame is not None else 0))

    def toggle_prediction_test(self, data, *, expected=None):
        if data != {}:
            raise ValueError('测试开关不接受设置参数')
        with self.lock:
            self._check_hotkey_target(expected)
            self.native_hotkey_notice=''
            self.prediction_only = not self.prediction_only
            self.prediction_revision += 1
            self.recorder.event('prediction_test', dict(enabled=self.prediction_only,revision=self.prediction_revision))
            return dict(prediction_only=self.prediction_only, revision=self.prediction_revision)

    def resource_test(self,data):
        if not isinstance(data,dict) or set(data)!={'path'}:raise ValueError('仅接受资源目录')
        with self.lock:
            profile=ClientProfiles(ROOT).get(self.settings['profile']);map_id=self.settings['map_id']
        return self.resource_setup.start(data['path'],profile,map_id)

    def resource_apply(self,data):
        if not isinstance(data,dict) or set(data)!={'path','token'}:raise ValueError('需要目录与检测凭据')
        with self.lock:
            if self.recorder.snapshot().get('active') or self.recorder.snapshot().get('draining'):
                raise ValueError('请先停止并保存录制，再更改资源目录')
            profiles=ClientProfiles(ROOT);profile=profiles.get(self.settings['profile'])
            checked=self.resource_setup.checked(data['path'],data['token'],profile['id'])
            # Shared commit preserves client identity and publishes the name
            # index before selection. A new root never inherits old ROIs.
            target=profiles.resource_target(checked['path'],checked['format'],profile['id'])
            settings=copy.deepcopy(self.settings)
            if target['id']!=self.settings['profile']:
                scoped=self.config_path.parent/'client_settings'
                atomic_json(scoped/(self.settings['profile']+'.json'),self.settings)
                saved=scoped/(target['id']+'.json')
                settings=json.loads(saved.read_text(encoding='utf8')) if saved.exists() else defaults()
                settings.update(profile=target['id'],hwnd=self.settings['hwnd'])
                if not saved.exists():
                    settings.update(map_id='',minimap_roi=None,excluded_rois=[],minimap_scale=1.,world_screen_scale=1.,
                        base_speed=150. if target['format']=='split_wz' else 125.,yellow_algorithm='outlined' if target['format']=='split_wz' else 'legacy')
                # Validate values against the old, still registered profile;
                # the target profile is published only after settings save.
                settings=validate({**settings,'profile':self.settings['profile']})
                settings['profile']=target['id']
            previous_config=json.loads(self.config_path.read_text(encoding='utf8')) if self.config_path.exists() else None
            atomic_json(self.config_path,settings)
            try:
                committed=profiles.commit_resources(checked,profile['id'],index_writer=atomic_json)
                if committed['id']!=target['id']:raise ValueError('资源档案已变化，请重新检测')
            except Exception:
                if previous_config is not None:atomic_json(self.config_path,previous_config)
                else:self.config_path.unlink(missing_ok=True)
                raise
            self.settings=settings
            self.geometry_loader.close()
            self.geometry_loader=GeometryLoader(ROOT,LAB/'state'/'geometry_cache')
            # Resource selection is independent of a stale/closed capture HWND.
            # Rebuild directly; configure() validates that unrelated HWND.
            self.generation+=1
            if self.calibration_pending:
                self.calibration_pending['error']='资源目录已变化，请重新截图'
                self.calibration_pending['event'].set();self.calibration_pending=None
            self.calibration_frozen=None;self.calibration_capture_key=None
            self.state=dict(status='资源目录已应用，正在重建定位',source='none',demo=self.demo)
            self.ocr_details=dict(status='等待新资源首帧',name='',map_id='',hits=0)
            self.frame=None;self.changed.set()
            self.geometry_load=None;self.map_asset_status='资源已变化，等待新地图几何'
            self.resource_setup.mark_applied(data['token'])
        return dict(ok=True,path=checked['path'],profile=target['id'],message='资源目录已保存，实验端正在重建定位；运行中的主程需重启使用新目录')

    def template_assets(self,settings,paths):
        return self.calibration_store.assets(settings['profile'],paths['player_templates'])

    def new_locator(self,settings,paths,cache,previous=None):
        locator=PlayerLocator(self.template_assets(settings,paths),settings,cache)
        inherit=getattr(locator,'inherit_identity',None)
        if callable(inherit):inherit(previous)
        return locator

    def offer_calibration_frame(self,raw,profile,generation,hwnd,frame_at):
        with self.lock:
            if generation!=self.generation:return
            key=(profile,generation,hwnd,tuple(raw.shape[:2]))
            self.calibration_capture_key=key
            pending=self.calibration_pending
            if pending and pending['key']==key[:3]:
                pending.update(frame=raw.copy(),shape=key[3],at=time.monotonic(),frame_at=frame_at)
                self.calibration_frozen=pending;self.calibration_pending=None
                pending['event'].set()

    def freeze_calibration(self,data):
        if data!={}:raise ValueError('冻结截图不接受额外参数')
        with self.lock:
            if self.demo or not self.settings['hwnd'] or not self.calibration_capture_key:
                raise ValueError('请先选择有效游戏窗口并取得原始画面')
            recording=self.recorder.snapshot()
            if recording.get('active') or recording.get('draining'):raise ValueError('请先停止并保存录制，再标定模板')
            if self.calibration_pending:raise ValueError('正在取得原始截图，请稍候')
            if self.calibration_capture_key[3][0]*self.calibration_capture_key[3][1]>16000000:
                raise ValueError('原始画面过大，请降低窗口分辨率后标定')
            pending=dict(id=uuid.uuid4().hex,event=threading.Event(),
                key=(self.settings['profile'],self.generation,self.settings['hwnd']),
                template_revision=self.template_revision)
            self.calibration_pending=pending
        if not pending['event'].wait(3.):
            with self.lock:
                if self.calibration_pending is pending:self.calibration_pending=None
            raise ValueError('未取得新鲜原始截图，请确认窗口未最小化、捕获正常后重试')
        if pending.get('error'):raise ValueError(pending['error'])
        if 'frame' not in pending:raise ValueError('截图被取消，请重新截图')
        ok,encoded=cv2.imencode('.png',pending['frame'],[cv2.IMWRITE_PNG_COMPRESSION,1])
        if not ok:raise ValueError('截图编码失败')
        return dict(id=pending['id'],profile=pending['key'][0],width=pending['shape'][1],height=pending['shape'][0],
                    frame_at=pending['frame_at'],image='data:image/png;base64,'+base64.b64encode(encoded).decode('ascii'))

    def save_calibration(self,data):
        if not isinstance(data,dict) or data.get('kind') not in ('name','feature'):raise ValueError('标定请求格式无效')
        expected={'id','kind','rect'} if data['kind']=='name' else {'id','kind','whole','polygon','facing'}
        if set(data)!=expected:raise ValueError('标定请求包含未知或缺失字段')
        with self.lock:
            frozen=self.calibration_frozen
            if not frozen or data['id']!=frozen['id'] or time.monotonic()-frozen['at']>600:
                raise ValueError('原始截图已过期，请重新标定')
            key=(self.settings['profile'],self.generation,self.settings['hwnd'])
            if frozen['key']!=key or frozen['template_revision']!=self.template_revision:
                raise ValueError('客户端、窗口或模板已变化，请重新截图')
            if self.calibration_capture_key!=(*key,frozen['shape']):raise ValueError('窗口尺寸已变化，请重新截图')
            recording=self.recorder.snapshot()
            if recording.get('active') or recording.get('draining'):raise ValueError('请先停止并保存录制，再保存模板')
            paths=ClientProfiles(ROOT).paths(self.settings['profile'])
            rule='height' if ClientProfiles(ROOT).get(self.settings['profile']).get('format')=='split_wz' else 'native'
            saved=self.calibration_store.save(self.settings['profile'],paths['player_templates'],frozen['frame'],data,scale_rule=rule)
            self.template_revision+=1;self.calibration_frozen=None
            self.recorder.event('calibration',dict(kind=data['kind'],version=saved['version'],template_revision=self.template_revision))
            return dict(saved,message='实验模板已保存并自动重载；主程模板与算法勾选不变')

    def assign_template_source(self,data):
        if not isinstance(data,dict) or set(data)!={'group','client_size'}:
            raise ValueError('请指定模板组和原始客户区宽高')
        with self.lock:
            recording=self.recorder.snapshot()
            if recording.get('active') or recording.get('draining'):raise ValueError('请先停止并保存录制')
            profile=self.settings['profile'];paths=ClientProfiles(ROOT).paths(profile)
            rule='height' if ClientProfiles(ROOT).get(profile).get('format')=='split_wz' else 'native'
            saved=self.calibration_store.assign_source(profile,paths['player_templates'],data['client_size'],data['group'],scale_rule=rule)
            self.template_revision+=1;self.calibration_frozen=None
            return dict(saved,message='来源尺寸已补录并自动重载；原图不变，只影响实验端')

    def toggle_recording(self, data, *, expected=None):
        if data != {}: raise ValueError('录制开关不接受设置参数')
        with self.lock:
            self._check_hotkey_target(expected)
            self.native_hotkey_notice=''
            # Stopping never depends on the current window or readable assets.
            if self.recorder.snapshot()['active']:
                return self.recorder.toggle({})
            if self.demo or not self.settings['hwnd']: raise ValueError('请先选择真实捕获窗口；演示模式不录制')
            self.state.pop('recording_notice',None)
            paths=ClientProfiles(ROOT).paths(self.settings['profile'])
            artifacts={f'templates/{p.name}':str(p) for p in self.template_assets(self.settings,paths).glob('player*')
                if p.is_file() and p.suffix in ('.png','.json')}
            for folder,names in ((LAB,('server.py','native_hotkeys.py','resource_setup.py','locator.py','geometry.py','geometry_loader.py','calibration.py','performance.py','auto_map.py','recording.py')),
                (ROOT/'src'/'core',('resource_setup.py','client_profiles.py')),
                (ROOT/'src'/'vision',('player_localizer.py','player_camera_prior.py','player_location_guard.py','minimap_canvas.py','combat_player_position.py','map_title_review.py',
                    'player_localization_core.py','player_name_identity.py','player_name_diagnostics.py','feature_identity.py','template_resolution.py','world_filter.py','tracker.py'))):
                for name in names:
                    p=folder/name
                    if p.is_file(): artifacts[f'code/{name}']=str(p)
            cache=paths['topology_cache']/(self.settings['map_id']+'_merged.json')
            if self.geometry_load and not self.geometry_load.get('error') and self.geometry_load.get('path'):
                loaded_key=self.geometry_load.get('key')
                if loaded_key==(self.settings['profile'],self.settings['map_id'],self.generation):
                    cache=Path(self.geometry_load['path'])
            if self.settings['map_id'] and cache.is_file(): artifacts['geometry/'+cache.name]=str(cache)
            return self.recorder.toggle(dict(settings=copy.deepcopy(self.settings),
                recording_mode=self.settings['recording_mode'],
                player_config=load_player_config(self.settings['profile']),_artifact_sources=artifacts,
                prediction_only=self.prediction_only, prediction_revision=self.prediction_revision,
                implementation='src.vision.player_localizer.PlayerLocalizer'))

    def open_recording_folder(self,data):
        if data!={}: raise ValueError('打开保存位置不接受路径参数')
        root=self.recorder.root.resolve()
        saved=self.recorder.snapshot().get('path')
        target=Path(saved).resolve() if saved else root
        if not target.is_relative_to(root): raise ValueError('保存位置不在实验录制目录内')
        if target==root: root.mkdir(parents=True,exist_ok=True)
        if not target.is_dir(): raise ValueError('保存文件夹不存在，可能已被移动或删除')
        os.startfile(str(target),'open')
        return dict(ok=True,path=str(target),session='experiment')

    def request_ocr(self):
        with self.lock:
            if self.demo or not self.settings['hwnd']: raise ValueError('请先选择真实捕获窗口并应用设置')
            self.ocr_requested.set()
        return {'ok':True}

    def preview(self):
        with self.jpeg_lock:
            with self.lock: seq,frame=self.frame_seq,self.frame
            if frame is None: return None
            if seq!=self.jpeg_seq:
                started=time.perf_counter_ns()
                ok,encoded=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])
                if not ok: return None
                self.jpeg=encoded.tobytes(); self.jpeg_seq=seq
                with self.lock: self.state['jpeg_ms']=(time.perf_counter_ns()-started)/1e6
            return self.jpeg

    def run(self):
        capture=None
        generation=-1
        seq=-1
        direction=None
        locator=None
        reader=None
        effective_map_id=''
        geometry_suspended=False
        geometry_pending=None
        template_revision=-1
        last_error=''
        prediction_revision=-1
        recording_ticket=None
        try:
            if not self.demo: direction=ReadOnlyDirection()
            while not self.stop.is_set():
                started=time.perf_counter()
                with self.lock:
                    settings=copy.deepcopy(self.settings); requested=self.generation
                    requested_templates=self.template_revision
                    if generation!=requested: self.changed.clear()
                if generation!=requested:
                    if reader: reader.close(); reader=None
                    if capture: capture.release(); capture=None
                    previous_locator=locator
                    generation=requested; seq=-1; locator=None
                    self.geometry_load=None
                    paths=ClientProfiles(ROOT).paths(settings['profile'])
                    effective_map_id='' if settings['auto_map'] else settings['map_id']
                    cache=paths['topology_cache']/(effective_map_id+'_merged.json') if effective_map_id else None
                    geometry_pending=None
                    try:
                        locator=self.new_locator(settings,paths,cache if cache and cache.exists() else None,previous_locator)
                    except (ValueError,KeyError,OSError,TypeError):
                        locator=self.new_locator(settings,paths,None,previous_locator)
                    template_revision=requested_templates
                    if effective_map_id and locator.geometry is None:
                        geometry_pending=effective_map_id
                        self.geometry_loader.request(settings['profile'],effective_map_id,generation)
                    geometry_suspended=settings['auto_map']
                    self.map_asset_status=('等待 OCR 确认地图' if settings['auto_map'] else
                        '缺少可用缓存，后台读取当前客户端 WZ' if geometry_pending else
                        '地图缓存已载入' if cache else '仅视觉匹配')
                    if settings['hwnd'] and not self.demo:
                        from src.core.window import WindowManager
                        from src.vision.capture import ScreenCapture
                        window=WindowManager(); window.hwnd=settings['hwnd']
                        # A manual experiment selection must NEVER silently
                        # fall back to an unrelated automatically found window.
                        window.find_game_window=lambda: None
                        if window.is_valid():
                            capture=ScreenCapture(window,max_fps=settings['capture_hz'])
                            reader=AutoMapReader(paths['local_maps'],settings['auto_map'])
                            self.auto_reader=reader
                    if self.demo: self.ocr_details=dict(status='演示不运行 OCR',name='',map_id='',hits=0)
                    self.frame_times.clear()
                with self.lock:
                    prediction_only=self.prediction_only
                    requested_prediction=self.prediction_revision
                if requested_prediction != prediction_revision:
                    prediction_revision=requested_prediction
                    self.frame_times.clear()
                if requested_templates!=template_revision and locator is not None:
                    locator=self.new_locator(settings,paths,getattr(locator,'cache_path',None),locator)
                    template_revision=requested_templates;self.frame_times.clear()
                if self.demo:
                    frame=np.full((630,1120,3),(30,26,21),np.uint8)
                    for y in range(70,620,55): cv2.line(frame,(20,y),(1100,y),(60,55,45),1)
                    x=560+round(220*math.sin(started*.5))
                    cv2.rectangle(frame,(x-25,280),(x+25,365),(0,220,255),2)
                    cv2.rectangle(frame,(x-140,200),(x+140,420),(255,200,40),2)
                    cv2.putText(frame,'DEMO - UI PREVIEW ONLY',(35,52),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,220,255),2)
                    cv2.putText(frame,'REAL MATCH: YELLOW / CAMERA SEARCH: CYAN',(35,590),cv2.FONT_HERSHEY_SIMPLEX,.55,(210,220,230),1)
                    packet=dict(status='演示画面 · 不连接游戏，不代表识别结果',source='demo',demo=True,feet=(x,365),
                        prior=dict(camera_world=(0,0),screen=(x,365),sigma=(12,16),anchored=True,estimated=False,flow_quality=1.),
                        timings_ms={},timings_summary={})
                    packet['camera_marker_status']=draw_predicted_feet(frame,packet['prior'])
                    seq+=1
                elif capture:
                    if not window.is_valid():
                        with self.lock:
                            if generation==self.generation:
                                self.frame=None
                                self.state=dict(source='none',demo=False,
                                    status='所选窗口已关闭或不可见；请刷新窗口列表、重新选择并应用设置')
                        self.stop.wait(.2);continue
                    grab_at=time.perf_counter_ns()
                    raw=capture.capture_frame(copy=False,include_overlay=False)
                    metadata=capture.frame_metadata(raw) if raw is not None else None
                    if raw is None or metadata is None or metadata[0]==seq:
                        # Do not leave a blank preview with no explanation.
                        with self.lock:
                            if generation==self.generation and self.frame is None:
                                self.state=dict(source='none',demo=False,
                                    status='等待捕获首帧；若窗口已关闭或重建，请刷新窗口列表并重新选择',
                                    capture_backend=capture.backend,
                                    capture_error=getattr(capture,'last_capture_error',''))
                        self.stop.wait(.005); continue
                    seq,frame_at=metadata
                    self.offer_calibration_frame(raw,settings['profile'],generation,settings['hwnd'],frame_at)
                    grab_ms=(time.perf_counter_ns()-grab_at)/1e6
                    recording_ticket=self.recorder.begin(raw, dict(capture_seq=int(seq),
                        capture_monotonic_ns=round(frame_at*1e9), received_monotonic_ns=time.perf_counter_ns(),
                        received_utc=wall_time(),generation=generation))
                    if self.ocr_requested.is_set():
                        self.ocr_requested.clear(); reader.request()
                    recognized=reader.observe(raw,frame_at)
                    if reader.candidate and reader.candidate!=effective_map_id and reader.hits<2:
                        reader.uncertain=True
                    # Never combine old-map geometry/anchors with a changed title.
                    if reader.uncertain and not geometry_suspended:
                        locator=self.new_locator(settings,paths,None,locator)
                        geometry_suspended=True
                        geometry_pending=None
                        self.map_asset_status='标题变化，世界坐标暂停；名牌匹配继续'
                    if recognized and (recognized!=effective_map_id or geometry_suspended):
                        cache=paths['topology_cache']/(recognized+'_merged.json')
                        with self.lock:
                            if generation==self.generation:
                                settings=dict(self.settings,map_id=recognized)
                                atomic_json(self.config_path,settings)
                                self.settings=settings
                        try:
                            locator=self.new_locator(settings,paths,cache if cache.exists() else None,locator)
                            self.map_asset_status='地图缓存已载入' if locator.geometry is not None else '缺少可用缓存，后台读取当前客户端 WZ'
                        except (ValueError,KeyError,OSError,TypeError) as exc:
                            locator=self.new_locator(settings,paths,None,locator)
                            self.map_asset_status='缓存不可用，后台读取当前客户端 WZ：'+str(exc)
                        effective_map_id=recognized; geometry_suspended=False
                        geometry_pending=recognized if locator.geometry is None else None
                    if geometry_pending and not geometry_suspended:
                        self.geometry_loader.request(settings['profile'],geometry_pending,generation)
                        loaded=self.geometry_loader.poll(settings['profile'],geometry_pending,generation)
                        if loaded and loaded['key']==(settings['profile'],str(int(geometry_pending)),generation):
                            self.geometry_load=loaded
                            if loaded['error']:
                                self.map_asset_status='地图几何读取失败（15–60秒退避重试），预览继续：'+loaded['error']
                            else:
                                try:
                                    locator=self.new_locator(settings,paths,loaded['path'],locator)
                                    geometry_pending=None
                                    self.map_asset_status=('当前客户端 WZ 几何已载入' if loaded['source']=='local_wz' else '独立几何缓存已载入')
                                except (ValueError,KeyError,OSError,TypeError) as exc:
                                    self.geometry_loader.reject(settings['profile'],geometry_pending,generation,str(exc))
                                    self.map_asset_status='地图几何应用失败，预览继续：'+str(exc)
                    with self.lock:
                        if generation==self.generation: self.ocr_details=copy.deepcopy(reader.details)
                    locator.set_prediction_test(prediction_only)
                    input_direction=direction.read(settings['hwnd'])
                    process_started_ns=time.perf_counter_ns()
                    frame,packet=locator.process(raw,frame_at,input_direction)
                    packet.update(input_direction=input_direction,process_started_ns=process_started_ns,
                        process_finished_ns=time.perf_counter_ns(),capture_seq=int(seq),capture_frame_at=frame_at)
                    packet.setdefault('runtime_timings_ms', {})['capture_read'] = grab_ms
                    if recording_ticket:
                        packet['runtime_timings_ms']['recording_copy']=recording_ticket['copy_ms']
                    black=bool(raw.size and int(raw[::16,::16,:3].max())<=2)
                    packet.update(capture_fps=capture.fps,capture_backend=capture.backend,
                        capture_black=black,
                        frame_age_ms=(time.perf_counter()-frame_at)*1000,capture_read_ms=grab_ms,
                        status='正在只读定位' if packet['yellow'] else '未检测到黄点：检查小地图框、算法或地图 ID',demo=False)
                    packet['map_geometry_load']=copy.deepcopy(self.geometry_load)
                    if packet['yellow'] and packet.get('world') is None and (geometry_pending or geometry_suspended):
                        packet['status']='黄点已检测，世界坐标等待地图几何：'+self.map_asset_status
                    if black:
                        packet['status']='捕获返回全黑画面（'+capture.backend+'）；请确认目标有效且未最小化，刷新列表后重新选择'
                else:
                    status=('所选窗口已失效或不可见；请刷新窗口列表、重新选择并应用设置'
                        if settings['hwnd'] else '请选择 game 会话内的游戏窗口，再应用设置')
                    with self.lock: self.state=dict(status=status,source='none',demo=False)
                    self.changed.wait(.2); self.changed.clear(); continue
                now=time.perf_counter()
                packet['visual_matching_suppressed']=bool(prediction_only or packet.get('visual_matching_suppressed'))
                packet['prediction_revision']=prediction_revision
                packet['template_revision']=template_revision
                self.frame_times.append(now)
                actual_hz=(len(self.frame_times)-1)/(now-self.frame_times[0]) if len(self.frame_times)>1 else 0.
                with self.lock:
                    if generation==self.generation and prediction_revision==self.prediction_revision and template_revision==self.template_revision:
                        self.frame=frame; self.frame_seq+=1
                        self.state=dict(packet,actual_hz=actual_hz)
                        history_sample=dict(at=time.time(),source=packet['source'],world=packet.get('world'),
                            feature_identity=copy.deepcopy(packet.get('feature_identity')),observed=packet.get('observed'),
                            feature_identity_policy=settings['feature_identity_policy'],capture_seq=packet.get('capture_seq'),
                            feet=packet.get('feet'),prior=packet.get('prior'),timings_ms=packet.get('timings_ms'),
                            background_flow_executed=packet.get('background_flow_executed'),
                            flow_resize_mode=packet.get('flow_resize_mode'),flow_resize_method=packet.get('flow_resize_method'),
                            visual_matching_suppressed=packet['visual_matching_suppressed'],prediction_revision=prediction_revision,
                            kalman=packet.get('kalman'),rescue=packet.get('rescue'),
                            runtime_timings_ms=copy.deepcopy(packet.get('runtime_timings_ms', {})),
                            map_id=effective_map_id,map_ocr=copy.deepcopy(self.ocr_details))
                        self.history.append(history_sample)
                        published_seq=self.frame_seq
                    else:
                        if recording_ticket:
                            recording_ticket['session'].finish(recording_ticket,dict(packet=copy.deepcopy(packet),
                                published=False,reason='设置或 F8 模式在处理期间变化，本帧不发布',
                                settings=copy.deepcopy(settings),map_id=effective_map_id,
                                map_ocr=copy.deepcopy(self.ocr_details)))
                            recording_ticket=None
                        continue
                wait_seconds=max(0.,1/settings['player_hz']-(time.perf_counter()-started))
                wait_started=time.perf_counter_ns()
                self.stop.wait(wait_seconds)
                wait_metrics=dict(rate_wait_requested=wait_seconds*1000,
                    rate_wait_actual=(time.perf_counter_ns()-wait_started)/1e6)
                with self.lock:
                    if generation==self.generation and published_seq==self.frame_seq:
                        self.state.setdefault('runtime_timings_ms', {}).update(wait_metrics)
                        history_sample['runtime_timings_ms'].update(wait_metrics)
                if recording_ticket:
                    recording_packet=dict(packet)
                    recording_packet['runtime_timings_ms']=dict(packet.get('runtime_timings_ms',{}),**wait_metrics)
                    recording_ticket['session'].finish(recording_ticket,dict(packet=recording_packet,
                        actual_hz=actual_hz,published=True,published_seq=published_seq,settings=copy.deepcopy(settings),
                        map_id=effective_map_id,map_ocr=copy.deepcopy(self.ocr_details),
                        map_asset_status=self.map_asset_status,completed_monotonic_ns=time.perf_counter_ns()))
                    recording_ticket=None
        except Exception as exc:
            import traceback
            last_error=f'{type(exc).__name__}: {exc}'
            traceback.print_exc()
            with self.lock: self.state=dict(status=last_error,source='error',demo=self.demo)
        finally:
            if recording_ticket:
                recording_ticket['session'].finish(recording_ticket,error=last_error or '处理提前结束')
            if reader: reader.close()
            self.auto_reader=None
            if capture: capture.release()
        if last_error and not self.stop.is_set():
            # Wait for corrected settings; no recursive loop or hot error retry.
            while not self.stop.is_set():
                if self.changed.wait(.2):
                    self.thread=threading.Thread(target=self.run,name='PlayerLocalizationLab',daemon=True)
                    self.thread.start(); return

    def close(self):
        self.resource_setup.close()
        self.stop.set(); self.changed.set()
        self.hotkeys.close()
        with self.lock:
            if self.calibration_pending:
                self.calibration_pending['error']='实验端已关闭'
                self.calibration_pending['event'].set();self.calibration_pending=None
            self.calibration_frozen=None
        self.geometry_loader.close()
        if self.thread.is_alive(): self.thread.join(timeout=4.)
        # A frame in progress owns a recording lease: let it finish before drain.
        if self.thread.is_alive(): self.thread.join()
        self.recorder.close()


def make_server(runtime,port=8777):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass

        def safe_request(self):
            hosts=(f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
            if self.headers.get('Host','') not in hosts:
                self.send_error(403); return False
            origin=self.headers.get('Origin')
            if origin and origin not in tuple('http://'+host for host in hosts):
                self.send_error(403); return False
            if self.headers.get('Sec-Fetch-Site')=='cross-site': self.send_error(403); return False
            return True

        def send(self,data,kind='application/json; charset=utf-8',code=200):
            if not isinstance(data,bytes): data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(code); self.send_header('Content-Type',kind)
            self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(len(data))); self.end_headers()
            try: self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError): pass

        def do_GET(self):
            if not self.safe_request(): return
            path=urlsplit(self.path).path
            if path=='/api/state': self.send(runtime.snapshot())
            elif path=='/api/frame':
                jpeg=runtime.preview()
                self.send(jpeg,'image/jpeg') if jpeg else self.send({'error':'尚无画面'},code=404)
            elif path=='/api/windows': self.send(windows())
            elif path=='/api/catalog':
                profiles=ClientProfiles(ROOT)
                settings=runtime.snapshot()['settings']
                maps=sorted(p.stem.removesuffix('_merged') for p in profiles.paths(settings['profile'])['topology_cache'].glob('*_merged.json'))
                self.send(dict(maps=maps))
            elif path=='/api/report':
                with runtime.lock: history=copy.deepcopy(list(runtime.history))
                self.send(dict(snapshot=runtime.snapshot(),history=history))
            elif path in ('/','/app.js','/resources.js','/calibration.js','/onboarding.js','/style.css'):
                name={'/':'index.html','/app.js':'app.js','/resources.js':'resources.js','/calibration.js':'calibration.js','/onboarding.js':'onboarding.js','/style.css':'style.css'}[path]
                kind='text/html; charset=utf-8' if path=='/' else 'text/css; charset=utf-8' if path=='/style.css' else 'text/javascript; charset=utf-8'
                self.send((STATIC/name).read_bytes(),kind)
            else: self.send_error(404)

        def do_POST(self):
            if not self.safe_request(): return
            try:
                if self.headers.get('Content-Type','').split(';')[0]!='application/json': raise ValueError('需要 JSON 请求')
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=16384: raise ValueError('请求过大或为空')
                data=json.loads(self.rfile.read(size),parse_constant=lambda _: (_ for _ in ()).throw(ValueError('禁止非有限数字')))
                path=urlsplit(self.path).path
                if path=='/api/settings': self.send(runtime.configure(data))
                elif path=='/api/ocr': self.send(runtime.request_ocr())
                elif path=='/api/prediction-test': self.send(runtime.toggle_prediction_test(data))
                elif path=='/api/recording': self.send(runtime.toggle_recording(data))
                elif path=='/api/recording-folder': self.send(runtime.open_recording_folder(data))
                elif path=='/api/resources/browse':
                    if not isinstance(data,dict) or set(data)!={'path'}:raise ValueError('仅接受目录')
                    self.send(browse(data['path']))
                elif path=='/api/resources/test':self.send(runtime.resource_test(data))
                elif path=='/api/resources/apply':self.send(runtime.resource_apply(data))
                elif path=='/api/calibration/freeze':self.send(runtime.freeze_calibration(data))
                elif path=='/api/calibration/save':self.send(runtime.save_calibration(data))
                elif path=='/api/calibration/source':self.send(runtime.assign_template_source(data))
                elif path=='/api/reset': self.send(runtime.configure({}))
                elif path=='/api/shutdown':
                    self.send({'ok':True})
                    def close():
                        runtime.close(); self.server.shutdown()
                    threading.Thread(target=close,daemon=True).start()
                else: self.send_error(404)
            except (ValueError,TypeError,OSError) as exc: self.send({'error':str(exc)},code=400)
    class LocalServer(ThreadingHTTPServer):
        allow_reuse_address=False

        def server_bind(self):
            if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
                self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            super().server_bind()

    server=LocalServer(('127.0.0.1',port),Handler)
    server.daemon_threads=True
    return server


def main():
    parser=argparse.ArgumentParser(description='只读人物定位网页实验端')
    parser.add_argument('--port',type=int,default=8777)
    parser.add_argument('--demo',action='store_true',help='只演示网页，不捕获任何窗口')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    runtime=Runtime(args.demo)
    try:
        server=make_server(runtime,args.port)
    except OSError as exc:
        runtime.close()
        print(f'实验端端口 {args.port} 无法绑定：{exc}\n'
            '若已有旧实验端运行，请先在旧网页点击“关闭实验端”，再重新运行 start.cmd；不能用第二次启动替代重启。',flush=True)
        raise SystemExit(1)
    runtime.start()
    print(f'人物定位实验端：http://127.0.0.1:{server.server_port} （只读，无桌面 GUI）',flush=True)
    try: server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt: pass
    finally: runtime.close(); server.server_close()


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
