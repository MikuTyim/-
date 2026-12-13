"""Shared explicit resource selection and bounded read-only WZ validation."""
import argparse
import contextlib
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid


def directory(path):
    if not isinstance(path,str) or not path.strip():raise ValueError('请选择资源目录')
    result=Path(path.strip())
    if not result.is_absolute() or not result.is_dir():raise ValueError('目录必须是存在的绝对路径')
    return result.resolve()


def browse(path):
    if path=='':
        drives=os.listdrives() if hasattr(os,'listdrives') else ['/']
        return dict(path='',parent=None,directories=[dict(name=d,path=d) for d in drives],truncated=False)
    root=directory(path);items=[]
    with os.scandir(root) as entries:
        for entry in entries:
            try:
                if entry.is_dir():items.append(dict(name=entry.name,path=str(root/entry.name)))
            except OSError:continue
            if len(items)>256:break
    return dict(path=str(root),parent=str(root.parent) if root.parent!=root else '',
                directories=sorted(items[:256],key=lambda item:item['name'].casefold()),truncated=len(items)>256)


def fingerprint(paths):
    return [[str(Path(p).resolve()),Path(p).stat().st_size,Path(p).stat().st_mtime_ns] for p in sorted(set(paths))]


def detect_format(root):
    root=directory(str(root))
    split=any((root/'String').glob('*_[0-9]*.wz'))
    img=(root/'String'/'Map.img').is_file()
    if split and img:raise ValueError('目录同时包含两种资源格式，请选择单一客户端的资源根目录')
    if split:return 'split_wz'
    if img:return 'img'
    raise ValueError('未发现 String 分卷 WZ 或 String/Map.img，请选择包含 Map、String、Mob 的资源根目录')


def inspect_resources(root,fmt,map_id,parser_root):
    root=directory(str(root));checks=[];files=[]
    for part in ('Map','String','Mob'):
        if not (root/part).is_dir():raise ValueError(f'缺少 {part} 目录，请选择同时包含 Map、String、Mob 的资源根目录，不是单独 Map 文件夹')
    if fmt=='auto':fmt=detect_format(root)
    # Directory mtimes also invalidate a successful probe when files are added
    # or replaced; the per-file checks below detect in-place changes.
    files.extend(str(root/p) for p in ('Map','String','Mob'))
    if fmt=='split_wz':
        from src.vision.split_wz_reader import SplitWzReader
        for relative in ('String','Mob/_Canvas'):
            archives=sorted((root/relative).glob('*_[0-9]*.wz'))
            if not archives:raise ValueError(f'缺少 {relative} 分卷 WZ 文件')
            files.extend(str(p) for p in archives)
        reader=SplitWzReader(root,parser_root)
        names=reader.map_names();mobs=reader.mob_names()
    elif fmt=='img':
        from src.vision.wz_map_reader import WzMapReader
        reader=WzMapReader(str(root/'Map'),parser_root=str(parser_root))
        names_path=root/'String'/'Map.img'
        if not names_path.is_file():raise ValueError('缺少 String/Map.img')
        key,image,_=reader._load_backend()
        parsed=image.from_bytes(names_path.read_bytes(),key=key(bytes.fromhex('4D23C72B')),name='Map.img')
        names=[]
        for group in parsed.parse().children():
            for node in group.children():
                title=node.child('mapName');street=node.child('streetName')
                if node.name.isdigit() and title is not None:
                    names.append(dict(map_id=int(node.name),name_en=str(title.value),name_cn='',
                                      street=str(street.value) if street else '',ocr_aliases=[],mob_ids=[]))
        if getattr(parsed,'truncated',False):raise ValueError('String/Map.img 解析不完整')
        mobs=[];files.append(str(names_path))
        if not any((root/'Mob').glob('*.img')):raise ValueError('Mob 目录没有可用 IMG 文件')
    else:raise ValueError('未知资源格式')
    if not names:raise ValueError('地图名称表为空或无法解析')
    if fmt=='split_wz' and not mobs:raise ValueError('怪物名称表为空或无法解析')
    checks.append(f'地图名称：成功解析 {len(names)} 项')
    if fmt=='split_wz':
        decoded=None
        for mob in mobs[:8]:
            try:
                frames=reader.mob_frames(mob['id'])
                if frames and min(frames[0][2].size)>0:decoded=mob['id'];break
            except Exception:continue
        if decoded is None:raise ValueError('怪物名称可读，但采样怪物 Canvas 无法解码')
        checks.append(f'怪物名称 {len(mobs)} 项；采样怪物 {decoded} Canvas 已解码')
    else:
        from types import SimpleNamespace
        from src.vision.asset_downloader import AssetDownloader
        from src.vision.monster_resource_verifier import local_monster_frame_provider
        local=SimpleNamespace(parser_root=str(parser_root),wz_iv=bytes.fromhex('4D23C72B'),
            _local_mob_path=lambda ident:str(root/'Mob'/f'{ident:07d}.img'),
            _resolve_local_uol=AssetDownloader._resolve_local_uol)
        provider=local_monster_frame_provider(local);decoded=None
        for path in sorted((root/'Mob').glob('*.img'))[:8]:
            if not path.stem.isdigit():continue
            try:
                frames=provider(int(path.stem))
                if frames and min(frames[0].image.size)>0:decoded=path;break
            except Exception:continue
        if decoded is None:raise ValueError('怪物 IMG 目录存在，但采样 Canvas 无法解码')
        files.append(str(decoded))
        checks.append(f'怪物 IMG：采样 {decoded.stem} Canvas 已解码')
    # Prefer the current map; if no map selected, test up to eight name entries.
    requested=int(map_id) if str(map_id).isdigit() else None
    candidates=list(dict.fromkeys(([requested] if requested is not None else [])+[row['map_id'] for row in names[:8]]))
    error='';payload=None
    for mid in candidates:
        try:
            payload=reader.load_map(mid)
            mini=payload.get('miniMap') or {}
            if not mini.get('canvas') or min(mini.get('canvasWidth',0),mini.get('canvasHeight',0))<=0:
                raise ValueError('地图没有可解码小地图 Canvas')
            import base64,io
            from PIL import Image
            with Image.open(io.BytesIO(base64.b64decode(mini['canvas'],validate=True))) as canvas:canvas.load();size=canvas.size
            break
        except Exception as exc:payload=None;error=f'{type(exc).__name__}: {exc}'
    if payload is None:raise ValueError('地图 / 小地图 Canvas 实读失败：'+error)
    if requested is not None and requested!=mid:checks.append('原当前地图不可用，已使用本目录的其他地图完成采样检测')
    checks.append(f'地图 {mid}：数据读取成功；Canvas {size[0]}×{size[1]} 已解码')
    source=reader.source_signature(mid)
    if isinstance(source,dict):files.extend(p for p in source if Path(p).is_file())
    elif payload.get('_source_path'):files.append(payload['_source_path'])
    return dict(path=str(root),format=fmt,checks=checks,map_id=mid,canvas_size=list(size),
                fingerprint=fingerprint(files),names=names)


def isolated_probe(root,fmt,map_id,project_root):
    # No raw WZ files copied/uploaded, no imports into capture/vision threads.
    result=subprocess.run([sys.executable,'-m','src.core.resource_setup','--probe'],
        input=json.dumps(dict(root=root,format=fmt,map_id=map_id,parser_root=str(Path(project_root)/'wz_python_tool'))),
        text=True,encoding='utf8',capture_output=True,cwd=str(project_root),timeout=15,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise ValueError((result.stderr or '资源检测进程失败')[-1500:])
    data=json.loads(result.stdout)
    if data.get('error'):raise ValueError(data['error'])
    return data


class ResourceSetup:
    def __init__(self,project_root,probe=isolated_probe):
        self.root=Path(project_root);self.probe=probe;self.lock=threading.Lock()
        self.state=dict(busy=False,ok=False,path='',message='尚未检测',checks=[],token='')
        self.verified=None;self.closed=False

    def snapshot(self):
        with self.lock:return copy.deepcopy(self.state)

    def start(self,path,profile,map_id):
        root=str(directory(path))
        with self.lock:
            if self.closed:raise ValueError('程序正在关闭')
            if self.state['busy']:raise ValueError('资源检测正在进行，请稍候')
            self.verified=None
            self.state=dict(busy=True,ok=False,path=root,message='正在独立进程中实读地图名称与 Canvas（最多15秒）',checks=[],token='')
        def run():
            started=time.perf_counter()
            try:
                result=self.probe(root,'auto',map_id,self.root)
                result.update(profile_id=profile['id'])
                state=dict(busy=False,ok=True,path=root,message='资源可用，可以保存并应用',
                           format=result['format'],checks=result['checks'],token=uuid.uuid4().hex,elapsed_ms=(time.perf_counter()-started)*1000)
            except Exception as exc:
                result=None
                state=dict(busy=False,ok=False,path=root,message=f'检测失败：{exc}',checks=[],token='',elapsed_ms=(time.perf_counter()-started)*1000)
            with self.lock:
                if not self.closed:self.state=state;self.verified=result
        threading.Thread(target=run,name='LabResourceProbe',daemon=True).start()
        return self.snapshot()

    def checked(self,path,token,profile_id):
        root=str(directory(path))
        with self.lock:
            if self.closed or self.state['busy'] or not self.state['ok'] or not self.verified:
                raise ValueError('请先完成快速检测')
            if root!=self.state['path'] or token!=self.state['token'] or profile_id!=self.verified['profile_id']:
                raise ValueError('目录或客户端档案已变化，请重新检测')
            result=copy.deepcopy(self.verified)
        if fingerprint([row[0] for row in result['fingerprint']])!=result['fingerprint']:
            raise ValueError('检测后资源文件已变化，请重新检测')
        return result

    def close(self):
        with self.lock:self.closed=True

    def mark_applied(self,token):
        with self.lock:
            if token==self.state['token']:
                self.state['applied']=True
                self.state['message']='资源目录已保存；主程若仍使用原资源，请安全重启'


def probe_main():
    parser=argparse.ArgumentParser();parser.add_argument('--probe',action='store_true');args=parser.parse_args()
    if args.probe:
        try:
            data=json.load(sys.stdin)
            with contextlib.redirect_stdout(sys.stderr):result=inspect_resources(data['root'],data['format'],data['map_id'],data['parser_root'])
        except Exception as exc:result=dict(error=f'{type(exc).__name__}: {exc}')
        print(json.dumps(result,ensure_ascii=True))


if __name__=='__main__':probe_main()
