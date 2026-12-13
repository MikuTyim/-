"""One background, client-scoped geometry load. No GUI, routes or game input."""
import json
from pathlib import Path
import threading
import time

from src.core.client_profiles import ClientProfiles, atomic_json
from player_localization_lab.geometry import MinimapGeometry


class GeometryLoader:
    VERSION=1

    def __init__(self,project_root,cache_root,clock=time.perf_counter):
        self.root=Path(project_root).resolve()
        self.cache_root=Path(cache_root).resolve()
        self.clock=clock
        self.lock=threading.Lock()
        self.busy=False
        self.closed=False
        self.result=None
        self.failures={}
        self.readers={}

    def _reader(self,profile):
        if not profile.get('data_root'):
            raise ValueError('尚未设置资源目录，请手动选择并快速检测')
        identity=(profile['id'],profile['format'],str(Path(profile['data_root']).resolve()))
        if identity not in self.readers:
            parser=self.root/'wz_python_tool'
            if profile['format']=='split_wz':
                from src.vision.split_wz_reader import SplitWzReader
                reader=SplitWzReader(profile['data_root'],parser)
            else:
                from src.vision.wz_map_reader import WzMapReader
                reader=WzMapReader(str(Path(profile['data_root'])/'Map'),parser_root=str(parser))
            self.readers[identity]=reader
        return self.readers[identity],identity

    def _load(self,profile_id,map_id):
        profiles=ClientProfiles(self.root)
        profile=profiles.get(profile_id)
        reader,identity=self._reader(profile)
        signature=reader.source_signature(int(map_id))
        target=self.cache_root/profile_id/(str(int(map_id))+'.json')
        try:
            data=json.loads(target.read_text(encoding='utf-8'))
            if (isinstance(data,dict) and data.get('geometry_cache_version')==self.VERSION and data.get('client_identity')==list(identity)
                    and data.get('source_signature')==signature and int(data['map_id'])==int(map_id)):
                MinimapGeometry(target,1.)
                return target,'geometry_cache'
        except (OSError,ValueError,KeyError,TypeError):pass
        payload=reader.load_map(int(map_id))
        if int(payload.get('id',-1))!=int(map_id):raise ValueError('WZ 返回的地图 ID 不一致')
        data=dict(geometry_cache_version=self.VERSION,client_identity=list(identity),source_signature=signature,
                  map_id=int(map_id),minimap_meta=payload.get('miniMap') or {},vr_bounds=payload.get('vrBounds') or {})
        # Validate fully before writing. No footholds, skills or topology edges
        # are required to convert a minimap marker into world coordinates.
        MinimapGeometry(data,1.)
        with self.lock:
            if self.closed:raise RuntimeError('地图几何加载器已关闭')
            atomic_json(target,data)
        return target,'local_wz'

    def request(self,profile_id,map_id,generation):
        if not str(map_id).isdigit() or len(str(map_id))>9:raise ValueError('地图 ID 无效')
        key=(profile_id,str(int(map_id)),generation)
        with self.lock:
            if self.closed or self.busy:return False
            if self.result and self.result['key']==key:
                if not self.result['error'] or self.clock()<self.result['retry_at']:return False
            self.busy=True
        def run():
            started=self.clock();path=None;source='';error=''
            try:path,source=self._load(profile_id,map_id)
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
            with self.lock:
                failure_key=key[:2]
                if error:
                    self.failures[failure_key]=self.failures.get(failure_key,0)+1
                    retry=min(60.,15.*2**min(2,self.failures[failure_key]-1))
                else:
                    self.failures.pop(failure_key,None);retry=0.
                self.busy=False
                if not self.closed:
                    self.result=dict(key=key,path=str(path) if path else None,source=source,error=error,
                                     load_ms=(self.clock()-started)*1000,retry_at=self.clock()+retry)
        threading.Thread(target=run,name='LabMapGeometry',daemon=True).start()
        return True

    def poll(self,profile_id,map_id,generation):
        key=(profile_id,str(int(map_id)),generation)
        with self.lock:
            return dict(self.result) if self.result and self.result['key']==key else None

    def reject(self,profile_id,map_id,generation,error):
        key=(profile_id,str(int(map_id)),generation)
        with self.lock:
            if self.result and self.result['key']==key:
                self.result=dict(self.result,error=str(error),retry_at=self.clock()+15.)

    def close(self):
        with self.lock:self.closed=True;self.result=None
