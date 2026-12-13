"""Only WZ minimap geometry: no topology route builder or game automation."""
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from src.vision.minimap_canvas import match_opaque_viewport


class MinimapGeometry:
    def __init__(self, cache_path, scale):
        data = cache_path if isinstance(cache_path,dict) else json.loads(Path(cache_path).read_text(encoding='utf-8'))
        if not isinstance(data,dict):raise ValueError('地图几何数据不是对象')
        graph = data.get('graph',data)
        if not isinstance(graph,dict):raise ValueError('地图几何缓存结构无效')
        self.meta = graph.get('minimap_meta') or {}
        self.bounds = graph.get('vr_bounds') or {}
        if not isinstance(self.meta,dict) or not isinstance(self.bounds,dict):raise ValueError('地图几何字段结构无效')
        self.map_id = int(data['map_id'])
        numbers=[float(self.meta.get(k,0)) for k in ('width','height','centerX','centerY')]
        if not np.isfinite(numbers).all() or min(numbers[:2])<=0 or not np.isfinite(scale) or scale<=0:
            raise ValueError('小地图世界尺寸、中心或显示比例无效')
        self.scale = scale
        canvas=self.meta.get('canvas','')
        if not isinstance(canvas,str):raise ValueError('小地图 Canvas 编码无效')
        raw = base64.b64decode(canvas.split(',')[-1],validate=True)
        image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED) if raw else None
        if image is None: raise ValueError('该地图数据没有可用的小地图 Canvas')
        gray = cv2.cvtColor(image[:,:,:3],cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
        alpha = image[:,:,3].astype(np.float32)/255 if image.ndim==3 and image.shape[2]==4 else np.ones(gray.shape)
        size = tuple(max(1,round(v*scale)) for v in (gray.shape[1],gray.shape[0]))
        self.grays = tuple(cv2.resize(np.rint(gray*alpha+bg*(1-alpha)).astype(np.uint8),size) for bg in (80,20))
        self.opaque = cv2.resize((alpha>=.98).astype(np.uint8)*255,size,interpolation=cv2.INTER_NEAREST)
        self.steps = (float(self.meta['width'])/size[0],float(self.meta['height'])/size[1])

    def world(self, result, frame):
        if not result.is_detected or result.norm_pos is None or result.inner_box is None: return None
        x,y,w,h = result.inner_box
        crop = frame[y:y+h,x:x+w]
        bh,bw = self.grays[0].shape
        offset = (0,0)
        # Small trailing borders must not rescale the marker. Scrolling offsets
        # are accepted only with artwork evidence, never guessed from dot position.
        if bw-w>10 or bh-h>10:
            crop = crop[:min(h,bh),:min(w,bw)]
            match = next((found for gray in self.grays
                          if (found:=match_opaque_viewport(crop,gray,self.opaque,self.scale)) is not None),None)
            if match is None: return None
            offset = match[1]
        px,py = result.norm_pos[0]*w+offset[0],result.norm_pos[1]*h+offset[1]
        return (px*self.steps[0]-float(self.meta.get('centerX',0)),
                py*self.steps[1]-float(self.meta.get('centerY',0)))
