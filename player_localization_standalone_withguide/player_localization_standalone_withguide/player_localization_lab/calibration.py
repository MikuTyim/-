"""Independent template versions in the production format. No GUI or input."""
import json
import math
from pathlib import Path
import re
import shutil
import time
import uuid

import cv2
import numpy as np

from src.core.client_profiles import atomic_json
from src.vision.player_name_identity import NameplateIdentity
from src.vision.template_resolution import MANIFEST, PLAYER_GROUPS, client_size, load_manifest, record_sources


TEMPLATE_FILES=('player_nametag.png','player_body.png','player_hat.png','player_costume.png',
                'player_medal.png','player_facing_right.png','player_facing_left.png',
                'player_feature_right.png','player_feature_left.png',
                'player_feature_mask_right.png','player_feature_mask_left.png','player_profile.json')


def numbers(values):
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
        raise ValueError('框选坐标必须是有限数字')
    return [round(v) for v in values]


def rectangle(value,shape,minimum=(1,1),maximum=None):
    if not isinstance(value,dict) or set(value)!={'x','y','w','h'}:raise ValueError('矩形框格式无效')
    x,y,w,h=numbers([value[k] for k in ('x','y','w','h')])
    if x<0 or y<0 or w<minimum[0] or h<minimum[1] or x+w>shape[1] or y+h>shape[0]:
        raise ValueError('框选太小或超出原始截图')
    if maximum and (w>maximum[0] or h>maximum[1]):raise ValueError('框选过大，请只选择人物或名牌')
    return x,y,w,h


def polygon_mask(points,shape):
    if not isinstance(points,list) or not 3<=len(points)<=64:raise ValueError('多边形需要3–64个顶点')
    coords=[]
    for point in points:
        if not isinstance(point,list) or len(point)!=2:raise ValueError('多边形顶点格式无效')
        x,y=numbers(point)
        if not 0<=x<shape[1] or not 0<=y<shape[0]:raise ValueError('多边形必须位于身体框内部')
        coords.append((x,y))
    if len(set(coords))!=len(coords):raise ValueError('多边形顶点不能重复；不需要再次点击起点')
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def on(a,b,c):return cross(a,b,c)==0 and min(a[0],b[0])<=c[0]<=max(a[0],b[0]) and min(a[1],b[1])<=c[1]<=max(a[1],b[1])
    def intersects(a,b,c,d):
        return (cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0) or any(
            (on(*v) for v in ((a,b,c),(a,b,d),(c,d,a),(c,d,b))))
    for i in range(len(coords)):
        for j in range(i+1,len(coords)):
            if j==i+1 or (i==0 and j==len(coords)-1):continue
            if intersects(coords[i],coords[(i+1)%len(coords)],coords[j],coords[(j+1)%len(coords)]):
                raise ValueError('多边形边不能交叉')
    contour=np.asarray(coords,np.int32);x,y,w,h=cv2.boundingRect(contour)
    local=contour-np.asarray([x,y]);mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[local],255)
    if cv2.contourArea(contour)<40 or np.count_nonzero(mask)<80:raise ValueError('特征至少需要80个有效像素')
    return (x,y,w,h),mask,local.tolist()


class CalibrationStore:
    def __init__(self,root):self.root=Path(root).resolve()

    def directory(self,profile):
        if not re.fullmatch(r'[a-z0-9_-]{1,64}',profile):raise ValueError('客户端 ID 无效')
        return self.root/profile

    def assets(self,profile,fallback):
        root=self.directory(profile);pointer=root/'current.json'
        if not pointer.exists():return Path(fallback)
        data=json.loads(pointer.read_text(encoding='utf-8'))
        if not isinstance(data,dict):raise ValueError('实验模板索引结构无效')
        version=data.get('set','')
        if data.get('version')!=1 or not re.fullmatch('[a-f0-9]{32}',version):raise ValueError('实验模板索引损坏')
        selected=root/'sets'/version
        if not selected.is_dir() or selected.resolve().parent!=(root/'sets').resolve():
            raise ValueError('实验模板版本不存在或路径无效')
        return selected

    def save(self,profile,fallback,frame,payload,*,scale_rule='height'):
        kind=payload.get('kind')
        images={};profile_data=None
        if kind=='name':
            x,y,w,h=rectangle(payload.get('rect'),frame.shape,minimum=(48,8),maximum=(600,55))
            crop=frame[y:y+h,x:x+w].copy()
            if NameplateIdentity(crop).gray is None:raise ValueError('没有有效名字字形：请框住完整、清晰的名字或名牌条，避免身体和遮挡')
            images['player_nametag.png']=crop
        elif kind=='feature':
            x,y,w,h=rectangle(payload.get('whole'),frame.shape,minimum=(16,20),maximum=(512,768))
            facing=payload.get('facing')
            if facing not in ('left','right'):raise ValueError('请选择标定时的左/右朝向')
            whole=frame[y:y+h,x:x+w].copy()
            (fx,fy,fw,fh),mask,polygon=polygon_mask(payload.get('polygon'),whole.shape)
            feature=whole[fy:fy+fh,fx:fx+fw].copy();flipped=cv2.flip(feature,1);flipped_mask=cv2.flip(mask,1)
            gray=cv2.cvtColor(feature,cv2.COLOR_BGR2GRAY)
            if cv2.meanStdDev(gray,mask=mask)[1][0,0]<4:raise ValueError('所选特征没有足够纹理，请圈选清晰的帽子或人物特征')
            right,left=(feature,flipped) if facing=='right' else (flipped,feature)
            mr,ml=(mask,flipped_mask) if facing=='right' else (flipped_mask,mask)
            inverse=[[fw-1-px,py] for px,py in polygon]
            pr,pl=(polygon,inverse) if facing=='right' else (inverse,polygon)
            offset=fx+fw/2-w/2
            profile_data=dict(char_w=w,char_h=h,feature_w=fw,feature_h=fh,
                offset_from_feet_y=max(0,h-fy-fh),offset_from_center_x=offset if facing=='right' else -offset,
                calibrated_facing=facing,feature_shape='polygon',feature_polygon_right=pr,
                feature_polygon_left=pl,feature_mask_pixels=int(np.count_nonzero(mr)),created_at=time.time())
            images.update({'player_body.png':whole,'player_feature_right.png':right,'player_feature_left.png':left,
                'player_feature_mask_right.png':mr,'player_feature_mask_left.png':ml,'player_hat.png':right})
        else:raise ValueError('未知标定类型')
        source=self.assets(profile,fallback);root=self.directory(profile);version=uuid.uuid4().hex
        target=root/'sets'/version;target.mkdir(parents=True)
        for name in TEMPLATE_FILES:
            original=source/name
            if original.is_file():shutil.copyfile(original,target/name)
        # Preserve per-asset provenance: name and feature may have been captured
        # at different resolutions, including across immutable version sets.
        manifest=load_manifest(source)
        if (source/MANIFEST).is_file():
            shutil.copyfile(source/MANIFEST,target/MANIFEST)
        for entry in manifest['assets'].values():
            original=entry.get('original','')
            if Path(original).name==original and (source/original).is_file():
                shutil.copyfile(source/original,target/original)
        for name,image in images.items():
            if not cv2.imwrite(str(target/name),image):raise OSError('模板图像保存失败')
        if profile_data is not None:atomic_json(target/'player_profile.json',profile_data)
        record_sources(target,images,(frame.shape[1],frame.shape[0]),rule=scale_rule)
        # Publish the whole immutable set at once; previous versions remain
        # available for recovery and no main-program template is overwritten.
        atomic_json(root/'current.json',dict(version=1,set=version,kind=kind,saved_at=time.time()))
        return dict(directory=str(target),kind=kind,files=list(images),version=version)

    def assign_source(self,profile,fallback,size,group,*,scale_rule='height'):
        size=client_size(size)
        if group not in PLAYER_GROUPS:raise ValueError('请选择名牌或整组人物特征')
        source=self.assets(profile,fallback)
        names=[name for name in PLAYER_GROUPS[group] if (source/name).is_file()]
        if not names:raise ValueError('没有该组模板，请先标定')
        manifest=load_manifest(source)
        root=self.directory(profile);version=uuid.uuid4().hex;target=root/'sets'/version
        target.mkdir(parents=True)
        for name in (*TEMPLATE_FILES,MANIFEST):
            if (source/name).is_file():shutil.copyfile(source/name,target/name)
        for entry in manifest['assets'].values():
            name=entry.get('original','')
            if Path(name).name==name and (source/name).is_file():shutil.copyfile(source/name,target/name)
        record_sources(target,names,size,rule=scale_rule)
        atomic_json(root/'current.json',dict(version=1,set=version,kind='source',saved_at=time.time()))
        return dict(directory=str(target),kind='source',files=names,version=version)
