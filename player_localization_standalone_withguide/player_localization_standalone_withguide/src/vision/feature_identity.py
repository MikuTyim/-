"""Strict identity verification and camera-assisted balanced feature localization.

Balanced grants location permission; it does not assert globally unique identity.
Only independently named observations learn appearance/foot offsets.
"""
from collections import deque
import hashlib
import math
import cv2
import numpy as np


class FeatureIdentity:
    def __init__(self,fingerprint='',body=None,body_offset=58,policy='strict'):
        if policy not in ('strict','balanced'):raise ValueError('Unknown feature identity policy')
        self.policy=policy
        self.fingerprint=fingerprint;self.references=[];self.origin='none';self.external_at=None
        self.body_offset=body_offset
        self.viewport_scale=1.
        self.feature_geometry={}
        self.reset_geometry()
        if body is not None:
            h,w=body.shape[:2];self._learn(body,(w/2,h))
            if self.references:self.origin='manual_calibration'

    def reset_geometry(self):
        self.track=None;self.pending=None;self.proposal=None;self.named_history=deque(maxlen=20);self.flow_factors=[None,None]
        self.proposal_sequence=None
        self.last_evaluated=None
        self.balanced_anchor=None

    def inherit(self,other):
        if other is None or not self.fingerprint or self.fingerprint!=other.fingerprint:return False
        self.references=[r.copy() for r in other.references];self.origin=other.origin;self.external_at=other.external_at
        self.feature_geometry={k:deque(v,maxlen=9) for k,v in other.feature_geometry.items()}
        self.reset_geometry()  # Identity transfers, screen/world coordinates NEVER do.
        return True

    @staticmethod
    def fingerprint_for(name,profile,body=None):
        digest=hashlib.sha256()
        for image in (name,body,(profile or {}).get('feature_r_gray'),(profile or {}).get('feature_l_gray')):
            if image is not None:digest.update(str(image.shape).encode());digest.update(image.tobytes())
        digest.update(str(tuple((profile or {}).get(k) for k in
            ('offset_from_feet_y','offset_from_center_x','char_w','char_h'))).encode())
        return digest.hexdigest()

    @staticmethod
    def _basis(context):
        return (context.get('map_id'),repr(context.get('world_basis')),context.get('world_screen_scale',1.))

    @staticmethod
    def _sample(feet,context,at):
        return dict(feet=tuple(map(float,feet)),world=tuple(map(float,context['world'])),at=float(at),
            basis=FeatureIdentity._basis(context),flow=tuple(context.get('camera_offset',(0.,0.))),
            epoch=context.get('camera_epoch'),flow_valid=bool(context.get('camera_valid')),
            flow_quality=float(context.get('camera_quality',0.)),teleport=context.get('teleport_at',0.))

    def _learn(self,frame,feet):
        x,y=map(round,feet);h,w=frame.shape[:2]
        scale=self.viewport_scale
        top=round(y-self.body_offset*scale);half=max(1,round(16*scale));height=max(1,round(28*scale))
        if x-half<0 or top<0 or x+half>w or top+height>h:return
        patch=cv2.resize(frame[top:top+height,x-half:x+half],(32,28),interpolation=cv2.INTER_AREA)
        if patch.shape[:2]!=(28,32) or np.std(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY))<8:return
        if not self.references or np.mean(np.abs(patch.astype(float)-self.references[-1].astype(float)))>5:
            self.references.append(patch);self.references=self.references[-4:]

    def learn_feature_geometry(self,frame,feet,bbox,profile,at):
        """Called only for independently verified complete names, never estimates."""
        if frame is None or bbox is None or not profile:return
        x,y,w,h=map(round,bbox)
        patch=frame[max(0,y):y+h,max(0,x):x+w]
        if patch.shape[:2]!=(h,w) or patch.size==0:return
        gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY);matches=[]
        for facing,tag in (('right','r'),('left','l')):
            tpl=profile.get('feature_'+tag+'_gray');mask=profile.get('feature_'+tag+'_mask')
            if tpl is None or tpl.shape!=gray.shape:continue
            score=float(cv2.matchTemplate(gray,tpl,cv2.TM_CCOEFF_NORMED,mask=mask)[0,0])
            if math.isfinite(score):matches.append((score,facing))
        matches.sort(reverse=True)
        if not matches or matches[0][0]<.90 or (len(matches)>1 and matches[0][0]-matches[1][0]<.025):return
        s=self.viewport_scale;dx=(feet[0]-x-w/2)/s;dy=(feet[1]-y-h)/s
        if abs(dx)>80 or not 0<=dy<=160:return
        history=self.feature_geometry.setdefault(matches[0][1],deque(maxlen=9))
        if not history or at>history[-1][0]:history.append((at,dx,dy))

    def feature_feet(self,bbox,facing,fallback):
        history=self.feature_geometry.get(facing,())
        if len(history)<3:return fallback
        values=np.array([(r[1],r[2]) for r in history]);offset=np.median(values,axis=0)
        if np.max(np.median(np.abs(values-offset),axis=0))>3:return fallback
        x,y,w,h=bbox;s=self.viewport_scale
        return round(x+w/2+offset[0]*s),round(y+h+offset[1]*s)

    def observe(self,frame,feet,context,at,*,external=False):
        if not context or not context.get('fresh') or context.get('world') is None:return
        sample=self._sample(feet,context,at)
        if external:
            self.balanced_anchor=sample
            self.external_at=at;self.origin='verified_name';self._learn(frame,feet)
            # Parallax calibration uses independently NAMED observations only.
            # The current feature never creates the camera used to verify itself.
            for old in self.named_history:
                dt=at-old['at']
                if old['basis']!=sample['basis'] or old['epoch']!=sample['epoch'] or not .12<=dt<=.6:continue
                for axis in (0,1):
                    flow=sample['flow'][axis]-old['flow'][axis];world=sample['world'][axis]-old['world'][axis]
                    if not (sample['flow_valid'] and old['flow_valid'] and abs(flow)>=8
                            and abs(world)>=max(8.,context.get('steps',(1.,1.))[axis])):continue
                    factor=(sample['feet'][axis]-old['feet'][axis]-world*context.get('world_screen_scale',1.))/flow
                    if .5<=factor<=8:
                        previous=self.flow_factors[axis]
                        self.flow_factors[axis]=factor if previous is None else .8*previous+.2*factor
            self.named_history.append(sample)
        self.track=sample;self.pending=None

    def search_roi(self,context,at,shape):
        if not context or not context.get('fresh'):return None
        choices=[s for s in (self.track,(self.pending or {}).get('sample'),self.proposal) if s
            and s['basis']==self._basis(context) and 0<=at-s['at']<=1.]
        if not choices:return None
        sample=max(choices,key=lambda s:s['at'])
        x,y=sample['feet'];h,w=shape[:2];margin=min(120.,40.+240.*max(0.,at-sample['at']))
        return (max(0,round(x-margin-55)),max(0,round(y-140-margin/2)),
                min(w,round(x+margin+55)),min(h,round(y+55+margin/2)))

    def body_score(self,frame,feet):
        x,y=map(round,feet);h,w=frame.shape[:2]
        s=self.viewport_scale;top=round(y-self.body_offset*s)
        half=max(1,round(22*s));left,right=x-half,x+half
        upper,lower=top-max(1,round(8*s)),top+max(1,round(36*s))
        if left<0 or upper<0 or right>w or lower>h:return -1.
        area=cv2.resize(frame[upper:lower,left:right],(44,44),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(area,cv2.COLOR_BGR2GRAY);best=-1.
        for reference in self.references:
            for patch in (reference,cv2.flip(reference,1)):
                ref=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
                _,score,_,loc=cv2.minMaxLoc(cv2.matchTemplate(gray,ref,cv2.TM_CCOEFF_NORMED))
                matched=area[loc[1]:loc[1]+28,loc[0]:loc[0]+32]
                colour=np.mean(np.abs(matched.astype(float).mean((0,1))-patch.astype(float).mean((0,1))))
                if colour<=55 and math.isfinite(score):
                    # Walking poses move arms/legs while preserving the jacket.
                    # Corroborate a moderate NCC with spatial colour distribution;
                    # uniform backgrounds/other colours cannot get this boost.
                    evidence=float(score)
                    if score>=.55:
                        hist_scores=[]
                        for left,right in ((0,16),(16,32)):
                            hist=[]
                            for pixels in (matched[:,left:right],patch[:,left:right]):
                                hsv=cv2.cvtColor(pixels,cv2.COLOR_BGR2HSV)
                                hst=cv2.calcHist([hsv],[0,1,2],None,[12,4,4],[0,180,0,256,0,256])
                                hist.append(hst/(hst.sum()+1e-6))
                            hist_scores.append(float(cv2.compareHist(hist[0],hist[1],cv2.HISTCMP_INTERSECT)))
                        if min(hist_scores)>=.75:evidence=max(evidence,.7*score+.3*min(hist_scores))
                    best=max(best,evidence)
        return best

    def body_evidence(self,frame,feet,feature_bbox,exclusions=()):
        """Two coherent, textured torso quadrants, excluding ALL feature/UI pixels.

        All parts must agree on ONE translation/reference. Independent searches
        could otherwise assemble a jacket from scenery and a neighbouring pet.
        No references or identity history are learned from these proposals.
        """
        empty=dict(score=-1.,parts=0,coverage=0.,boxes=[])
        x,y=map(round,feet);s=self.viewport_scale;top=round(y-self.body_offset*s)
        left=x-round(22*s);upper=top-round(8*s)
        right=x+round(22*s);lower=top+round(36*s)
        if left<0 or upper<0 or right>frame.shape[1] or lower>frame.shape[0]:return empty
        area=cv2.resize(frame[upper:lower,left:right],(44,44),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(area,cv2.COLOR_BGR2GRAY)
        forbidden=np.zeros((44,44),bool)
        for bx,by,bw,bh in [feature_bbox]+[(r['x'],r['y'],r['w'],r['h']) for r in exclusions]:
            ax=max(0,math.floor((bx-left)*44/(right-left)))
            ay=max(0,math.floor((by-upper)*44/(lower-upper)))
            zx=min(44,math.ceil((bx+bw-left)*44/(right-left)))
            zy=min(44,math.ceil((by+bh-upper)*44/(lower-upper)))
            if zx>ax and zy>ay:forbidden[ay:zy,ax:zx]=True
        best=empty
        for reference in self.references:
            for ref in (reference,cv2.flip(reference,1)):
                rg=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY);maps=[];blocks=[]
                for bx,by in ((0,0),(16,0),(0,14),(16,14)):
                    piece=rg[by:by+14,bx:bx+16]
                    if float(piece.std())<12:continue
                    scores=cv2.matchTemplate(gray[by:by+30,bx:bx+28],piece,cv2.TM_CCOEFF_NORMED)
                    maps.append(np.nan_to_num(scores,nan=-1.,posinf=-1.,neginf=-1.));blocks.append((bx,by))
                if len(maps)<2:continue
                rank=np.sort(np.stack(maps),axis=0)[-2:].mean(axis=0)
                # Bounded local verification, not another whole-frame detector.
                for flat in np.argsort(rank,axis=None)[-4:]:
                    dy,dx=np.unravel_index(flat,rank.shape);accepted=[]
                    for scores,(bx,by) in zip(maps,blocks):
                        score=float(scores[dy,dx]);ax,ay=dx+bx,dy+by
                        if score<.88 or forbidden[ay:ay+14,ax:ax+16].any():continue
                        target=area[ay:ay+14,ax:ax+16];source=ref[by:by+14,bx:bx+16]
                        colour=float(np.abs(target.astype(float).mean((0,1))-source.astype(float).mean((0,1))).mean())
                        if colour>32:continue
                        accepted.append((score,[left+ax*(right-left)/44,upper+ay*(lower-upper)/44,
                                               16*(right-left)/44,14*(lower-upper)/44]))
                    if len(accepted)<2:continue
                    score=float(np.mean(sorted(v[0] for v in accepted)[-2:]))
                    if score>best['score']:
                        best=dict(score=score,parts=len(accepted),coverage=len(accepted)/4.,boxes=[v[1] for v in accepted])
        return best

    def _propose(self,sample,context,score):
        old=self.proposal_sequence
        same=bool(old and old['sample']['basis']==sample['basis'] and
            old['sample']['epoch']==sample['epoch'] and old['sample']['teleport']==sample['teleport']
            and 0<=sample['at']-old['sample']['at']<=.6 and all(
                abs(sample['feet'][i]-old['sample']['feet'][i])<=max(24.,600.*(sample['at']-old['sample']['at']))
                for i in (0,1)))
        if same and sample['at']==old['sample']['at']:return old
        good=score>=.93 and sample['flow_valid'] and sample['flow_quality']>=.7
        if same:
            first=old['first'];scale=context.get('world_screen_scale',1.);steps=context.get('steps',(1.,1.))
            good=good and old['trajectory_good'] and all(abs(sample['feet'][i]-first['feet'][i]
                -(sample['world'][i]-first['world'][i])*scale
                -(sample['flow'][i]-first['flow'][i])*(self.flow_factors[i] or 1.))<=max(8.,steps[i]*.75*scale)
                for i in (0,1))
        self.proposal_sequence=dict(sample=sample,first=old['first'] if same else sample,
            count=old['count']+1 if same else 1,trajectory_good=bool(good))
        return self.proposal_sequence

    def _motion_proof(self,sequence,context):
        first,last=sequence['first'],sequence['sample'];scale=context.get('world_screen_scale',1.)
        return bool(self.origin in ('verified_name','manual_calibration') and sequence['count']>=8
            and last['at']-first['at']>=.20 and sequence['trajectory_good'] and any(
                abs(last['world'][i]-first['world'][i])>=max(context.get('steps',(1.,1.))[i]*3,48./scale)
                for i in (0,1)))

    def balanced_motion_conflict(self,feet,context,at,anchor=None,*,short=False):
        """Reject contradictory measured motion, not a weak camera's center guess.

        The anchor is NOT refreshed by each feature hit. That would let another
        player drag the identity a few pixels per frame while our dot stays put.
        """
        anchor=self.balanced_anchor if anchor is None else anchor
        if not anchor or not context or anchor['basis']!=self._basis(context):return False
        sample=self._sample(feet,context,at)
        if anchor['epoch']!=sample['epoch'] or anchor['teleport']!=sample['teleport']:return False
        steps=context.get('steps',(1.,1.));scale=context.get('world_screen_scale',1.)
        delta=[sample['world'][i]-anchor['world'][i] for i in (0,1)]
        flow_good=(sample['flow_valid'] and anchor['flow_valid']
            and min(sample['flow_quality'],anchor['flow_quality'])>=.7)
        flow=[sample['flow'][i]-anchor['flow'][i] if flow_good else 0. for i in (0,1)]
        still=all(abs(delta[i])<=max(2.,steps[i]*.5) for i in (0,1))
        if still and not context.get('horizontal_moving'):
            tolerance=8.*scale if short else max(24.*scale,min(48.*scale,max(steps)*scale*1.5))
            return any(abs(sample['feet'][i]-anchor['feet'][i]
                -(flow[i]*self.flow_factors[i] if flow_good and self.flow_factors[i] is not None else 0.))>tolerance
                for i in (0,1))
        calibrated=flow_good and any(f is not None for f in self.flow_factors)
        fixed_camera=flow_good and all(abs(v)<=6.*scale for v in flow)
        if calibrated or fixed_camera:
            expected=[anchor['feet'][i]+delta[i]*scale+flow[i]*(self.flow_factors[i] or 1.) for i in (0,1)]
            return any(abs(sample['feet'][i]-expected[i])>max(24.*scale,steps[i]*1.5*scale) for i in (0,1))
        return False  # Uncertain/parallax flow is not a hard veto.

    def _evaluate_balanced(self,candidates,context,at,threshold,exclusions,prior,result,shape):
        prior=prior or {};scale=context.get('world_screen_scale',1.)
        trusted=bool(prior.get('identity_trusted') and prior.get('anchored') and prior.get('estimated') and not prior.get('conflicted')
            and prior.get('anchor_age') is not None and 0<=prior['anchor_age']<=.5
            and prior.get('roi') and prior.get('screen') and prior.get('sigma'))
        if trusted and prior.get('frame_at') is not None:
            trusted=0<=at-prior['frame_at']<=.25
        if trusted and context.get('world_basis') is None:trusted=False
        minimum=max(.75 if trusted else .85,threshold)
        valid=[];motion_rejected=[]
        for raw in sorted(candidates,key=lambda c:c['score'],reverse=True):
            if not math.isfinite(raw['score']) or raw['score']<minimum:continue
            x,y=raw['feet'];bx,by,bw,bh=raw['bbox']
            if not all(math.isfinite(v) for v in (x,y,bx,by,bw,bh)) or min(x,y)<0 or min(bw,bh)<=0:continue
            if x>=shape[1] or y>=shape[0] or min(bx,by)<0 or bx+bw>shape[1] or by+bh>shape[0]:continue
            if any((bx<r['x']+r['w'] and bx+bw>r['x'] and by<r['y']+r['h'] and by+bh>r['y'])
                   or (r['x']<=x<r['x']+r['w'] and r['y']<=y<r['y']+r['h']) for r in exclusions):continue
            if any(max(abs(raw['feet'][i]-c['feet'][i]) for i in (0,1))<=8.*scale for c in valid):continue
            if self.balanced_motion_conflict(raw['feet'],context,at):
                motion_rejected.append(dict(raw));continue
            valid.append(dict(raw))
        if not valid:
            if motion_rejected:
                self.pending=None
                return dict(result,state='pending',candidate=motion_rejected[0],policy='balanced',
                    reason='feature_yellow_motion_conflict',rejected_motion_candidates=len(motion_rejected))
            if self.pending and at-self.pending['sample']['at']>.35:self.pending=None
            return dict(result,reason='no_feature_candidate',policy='balanced')
        best=valid[0];result.update(state='pending',candidate=best,policy='balanced')
        result['rejected_motion_candidates']=len(motion_rejected)
        # A unique local peak is evidence, not proof of a unique person globally.
        if len(valid)>1 and best['score']-valid[1]['score']<.05:
            self.pending=None;self.proposal=None
            return dict(result,reason='ambiguous_features',alternatives=len(valid))
        if self.balanced_motion_conflict(best['feet'],context,at):
            self.pending=None
            return dict(result,reason='feature_yellow_motion_conflict')
        sample=self._sample(best['feet'],context,at);self.proposal=sample
        inside=False
        if trusted:
            rx,ry,rw,rh=prior['roi']
            inside=(rx<=best['feet'][0]<=rx+rw and ry<=best['feet'][1]<=ry+rh
                and all(abs(best['feet'][i]-prior['screen'][i])<=max(24.*scale,min(64.*scale,4.*prior['sigma'][i]))
                        for i in (0,1)))
        if inside:
            if self.balanced_anchor is None or self.balanced_anchor['basis']!=sample['basis']:
                self.balanced_anchor=sample
            self.pending=None
            return dict(result,state='confirmed',confirmed=True,count=1,candidate_count=1,
                reason='feature_camera_roi_accepted',confidence='camera_supported')
        old=self.pending
        same=bool(old and old['sample']['basis']==sample['basis'] and old['sample']['epoch']==sample['epoch']
            and old['sample']['teleport']==sample['teleport'] and 0<at-old['sample']['at']<=.35)
        if same and (self.balanced_motion_conflict(best['feet'],context,at,old['first'],short=True)
                or any(abs(sample['feet'][i]-old['sample']['feet'][i])>max(16.*scale,1000.*(at-old['sample']['at'])*scale)
                       for i in (0,1))):
            self.pending=None
            return dict(result,reason='feature_sequence_motion_conflict',candidate_count=0)
        count=old['count']+1 if same else 1;first=old['first'] if same else sample
        low_score=min(old.get('low_score',best['score']),best['score']) if same else best['score']
        self.pending=dict(sample=sample,first=first,count=count,low_score=low_score)
        strong=low_score>=max(.90,threshold)
        needed=4 if strong else 6;duration=.09 if strong else .18
        confirmed=count>=needed and at-first['at']>=duration
        if confirmed and (self.balanced_anchor is None or self.balanced_anchor['basis']!=sample['basis']
                or self.balanced_anchor['epoch']!=sample['epoch'] or self.balanced_anchor['teleport']!=sample['teleport']):
            self.balanced_anchor=sample
        return dict(result,state='confirmed' if confirmed else 'pending',confirmed=bool(confirmed),
            count=count,candidate_count=count,required_frames=needed,
            reason='feature_short_sequence_accepted' if confirmed else 'waiting_feature_short_sequence',
            confidence='feature_sequence')

    def evaluate(self,candidates,frame,context,at,threshold=.85,exclusions=(),prior=None):
        result=dict(state='none',origin=self.origin,external_at=self.external_at,
                    confirmed=False,candidate=None,count=0,reason='no_feature_candidate')
        if not context or not context.get('fresh') or context.get('world') is None \
                or not 0<=at-context.get('observed_at',0)<=.25:
            self.pending=None;self.proposal_sequence=None;return dict(result,reason='yellow_unavailable')
        key=self._basis(context)
        if self.last_evaluated and self.last_evaluated[0]==key and at<=self.last_evaluated[1]:
            return dict(result,state='pending',reason='duplicate_capture_frame',
                count=self.pending['count'] if self.pending else 0,
                candidate_count=self.proposal_sequence['count'] if self.proposal_sequence else 0)
        self.last_evaluated=(key,at)
        if self.policy=='balanced':
            return self._evaluate_balanced(candidates,context,at,threshold,exclusions,prior,result,frame.shape)
        valid=[]
        for candidate in sorted(candidates,key=lambda c:c['score'],reverse=True):
            if candidate['score']<max(.85,threshold):continue
            if any(max(abs(candidate['feet'][i]-c['feet'][i]) for i in (0,1))<=8 for c in valid):continue
            c=dict(candidate);c['body_score']=self.body_score(frame,c['feet'])
            # Two scores over the same hat pixels are NOT independent evidence.
            fx,fy,fw,fh=c['bbox'];px,py=c['feet'];s=self.viewport_scale;top=py-self.body_offset*s
            overlap=max(0,min(px+16*s,fx+fw)-max(px-16*s,fx))*max(0,min(top+28*s,fy+fh)-max(top,fy))
            if overlap>28*32*s*s*.05:c['body_score']=-1.
            if any(px-22*s<r['x']+r['w'] and px+22*s>r['x'] and top-8*s<r['y']+r['h']
                   and top+36*s>r['y'] for r in exclusions):c['body_score']=-1.
            c['rank']=.65*c['score']+.35*max(0.,c['body_score']);valid.append(c)
        if not valid:
            if self.pending and at-self.pending['sample']['at']>.6:self.pending=None
            if self.proposal_sequence and at-self.proposal_sequence['sample']['at']>.6:self.proposal_sequence=None
            return result
        valid.sort(key=lambda c:c['rank'],reverse=True);best=valid[0]
        result.update(state='pending',candidate={k:v for k,v in best.items() if k!='rank'})
        if len(valid)>1 and best['rank']-valid[1]['rank']<.05:
            self.pending=None;self.proposal=None;self.proposal_sequence=None
            return dict(result,reason='ambiguous_features',alternatives=len(valid))
        # A live proposal only guides the NEXT small search. It never becomes a
        # history/identity observation and cannot refresh the confirmed track.
        self.proposal=self._sample(best['feet'],context,at)
        sequence=self._propose(self.proposal,context,best['score'])
        result['candidate_count']=sequence['count']
        trajectory_verified=self._motion_proof(sequence,context)
        recent=self.track and self.track['basis']==self.proposal['basis'] and 0<=at-self.track['at']<=1.
        local=(self.body_evidence(frame,best['feet'],best['bbox'],exclusions)
               if best['body_score']<.66 or not recent else dict(score=-1.,parts=0,coverage=0.,boxes=[]))
        best['body_parts']=local
        result['candidate']['body_parts']=local
        secondary=best['body_score']>=.66 or local['parts']>=2
        if not secondary and not trajectory_verified:
            # A briefly occluded/animated torso is not a contradictory identity.
            # Do not count it, learn it or renew its timer. Strong disagreement
            # and expired sequences still reset confirmation.
            if best['body_score']<.60 or not self.pending or at-self.pending['sample']['at']>.6:
                self.pending=None
            return dict(result,count=self.pending['count'] if self.pending else 0,reason='secondary_appearance_missing')
        sample=self._sample(best['feet'],context,at);track=self.track
        history=bool(track and track['basis']==sample['basis'] and 0<=at-track['at']<=1.)
        steps=context.get('steps',(1.,1.));scale=context.get('world_screen_scale',1.)
        if history:
            dt=at-track['at'];world_delta=[sample['world'][i]-track['world'][i] for i in (0,1)]
            interrupted=sample['teleport']!=track['teleport']
            plausible=all(abs(world_delta[i])<=max(steps[i]*3,600.*dt) for i in (0,1))
            near=all(abs(sample['feet'][i]-track['feet'][i])<=max(24.,600.*dt*scale) for i in (0,1))
            calibrated=(sample['flow_valid'] and track['flow_valid'] and sample['epoch']==track['epoch']
                and any(f is not None for f in self.flow_factors))
            flow_agrees=False
            if calibrated:
                expected=[track['feet'][i]+world_delta[i]*scale+
                    (sample['flow'][i]-track['flow'][i])*(self.flow_factors[i] or 1.) for i in (0,1)]
                flow_agrees=all(abs(sample['feet'][i]-expected[i])<=max(24.,steps[i]*2*scale) for i in (0,1))
                result['camera_disagreement']=not flow_agrees
                # Sparse LK can switch between parallax layers. Its quality is
                # an inlier ratio, NOT proof that it tracks foreground geometry.
                # Require a stronger torso + actual local trajectory instead of
                # letting that uncertain flow veto independently verified pixels.
                near=flow_agrees or (near and (best['body_score']>=.70 or local['parts']>=2))
            world_still=all(abs(world_delta[i])<=max(2.,steps[i]*.5) for i in (0,1))
            if world_still and not flow_agrees and not context.get('horizontal_moving'):
                # A second person cannot drag the identity across the screen
                # while our dot stays put. Only independently calibrated camera
                # movement can justify such a displacement.
                near=near and all(abs(sample['feet'][i]-track['feet'][i])<=max(24.,steps[i]*scale*2) for i in (0,1))
            if interrupted or not plausible or not near:
                self.pending=None;return dict(result,reason='history_motion_conflict')
        pending=self.pending
        same=bool(pending and pending['sample']['basis']==sample['basis']
            and pending['sample']['epoch']==sample['epoch'] and pending['sample']['teleport']==sample['teleport']
            and 0<at-pending['sample']['at']<=.6 and all(
                abs(sample['feet'][i]-pending['sample']['feet'][i])<=max(24.,600.*(at-pending['sample']['at'])*scale)
                for i in (0,1)))
        if pending and at==pending['sample']['at']:
            return dict(result,count=pending['count'],reason='duplicate_capture_frame')
        count=pending['count']+1 if same else 1;first=pending['first'] if same else sample
        if trajectory_verified:count=max(count,sequence['count']);first=sequence['first']
        strong_parts=(local['parts']>=2 and local['score']>=.92 and best['score']>=max(.93,threshold)
            and sample['flow_valid'] and sample['flow_quality']>=.7 and not context.get('horizontal_moving'))
        # A static bootstrap requires independently calibrated body pixels on
        # EVERY counted frame, not repetitions of the same unverified hat.
        static_count=(pending.get('static_count',0)+1 if same else 1) if strong_parts else 0
        static_first=(pending.get('static_first',sample) if same and pending.get('static_count',0) else sample)
        envelope={}
        for key in ('world','feet','flow'):
            old_bounds=pending.get('envelope',{}).get(key) if same and pending.get('static_count',0) else None
            envelope[key]=[(min(old_bounds[i][0],sample[key][i]),max(old_bounds[i][1],sample[key][i]))
                           if old_bounds else (sample[key][i],sample[key][i]) for i in (0,1)]
        self.pending=dict(sample=sample,first=first,count=count,static_count=static_count,
            static_first=static_first,envelope=envelope)
        evidence=(history and self.origin=='verified_name') or trajectory_verified
        static_verified=False
        if (not evidence and self.origin in ('verified_name','manual_calibration') and static_count>=8
                and at-static_first['at']>=.30 and best['score']>=max(.93,threshold)
                and sample['epoch']==static_first['epoch'] and sample['teleport']==static_first['teleport']
                and sample['flow_valid'] and static_first['flow_valid']
                and min(sample['flow_quality'],static_first['flow_quality'])>=.7
                and not context.get('horizontal_moving')):
            static_verified=all(envelope['world'][i][1]-envelope['world'][i][0]<=max(2.,steps[i]*.5)
                and envelope['feet'][i][1]-envelope['feet'][i][0]<=6.*scale
                and envelope['flow'][i][1]-envelope['flow'][i][0]<=6.*scale for i in (0,1))
            evidence=static_verified
        if not evidence and count>=5:
            moved=any(abs(sample['world'][i]-first['world'][i])>=max(steps[i]*3,48./scale) for i in (0,1))
            independent_flow=(sample['flow_valid'] and first['flow_valid']
                and sample['epoch']==first['epoch'] and min(sample['flow_quality'],first['flow_quality'])>=.7)
            expected=[first['feet'][i]+(sample['world'][i]-first['world'][i])*scale+
                      sample['flow'][i]-first['flow'][i] for i in (0,1)]
            evidence=bool(moved and independent_flow and all(
                abs(sample['feet'][i]-expected[i])<=max(8.,steps[i]*.75*scale) for i in (0,1)))
        confirmed=bool(evidence and count>=(3 if history else 5) and at-first['at']>=.05)
        result.update(state='confirmed' if confirmed else 'pending',confirmed=confirmed,count=count,
            reason='feature_yellow_trajectory_verified' if confirmed and trajectory_verified and not secondary else
                   'appearance_static_parts_verified' if confirmed and static_verified else
                   'appearance_history_verified' if confirmed and history else
                   'appearance_yellow_motion_verified' if confirmed else 'waiting_independent_identity',
            flow_factors=list(self.flow_factors),history=history)
        return result


def draw_feature_identity(canvas,report):
    candidate=(report or {}).get('candidate')
    if not candidate:return
    x,y,w,h=map(round,candidate['bbox']);confirmed=report.get('confirmed',False)
    colour=(50,255,70) if confirmed else (0,170,255)
    cv2.rectangle(canvas,(x,y),(x+w,y+h),(0,0,0),5);cv2.rectangle(canvas,(x,y),(x+w,y+h),colour,2)
    if report.get('policy')=='balanced':
        label='FEATURE LOCATED' if confirmed else 'FEATURE CHECK '+str(report.get('count',0))+'/'+str(report.get('required_frames','?'))
    else:
        label='FEATURE ID CONFIRMED' if confirmed else 'FEATURE ID PENDING '+str(report.get('count',0))
    cv2.putText(canvas,label,(max(0,x),max(16,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),4,cv2.LINE_AA)
    cv2.putText(canvas,label,(max(0,x),max(16,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.5,colour,1,cv2.LINE_AA)
