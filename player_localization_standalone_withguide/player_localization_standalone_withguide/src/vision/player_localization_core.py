"""Shared experimental player-only primitives. No Tk, combat or monster imports."""
from collections import deque
from contextvars import ContextVar
import math
import threading
import time

import cv2
import numpy as np
from src.vision.player_name_diagnostics import NameplateDiagnostics

active_player_timings = ContextVar('active_player_timings',default=None)


class BackgroundNameSearch:
    """One rescue job, no queue; callers recheck candidates in the current frame."""
    def __init__(self):
        self.lock = threading.Lock()
        self.busy = False
        self.result = None
        self.last_submit = -1e9
        self.generation = 0
        self.elapsed_ms = None
        self.last_diagnostics = None

    def reset(self):
        with self.lock:
            self.generation += 1
            self.result = None
            self.last_submit = -1e9
            self.last_diagnostics = None

    def take(self, key, now):
        with self.lock:
            result, self.result = self.result, None
        if result and result[0] == key and 0 <= now-result[1] <= .35:
            self.last_diagnostics=result[3]
            return result[2]
        return None

    def submit(self, key, now, frame, identity, part, regions, mask_scores,
               *, feature_specs=(), interval=.25):
        with self.lock:
            if self.busy or now-self.last_submit < interval:
                return False
            self.busy, self.last_submit = True, now
            generation = self.generation
        picture = frame.copy()  # Capture buffers may be recycled immediately.
        exclusions = [dict(r) for r in regions]
        def run():
            started = time.perf_counter_ns()
            candidates = []
            diagnostics=NameplateDiagnostics()
            try:
                gx, gy, _, _ = identity.rect
                def mask(scores):
                    mask_scores(scores, (-gx, -gy), part[2].shape, exclusions)
                candidates = scan_verified_name(picture, identity, part,
                    (0, 0, picture.shape[1], picture.shape[0]), score_filter=mask,diagnostics=diagnostics)
                # These are ONLY search nominations. The caller verifies name,
                # colour, feature geometry and yellow again on current pixels.
                if not candidates and feature_specs:
                    gray=cv2.cvtColor(picture,cv2.COLOR_BGR2GRAY)
                    scale=.35
                    small=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                    for tpl,feature_mask,dx,dy in feature_specs:
                        th,tw=tpl.shape
                        reduced=cv2.resize(tpl,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                        reduced_mask=(cv2.resize(feature_mask,(reduced.shape[1],reduced.shape[0]),
                            interpolation=cv2.INTER_NEAREST) if feature_mask is not None else None)
                        if min(reduced.shape)<2 or any(a<b for a,b in zip(small.shape,reduced.shape)):continue
                        scores=match_player_feature(small,reduced,reduced_mask)
                        scaled_regions=[dict(x=round(r['x']*scale),y=round(r['y']*scale),
                            w=round(r['w']*scale),h=round(r['h']*scale)) for r in exclusions]
                        mask_scores(scores,(0,0),reduced.shape,scaled_regions)
                        for _ in range(4):
                            _,score,_,point=cv2.minMaxLoc(scores)
                            if score<.55:break
                            px=round(point[0]/scale+tw/2+dx)
                            py=round(point[1]/scale+th+dy)
                            candidates.append((px,py,float(score),False,None,None,'feature_proposal'))
                            cv2.rectangle(scores,(max(0,point[0]-8),max(0,point[1]-8)),
                                (point[0]+8,point[1]+8),-1,-1)
                    unique=[]
                    for candidate in sorted(candidates,key=lambda c:c[2],reverse=True):
                        if not any(abs(candidate[0]-old[0])<=20 and abs(candidate[1]-old[1])<=20 for old in unique):
                            unique.append(candidate)
                    candidates=unique[:4]
                    diagnostics.note('background','feature_proposals',count=len(candidates),
                        role='nomination_only_current_frame_reverification_required')
            except Exception as exc:
                diagnostics.note('background','exception',error=type(exc).__name__)
                candidates = []  # A rescue failure never kills localization.
            finally:
                with self.lock:
                    self.busy = False
                    self.elapsed_ms = (time.perf_counter_ns()-started)/1e6
                    if generation == self.generation:
                        self.result = (key, now, candidates,diagnostics.snapshot())
        threading.Thread(target=run, name='PlayerNameRescue', daemon=True).start()
        return True


def match_player_feature(search_gray, template_gray, mask=None):
    started = time.perf_counter_ns()
    kwargs = {'mask':mask} if mask is not None and mask.shape==template_gray.shape else {}
    scores = cv2.matchTemplate(search_gray,template_gray,cv2.TM_CCOEFF_NORMED,**kwargs)
    # OpenCV owns this fresh score map; sanitize without another allocation.
    result = np.nan_to_num(scores,copy=False,nan=-1.,posinf=-1.,neginf=-1.)
    timings = active_player_timings.get()
    if timings is not None: timings.add('polygon_feature',started)
    return result


class StageTimings:
    def __init__(self, capacity=240):
        self.samples = deque(maxlen=capacity)
        self.lock = threading.Lock()
        self.current = {}

    def add(self, stage, started_ns):
        self.current[stage] = self.current.get(stage,0.)+(time.perf_counter_ns()-started_ns)/1e6

    def finish(self):
        sample = dict(self.current)
        with self.lock:
            self.samples.append(sample)
        return sample

    def summary(self):
        with self.lock:
            samples = list(self.samples)
        return {key:dict(mean_ms=sum(values)/len(values),p95_ms=values[min(len(values)-1,math.ceil(len(values)*.95)-1)],count=len(values))
                for key in {k for s in samples for k in s}
                if (values:=sorted(s[key] for s in samples if key in s))}


class FrameWorldHistory:
    """Select observations at/before the picture, never a future yellow dot."""
    def __init__(self):
        self.lock = threading.Lock()
        self.samples = deque(maxlen=120)

    def add(self, sample):
        with self.lock:
            self.samples.append(dict(sample))

    def at(self, frame_at, graph, frame_seq=None, *, exact=False):
        """Exact mode forbids every cross-frame fallback, including tiny gaps."""
        with self.lock:
            for sample in reversed(self.samples):
                if exact and (frame_seq is None or sample['frame_seq']!=frame_seq
                              or sample['captured_at']!=frame_at):
                    continue
                if sample['graph'] is graph and 0 <= frame_at-sample['captured_at'] <= .15:
                    result = dict(sample)
                    age = frame_at-sample['captured_at']
                    # Only horizontal velocity is identified by the current
                    # motion model. Do NOT invent an input-derived vertical speed.
                    x = sample['filtered_world'][0]+sample['vx']*age if age <= .10 else sample['world'][0]
                    result['filtered_world'] = (x,sample['world'][1])
                    result['alignment_age_ms'] = age*1000
                    result['same_frame'] = frame_seq == sample['frame_seq']
                    return result
        return None


def scan_verified_name(frame, identity, part, roi, score_filter=None, allow_partial=False,
                       diagnostics=None,candidate_evidence=None):
    """One glyph match + one evidence check per candidate, shared by app/lab.

    Returns (feet_x, feet_y, score, complete, name_x, name_y).
    Partial glyphs require explicit permission; shared borders never prove identity.
    """
    if identity is None or identity.gray is None or part is None:
        if diagnostics:diagnostics.note('search','invalid_glyph_template')
        return []
    x,y,w,h = map(int,roi)
    crop = frame[y:y+h,x:x+w]
    if crop.size == 0: return []
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    _,_,template,off_x,off_y = part
    th,tw = template.shape[:2]
    fh,fw = frame.shape[:2]
    result = []
    if diagnostics:diagnostics.note('search','scan',roi=list(roi))
    def filter_scores(scores):
        _,best,_,point=cv2.minMaxLoc(scores)
        if score_filter is not None:score_filter(scores)
        if diagnostics and best>=.42 and scores[point[1],point[0]]<0:
            diagnostics.note('exclusion','ui_excluded_peak',nomination_score=float(best),
                             origin=(x+point[0]-identity.rect[0],y+point[1]-identity.rect[1]))
    for nx,ny,score in identity.peaks(gray,score_filter=filter_scores,diagnostics=diagnostics):
        nx,ny = x+nx,y+ny
        if nx<0 or ny<0 or nx+tw>fw or ny+th>fh:
            if diagnostics:diagnostics.note('verification','candidate_outside_frame',origin=(nx,ny))
            continue
        evidence=identity.assess(frame[ny:ny+th,nx:nx+tw],allow_partial=allow_partial)
        complete=evidence['complete']
        # Weak original-size proposals require the NEW strong structure path.
        accepted=evidence['accepted'] and (score>=.68 or evidence['strong_glyph'])
        feet=(round(nx+tw/2-off_x),round(ny+off_y))
        if diagnostics:diagnostics.note('verification','glyph_verified' if accepted else 'glyph_rejected',
                                       origin=(nx,ny),feet=feet,nomination_score=float(score),evidence=evidence)
        if accepted:
            if candidate_evidence is not None:candidate_evidence[(nx,ny)]=evidence
            confidence=max(float(score),evidence['glyph_score']) if evidence['strong_glyph'] else float(score)
            result.append((*feet,confidence,complete,nx,ny))
    return result
