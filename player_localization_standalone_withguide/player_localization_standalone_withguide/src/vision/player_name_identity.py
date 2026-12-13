"""Name glyph evidence independent of animated/shared nameplate decoration."""
import cv2
import numpy as np


class NameplateIdentity:
    def __init__(self, template):
        self.gray = None
        self.polarity = 'bright'
        self.template_shape = template.shape[:2]
        h, w = template.shape[:2]
        # Do not reinterpret old whole-body/medal calibrations as text.
        if template.ndim != 3 or h > 55 or w < 48 or w < h * 2:
            return
        hsv = cv2.cvtColor(template, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 160)).astype(np.uint8)
        border_x, border_y = max(2, w // 10), max(1, h // 8)
        white[:, :border_x] = white[:, -border_x:] = 0
        white[:border_y] = white[-border_y:] = 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(white, 8)
        keep = np.zeros(count, dtype=bool)
        for i in range(1, count):
            _, _, cw, ch, area = stats[i]
            keep[i] = area >= 3 and ch >= 3 and cw <= ch * 2.5
        pixels = keep[labels]
        ys, xs = np.where(pixels)
        valid_bright = keep.sum() >= 4 and len(xs) >= 25 and xs.max() - xs.min() >= w * .40
        dark_pixels = self.dark_glyph_row(template)
        # Prefer the actual upper dark name over a lower WHITE medal/title.
        # Keep the established bright-name path unchanged otherwise.
        use_dark = dark_pixels is not None and (not valid_bright or
            np.where(dark_pixels)[0].max()+2 < ys.min())
        if use_dark:
            pixels = dark_pixels
            self.polarity = 'dark'
            ys, xs = np.where(pixels)
        elif not valid_bright:
            return
        x1, y1 = max(0, int(xs.min())-2), max(0, int(ys.min())-2)
        x2, y2 = min(w, int(xs.max())+3), min(h, int(ys.max())+3)
        self.rect = (x1, y1, x2-x1, y2-y1)
        self.gray = cv2.cvtColor(template[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        self.white = pixels[y1:y2, x1:x2]
        self.strokes = self.stroke_image(self.gray)

    @staticmethod
    def dark_glyph_row(template):
        h,w = template.shape[:2]
        gray = cv2.cvtColor(template,cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(template,cv2.COLOR_BGR2HSV)
        background = cv2.GaussianBlur(gray,(11,7),0).astype(np.float32)
        dark = ((gray<110)&(background-gray>12)).astype(np.uint8)
        bx,by = max(2,w//10),max(1,min(3,h//8))
        dark[:,:bx]=dark[:,-bx:]=0
        dark[:by]=dark[-by:]=0
        count,labels,stats,_ = cv2.connectedComponentsWithStats(dark,8)
        candidates = []
        for i in range(1,count):
            x,y,cw,ch,area = map(int,stats[i])
            if not (area>=4 and 5<=ch<=24 and 2<=cw<=ch*2.5 and area<=cw*ch*.85):
                continue
            component = (labels==i).astype(np.uint8)
            ring = cv2.dilate(component,np.ones((5,5),np.uint8)) & (labels==0).astype(np.uint8)
            # Aligned hair/scenery fragments aren't automatically name glyphs.
            around = ring!=0
            if np.count_nonzero(around)<10:
                continue
            bright = (gray[around]>=145)&(hsv[:,:,1][around]<190)&(hsv[:,:,2][around]>155)
            if float(bright.mean())<.70:
                continue
            colours = template[around][bright].astype(np.float32)
            median = np.median(colours,axis=0)
            if float(np.median(np.max(np.abs(colours-median),axis=1)))>24:
                continue
            candidates.append((i,x,y,cw,ch,area))
        rows = []
        for seed in candidates:
            cy = seed[2]+seed[4]/2
            row = [c for c in candidates if abs(c[2]+c[4]/2-cy)<=max(2.5,min(c[4],seed[4])*.30)]
            if len(row)<4:
                continue
            mask = np.isin(labels,[c[0] for c in row])
            yy,xx = np.where(mask)
            if len(xx)<25 or xx.max()-xx.min()<w*.40 or yy.max()-yy.min()>24:
                continue
            rows.append((int(yy.min()),-len(xx),mask))
        if not rows:
            return None
        # Never pool name and medal/title rows to satisfy the glyph count.
        return min(rows,key=lambda r:(r[0],r[1]))[2]

    def observed_ink(self,crop):
        if self.polarity=='dark':
            return cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)<135
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        return (hsv[:,:,1]<200)&(hsv[:,:,2]>145)

    @staticmethod
    def stroke_image(gray):
        # Signed local contrast removes slow-changing plate/background colour.
        # Preserve bright AND dark stroke sides: solid glow is not a glyph.
        source=gray.astype(np.float32)
        return source-cv2.GaussianBlur(source,(5,5),0)

    @staticmethod
    def correlation(current,reference):
        if np.std(current)<2 or np.std(reference)<2:return -1.
        value=float(cv2.matchTemplate(current,reference,cv2.TM_CCOEFF_NORMED)[0,0])
        return value if np.isfinite(value) else -1.

    def assess(self,patch,allow_partial=False):
        """Return independent glyph evidence; half a name is never complete."""
        result=dict(accepted=False,complete=False,strong_glyph=False,reason='invalid_patch')
        if self.gray is None:
            return dict(result,accepted=True,reason='legacy_no_glyph_template')
        x,y,w,h=self.rect
        crop=patch[y:y+h,x:x+w]
        if crop.shape[:2]!=self.gray.shape or crop.ndim!=3:return result
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        observed=self.observed_ink(crop)
        overlap=float(observed[self.white].mean())
        gray_score=self.correlation(gray,self.gray)
        strokes=self.stroke_image(gray)
        glyph_score=self.correlation(strokes,self.strokes)
        blocks=[]
        for left,right in ((0,w//3),(w//3,2*w//3),(2*w//3,w)):
            blocks.append(self.correlation(strokes[:,left:right],self.strokes[:,left:right]))
        sign = -1. if self.polarity=='dark' else 1.
        ink_contrast=float((sign*strokes[self.white]>5.).mean())
        strong=(glyph_score>=.88 and min(blocks)>=.80 and overlap>=.75 and ink_contrast>=.65)
        complete=(gray_score>=.68 and np.std(gray)>=8 and overlap>=.65) or strong
        if self.polarity=='dark':
            # Flat light backgrounds make whole-gray correlation permissive:
            # a similar name must still agree in all three glyph sections.
            complete=strong
        partial=False
        if not complete and allow_partial and w>=60:
            for left,right in ((0,w//2),(w//2,w)):
                ink=self.white[:,left:right]
                if ink.sum()>=12 and self.correlation(gray[:,left:right],self.gray[:,left:right])>=.88 \
                        and float(observed[:,left:right][ink].mean())>=.65:
                    partial=True
        return dict(accepted=bool(complete or partial),complete=bool(complete),strong_glyph=bool(strong),
                    reason='complete_glyph' if strong else 'complete_gray' if complete else
                           'trusted_partial' if partial else 'insufficient_ink' if overlap<.65 else 'glyph_mismatch',
                    gray_score=gray_score,glyph_score=glyph_score,block_scores=blocks,
                    ink_overlap=overlap,ink_contrast=ink_contrast,polarity=self.polarity)

    def evidence(self, patch, allow_partial=False):
        return self.assess(patch,allow_partial)['accepted']

    def peaks(self, gray, limit=3, score_filter=None, diagnostics=None):
        if self.gray is None or any(a < b for a, b in zip(gray.shape, self.gray.shape)):
            if diagnostics:diagnostics.note('nomination','search_smaller_than_glyph')
            return []
        scores = cv2.matchTemplate(gray, self.gray, cv2.TM_CCOEFF_NORMED)
        if score_filter is not None:
            score_filter(scores)
        results = [];best=float(cv2.minMaxLoc(scores)[1])
        for _ in range(limit):
            _, score, _, point = cv2.minMaxLoc(scores)
            if score < .68:
                break
            results.append((point[0]-self.rect[0], point[1]-self.rect[1], score))
            px, py = point
            cv2.rectangle(scores, (max(0, px-8), max(0, py-4)),
                          (px+8, py+4), -1, -1)
        # Extra structure correlation is bounded to small ROIs. A full-screen
        # rescue keeps ONE original-size map, then verifies weak nominations.
        if best<.94 and gray.size<=200000:
            structure=cv2.matchTemplate(self.stroke_image(gray),self.strokes,cv2.TM_CCOEFF_NORMED)
            if score_filter is not None:score_filter(structure)
            for _ in range(limit):
                _,score,_,point=cv2.minMaxLoc(structure)
                if not np.isfinite(score) or score<.88:break
                candidate=(point[0]-self.rect[0],point[1]-self.rect[1],float(score))
                if not any(abs(candidate[0]-r[0])<=2 and abs(candidate[1]-r[1])<=2 for r in results):
                    results.append(candidate)
                cv2.rectangle(structure,(max(0,point[0]-8),max(0,point[1]-4)),
                              (point[0]+8,point[1]+4),-1,-1)
        elif not results:
            # These are proposals, NOT a lower identity acceptance threshold.
            for _ in range(limit):
                _,score,_,point=cv2.minMaxLoc(scores)
                if not np.isfinite(score) or score<.42:break
                results.append((point[0]-self.rect[0],point[1]-self.rect[1],float(score)))
                cv2.rectangle(scores,(max(0,point[0]-8),max(0,point[1]-4)),
                              (point[0]+8,point[1]+4),-1,-1)
        if diagnostics:diagnostics.note('nomination','glyph_candidates' if results else 'no_glyph_peak',
                                        gray_peak=best,candidates=len(results),roi_shape=list(gray.shape))
        return results

    def occluded_near(self, frame, origin, radius=16):
        """Two separated glyph ends at ONE body-nominated name origin.

        Not standalone identity: callers must verify costume geometry and a
        fresh yellow/camera prior. Shared decoration is never searched here.
        """
        if self.gray is None: return []
        gx,gy,w,h = self.rect
        if w < 60 or h < 14: return []
        th,tw = self.template_shape
        fh,fw = frame.shape[:2]
        nx,ny = origin
        x1,x2 = max(0,round(nx)-radius),min(fw-tw,round(nx)+radius)
        y1,y2 = max(0,round(ny)-radius),min(fh-th,round(ny)+radius)
        if x2<x1 or y2<y1: return []
        bw,bh = w//3,h//2
        gray = cv2.cvtColor(frame[y1:y2+th,x1:x2+tw],cv2.COLOR_BGR2GRAY)
        candidates = {}
        for sy in (0,h-bh):
            maps = []
            for sx in (0,w-bw):
                ref=self.gray[sy:sy+bh,sx:sx+bw]
                ink=self.white[sy:sy+bh,sx:sx+bw]
                if ink.sum()<12 or np.std(ref)<8: break
                crop=gray[gy+sy:gy+sy+bh+y2-y1,gx+sx:gx+sx+bw+x2-x1]
                maps.append(cv2.matchTemplate(crop,ref,cv2.TM_CCOEFF_NORMED))
            if len(maps)!=2: continue
            scores=np.minimum(maps[0],maps[1])
            for _ in range(2):
                _,score,_,loc=cv2.minMaxLoc(scores)
                if not np.isfinite(score) or score<.90: break
                xx,yy=x1+loc[0],y1+loc[1]
                agree=True
                for sx in (0,w-bw):
                    patch=frame[yy+gy+sy:yy+gy+sy+bh,xx+gx+sx:xx+gx+sx+bw]
                    bright=self.observed_ink(patch)
                    ink=self.white[sy:sy+bh,sx:sx+bw]
                    if float(bright[ink].mean())<.65: agree=False
                if agree: candidates[(xx,yy)]=max(score,candidates.get((xx,yy),-1.))
                cv2.rectangle(scores,(max(0,loc[0]-3),max(0,loc[1]-3)),(loc[0]+3,loc[1]+3),-1,-1)
        return [(x,y,float(v)) for (x,y),v in sorted(candidates.items(),key=lambda p:-p[1])]
