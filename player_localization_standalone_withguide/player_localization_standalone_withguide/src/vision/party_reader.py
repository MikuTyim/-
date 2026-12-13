"""Color/outline party-row detector; no OCR or full-frame template scan."""
from dataclasses import dataclass
import cv2
import numpy as np
import math


def resolve_party_roi(shape, roi):
    if not roi or len(shape)<2: return None
    fh, fw = shape[:2]
    try:
        if all(k in roi for k in ('nx','ny','nw','nh')):
            values = [float(roi[k])*size for k,size in zip(('nx','ny','nw','nh'),(fw,fh,fw,fh))]
        else:
            sx,sy=fw/float(roi.get('frame_w',fw)),fh/float(roi.get('frame_h',fh))
            values=[float(roi[k])*scale for k,scale in zip(('x','y','w','h'),(sx,sy,sx,sy))]
        if any(not math.isfinite(v) for v in values): return None
        x,y,w,h=map(round,values)
    except (TypeError,ValueError,KeyError,ZeroDivisionError): return None
    if x<0 or y<0 or x+w>fw or y+h>fh or w<40 or h<8: return None
    return x,y,w,h


@dataclass(frozen=True)
class PartyReading:
    present: bool = False
    members: int = 0
    red_bars: int = 0
    boxes: tuple = ()


def read_party(frame, roi) -> PartyReading:
    if frame is None or not roi:
        return PartyReading()
    rect = resolve_party_roi(frame.shape, roi)
    if rect is None:
        return PartyReading()
    rx, ry, rw, rh = rect
    image = frame[ry:ry+rh, rx:rx+rw]
    if image.size == 0:
        return PartyReading()
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Downscaled clients blend a one-pixel white border with the red fill.
    # Keep that anti-aliased outline; geometry and red core reject plain text.
    white = cv2.inRange(hsv, (0, 0, 140), (180, 160, 255))
    red = ((hsv[:,:,0] <= 12) | (hsv[:,:,0] >= 168)) & (hsv[:,:,1] > 110) & (hsv[:,:,2] > 85)
    contours, _ = cv2.findContours(white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # Select the whole list including names; the health bars are on its right.
        if x < rw*.35 or not 4 <= h <= max(24, rh*.15) or w < max(24, rw*.18) or w/h < 3.5:
            continue
        outline = white[y:y+h, x:x+w]
        if np.mean(np.any(outline[:2] > 0,axis=0)) < .7 or np.mean(np.any(outline[-2:] > 0,axis=0)) < .7:
            continue
        core = red[y+1:y+h-1, x+1:x+w-1]
        red_hit = bool(core.size and np.count_nonzero(core) >= max(3, (h-2)*2))
        candidates.append((x, y, w, h, red_hit))
    # Ignore inner contours and select a vertical group with a shared bar axis/width.
    unique = []
    for box in sorted(candidates, key=lambda b: b[3]):
        if not any(abs((box[0]+box[2]/2)-(b[0]+b[2]/2)) <= max(3,b[2]*.08)
                   and abs((box[1]+box[3]/2)-(b[1]+b[3]/2)) <= max(2,max(b[3],box[3])*.8) for b in unique):
            unique.append(box)
    groups = []
    for anchor in unique:
        aligned = sorted((b for b in unique if abs(b[0]-anchor[0]) <= max(3, anchor[2]*.08)
                          and abs(b[2]-anchor[2]) <= max(4, anchor[2]*.12)), key=lambda b:b[1])
        group = []
        for box in aligned:
            if group and box[1]-group[-1][1] > 5*max(box[3], group[-1][3]):
                groups.append(group); group = []
            group.append(box)
        if group: groups.append(group)
    best = max(groups, key=lambda g:(len(g), sum(b[4] for b in g)), default=[])
    # A border alone is not proof of the party panel. At least one real red bar
    # is required; exhausted rows alongside it still count as listed members.
    reds = sum(b[4] for b in best)
    if not reds:
        return PartyReading()
    boxes = tuple((rx+x, ry+y, w, h) for x,y,w,h,_ in best)
    return PartyReading(True, len(best), reds, boxes)
