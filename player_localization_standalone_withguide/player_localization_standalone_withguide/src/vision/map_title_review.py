"""Bound expensive map-title review after a noisy visual change."""

from __future__ import annotations

import cv2
import numpy as np


def stable_title_signature(crop, size=(160,40)):
    """Fingerprint text-bearing blue rows, not the icon or linked widgets.

    Header connected components can move their top edge when a cursor covers
    a widget. Normalize using the blue text-band's own rows before resizing.
    Keep the original fallback for sources with no recognizable minimap UI.
    """
    if crop is None or crop.size==0:return None
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    if crop.ndim==3 and crop.shape[1]>=100 and crop.shape[0]>=25:
        h,w=crop.shape[:2]
        left,right=round(w*.26),round(w*.90)
        hsv=cv2.cvtColor(crop[:,left:right],cv2.COLOR_BGR2HSV)
        blue=cv2.inRange(hsv,np.array([85,20,85],np.uint8),np.array([115,155,245],np.uint8))
        rows=np.flatnonzero((blue>0).mean(axis=1)>=.45)
        if len(rows)>=20:
            groups=np.split(rows,np.flatnonzero(np.diff(rows)>4)+1)
            band=max(groups,key=len)
            if len(band)>=20:
                # Compare white title glyphs, not low-contrast blue paint. After
                # removing borders/icons, luma-only mean differences can hide
                # a genuine same-length map-name change below the old threshold.
                text_hsv=hsv[int(band[0]):int(band[-1])+1]
                gray=cv2.inRange(text_hsv,np.array([0,0,215],np.uint8),np.array([179,45,255],np.uint8))
    return cv2.resize(gray,size,interpolation=cv2.INTER_AREA)


def startup_ocr_interval(failures: int, game_title_hint: bool = False) -> float:
    """Unrecognized capture sources must not keep OCR busy every 1.5 seconds."""
    limit = 3.0 if game_title_hint else 30.0
    return min(limit, 1.5 * 2 ** min(max(int(failures) - 1, 0), 5))


class MapTitleReviewGate:
    """A title-change burst has a hard deadline and cannot self-extend."""

    def __init__(self, review_sec: float = 4.0, cooldown_sec: float = 15.0) -> None:
        self.review_sec = float(review_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.review_until = 0.0
        self.cooldown_until = 0.0

    def observe(self, now: float, changed: bool, known_map: bool) -> bool:
        """Return true only when a new bounded review starts."""
        if not changed or not known_map:
            return False
        if now < self.review_until or now < self.cooldown_until:
            return False
        self.review_until = now + self.review_sec
        self.cooldown_until = self.review_until + self.cooldown_sec
        return True

    def active(self, now: float) -> bool:
        return now < self.review_until

    def same_map(self, now: float) -> None:
        """A resolved current-map title is visual noise, not a map change."""
        self.review_until = 0.0
        self.cooldown_until = now + self.cooldown_sec

    def map_changed(self, now: float) -> None:
        self.review_until = 0.0
        # Allow a rapid follow-up transition without the noise cooldown.
        self.cooldown_until = now + 1.0
