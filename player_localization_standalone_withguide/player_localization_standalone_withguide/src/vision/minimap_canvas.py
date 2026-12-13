"""Alpha-aware WZ artwork checks shared by minimap detection and scroll mapping."""
import cv2
import numpy as np


def visible_artwork_mask(crop, scale=1.0):
    if crop.ndim == 3:
        hue, sat, val = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
        colored = (((hue < 37) | (hue > 168) | ((hue > 80) & (hue < 130)))
                   & (sat > 100) & (val > 140))
        # Colour alone cannot distinguish markers from map artwork: orange
        # rocks in East Rocky Mountain V were almost entirely erased, leaving
        # only 673 of 9084 opaque pixels for verification. Player/portal cores
        # are compact components; large coloured terrain and thin platform
        # lines must remain as evidence. Bound dimensions by UI display scale,
        # not map IDs, and preserve the strict artwork acceptance threshold.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            colored.astype(np.uint8), connectivity=8)
        widths = stats[:, cv2.CC_STAT_WIDTH]
        heights = stats[:, cv2.CC_STAT_HEIGHT]
        maximum = max(4, round(14 * scale))
        eligible = ((widths <= maximum) & (heights <= maximum)
                    & (stats[:, cv2.CC_STAT_AREA] >= 2)
                    & (np.minimum(widths, heights) >= .30 * np.maximum(widths, heights)))
        eligible[0] = False
        colored = eligible[labels]
    else:
        # Coordinate conversion also accepts legacy gray-only callers. Bright
        # marker cores are safe to exclude; alpha still removes live scenery.
        # Without hue, dilation would also grow bright transparent scenery into
        # the sparse artwork and erase it. Exclude only the bright cores here.
        return crop <= 180
    radius = max(1, round(2*scale))
    excluded = cv2.dilate(colored.astype(np.uint8),
                         np.ones((2*radius+1, 2*radius+1), np.uint8))
    return excluded == 0


def opaque_canvas_score(crop, background, opaque, scale=1.0):
    """Verify enough distributed, high-contrast artwork, not transparent area."""
    if opaque is None or crop.shape[:2] != background.shape or opaque.shape != background.shape:
        return None
    keep = (opaque != 0) & visible_artwork_mask(crop, scale)
    # Fractional UI scaling can blend the outermost canvas pixel with its
    # bright frame. On dark maps that ONE row/column dominates covariance.
    # Keep support, contrast and correlation gates; exclude frame rasterization.
    keep[0, :] = keep[-1, :] = False
    keep[:, 0] = keep[:, -1] = False
    count = int(np.count_nonzero(keep))
    # Sparse maps must not fail solely because most of their canvas is alpha.
    # Retain absolute support, surviving-artwork, extent and contrast gates.
    if count < max(128, np.count_nonzero(opaque)*.40):
        return None
    _, _, width, height = cv2.boundingRect(keep.astype(np.uint8))
    # A scrolling viewport can legitimately contain artwork on only one side
    # (Damp Forest). Measure coverage against the WZ artwork actually present
    # in this viewport, not its transparent margins. Surviving support and the
    # strict correlation/contrast gates still apply.
    _, _, artwork_w, _ = cv2.boundingRect((opaque != 0).astype(np.uint8))
    # Retain the viewport-height floor: a few matching bottom rows cannot
    # establish the full viewport, even if they are the only opaque rows.
    if width < artwork_w*.60 or height < background.shape[0]*.20:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    a, b = background[keep].astype(np.float32), gray[keep].astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    if min(float(np.std(a)), float(np.std(b))) < 8:
        # Large uniform black/opaque areas dilute global variance. Verify
        # contrast on distributed TERRAIN edges, never on live marker colours.
        gradient=cv2.morphologyEx(background,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
        terrain=(opaque!=0)&(gradient>=8)
        informative=keep&terrain
        if np.count_nonzero(informative)<max(128,np.count_nonzero(terrain)*.40):return None
        _,_,iw,ih=cv2.boundingRect(informative.astype(np.uint8))
        if iw<artwork_w*.60 or ih<background.shape[0]*.20:return None
        if min(float(np.std(background[informative])),float(np.std(gray[informative])))<8:return None
    return float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)))


def match_opaque_viewport(crop, background, opaque, scale=1.0):
    """Find a cropped viewport's canvas offset with a moving alpha mask.

    Six small correlations compute normalized covariance at every offset,
    intersecting WZ alpha with the screen's marker mask. A single OpenCV mask
    cannot do this: the WZ mask moves relative to a scrolling screen crop.
    Candidate peaks still undergo the same strict >=.82 artwork verification.
    """
    if opaque is None or opaque.shape != background.shape or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if h > background.shape[0] or w > background.shape[1] or min(h, w) < 20:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # Keep the usual scrolling map cheap: a conventional peak may propose an
    # offset, but only a strong alpha-aware verification can accept it. Sparse
    # or changing transparent scenery falls through to the exact moving-mask
    # correlations below, rather than lowering the acceptance threshold.
    response = cv2.matchTemplate(background, gray, cv2.TM_CCOEFF_NORMED)
    _, raw_score, _, (px, py) = cv2.minMaxLoc(response)
    if np.isfinite(raw_score) and raw_score >= .55:
        score = opaque_canvas_score(crop, background[py:py+h,px:px+w],
                                    opaque[py:py+h,px:px+w], scale)
        if score is not None and score >= .88:
            return score, (px, py)
    a = background.astype(np.float32)
    m = (opaque != 0).astype(np.float32)
    b = gray.astype(np.float32)
    k = visible_artwork_mask(crop, scale).astype(np.float32)
    def corr(image, template):
        return cv2.matchTemplate(image, template, cv2.TM_CCORR).astype(np.float64)
    n = corr(m, k)
    sa, sb = corr(a*m, k), corr(m, b*k)
    aa, bb, ab = corr(a*a*m, k), corr(m, b*b*k), corr(a*m, b*k)
    safe_n = np.maximum(n, 1)
    va, vb = np.maximum(aa-sa*sa/safe_n, 0), np.maximum(bb-sb*sb/safe_n, 0)
    den = np.sqrt(va*vb)
    scores = np.full(n.shape, -1., np.float64)
    # This is proposal generation only. Every candidate still passes the
    # distributed-artwork contrast gate and unchanged >=.82 final correlation.
    valid = (n >= 128) & (va >= n) & (vb >= n) & (den > 0)
    np.divide(ab-sa*sb/safe_n, den, out=scores, where=valid)
    scores[~np.isfinite(scores)] = -1
    for _ in range(3):
        _, proposal, _, (x, y) = cv2.minMaxLoc(scores)
        if proposal < .82:
            break
        score = opaque_canvas_score(crop, background[y:y+h,x:x+w], opaque[y:y+h,x:x+w], scale)
        if score is not None and score >= .82:
            return score, (x, y)
        scores[max(0,y-1):y+2,max(0,x-1):x+2] = -1
    return None
