"""Cross-check screen localization against fresh minimap measurements."""
import math
import time

import cv2
import numpy as np


class BackgroundMotion:
    """Sparse, small-image background flow; never use the player as a camera sensor."""
    def __init__(self, *, resize_mode='two_stage'):
        self._validate_resize_mode(resize_mode)
        self.resize_mode = resize_mode
        self.reset()

    @staticmethod
    def _validate_resize_mode(mode):
        if not isinstance(mode, str) or mode not in ('area', 'two_stage'):
            raise ValueError('Unknown background-flow resize mode')

    def set_resize_mode(self, mode):
        self._validate_resize_mode(mode)
        if mode != self.resize_mode:
            epoch = self.epoch
            self.resize_mode = mode
            self.reset()
            # Different reducers have different pixels. Never bridge their
            # references or reuse pre-switch camera velocity/offset evidence.
            self.epoch = epoch + 1

    def reset(self):
        self.previous = None
        self.previous_mask = None
        self.key = None
        self.at = 0.0
        self.offset = np.zeros(2, dtype=np.float64)
        self.epoch = 0
        self.valid = False
        self.quality = 0.
        self.last_timings_ms = {}
        self.last_resize_method = 'waiting'

    def _resize_gray(self, frame, size):
        fh, fw = frame.shape[:2]
        self.last_resize_method = 'area'
        if self.resize_mode == 'two_stage' and fw >= size[0]*3 and fh >= size[1]*3:
            # An integer half-size area pass uses OpenCV's fast reduction path;
            # the second area pass keeps the ORIGINAL final size and scale.
            frame = cv2.resize(frame, (fw//2, fh//2), interpolation=cv2.INTER_AREA)
            self.last_resize_method = 'two_stage'
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    def observe(self, frame, regions, now, map_id):
        fh, fw = frame.shape[:2]
        scale = min(1., 256. / fw)
        self.last_timings_ms = {}
        started = time.perf_counter_ns()
        gray = self._resize_gray(frame, (max(1,round(fw*scale)), max(1,round(fh*scale))))
        self.last_timings_ms['background_resize'] = (time.perf_counter_ns()-started)/1e6
        mask = np.full(gray.shape, 255, np.uint8)
        # Static screen UI (minimap/header/bottom HUD) cannot vote for camera motion.
        mask[:round(gray.shape[0]*.23)] = 0
        mask[round(gray.shape[0]*.83):] = 0
        for x, y, w, h in regions:
            cv2.rectangle(mask, (round(x*scale), round(y*scale)),
                          (round((x+w)*scale), round((y+h)*scale)), 0, -1)
        key = (map_id, fh, fw)
        self.quality = 0.
        if self.previous is None or key != self.key or not 0 <= now-self.at <= .4:
            self.epoch += 1
            self.offset[:] = 0
            self.valid = False
        else:
            started = time.perf_counter_ns()
            points = cv2.goodFeaturesToTrack(self.previous, 48, .04, 8, mask=self.previous_mask)
            self.last_timings_ms['background_corners'] = (time.perf_counter_ns()-started)/1e6
            self.valid = False
            if points is not None and len(points) >= 12:
                started = time.perf_counter_ns()
                moved, status, error = cv2.calcOpticalFlowPyrLK(
                    self.previous, gray, points, None, winSize=(11, 11), maxLevel=2)
                self.last_timings_ms['background_track'] = (time.perf_counter_ns()-started)/1e6
                if moved is not None and status is not None:
                    old, new = points.reshape(-1, 2), moved.reshape(-1, 2)
                    good = status.ravel().astype(bool) & np.isfinite(new).all(axis=1)
                    if error is not None:
                        good &= error.ravel() < 25
                    safe_new = np.nan_to_num(new, nan=-1., posinf=-1., neginf=-1.)
                    ix, iy = np.rint(safe_new[:, 0]).astype(int), np.rint(safe_new[:, 1]).astype(int)
                    good &= (ix >= 0) & (ix < mask.shape[1]) & (iy >= 0) & (iy < mask.shape[0])
                    good &= mask[np.clip(iy, 0, mask.shape[0]-1), np.clip(ix, 0, mask.shape[1]-1)] > 0
                    shifts = new[good] - old[good]
                    if len(shifts) >= 12:
                        median = np.median(shifts, axis=0)
                        inliers = np.linalg.norm(shifts-median, axis=1) <= 1.2
                        sites = old[good][inliers]
                        cells = {(int(p[0]*3/gray.shape[1]), int(p[1]*3/gray.shape[0])) for p in sites}
                        if inliers.sum() >= 12 and inliers.mean() >= .7 and len(cells) >= 4:
                            shift = np.median(shifts[inliers], axis=0) / scale
                            if np.linalg.norm(shift) <= max(100., fw*.12):
                                self.offset += shift
                                self.valid = True
                                self.quality = float(inliers.mean()*min(1.,len(cells)/6.))
            if not self.valid:
                # Do not silently bridge unknown camera motion with an old offset.
                self.epoch += 1
                self.offset[:] = 0
        self.previous, self.previous_mask = gray, mask
        self.key, self.at = key, now
        return tuple(self.offset), self.epoch, self.valid


class MinimapPlayerGuard:
    def __init__(self):
        self.anchor = None
        self.anchor_camera = (0., 0.)
        self.anchor_epoch = 0
        self.anchor_at = 0.
        self.anchor_strong = False
        self.pending = None
        self.last_decision = None
        self.latest = None
        self.teleport_at = 0.
        self.uncertain = False
        self.anchor_basis = None
        self.latest_basis = None

    def reset(self):
        self.__init__()

    def expected(self, context):
        if (self.uncertain or context.get('camera_epoch', 0) != self.anchor_epoch
                or context.get('world_basis') != self.anchor_basis):
            return None  # A missing camera transform is not a zero transform.
        screen, world, _ = self.anchor
        camera = context.get('camera_offset', (0., 0.))
        same_camera = context.get('camera_epoch', 0) == self.anchor_epoch
        scale = float(context.get('world_screen_scale', 1.))
        return tuple(screen[i] + (context['world'][i]-world[i])*scale
                     + (camera[i]-self.anchor_camera[i] if same_camera else 0.) for i in (0, 1))

    def note_teleport(self, context, now):
        at = float((context or {}).get('teleport_at', 0.) or 0.)
        if at <= self.teleport_at:
            return False
        self.teleport_at = at
        if self.anchor is None or not 0 <= now-at <= .8:
            return False
        # A command is NOT proof of movement. Reconfirm even a failed teleport
        # at its old location; never manufacture the destination from the key.
        self.uncertain = True
        self.pending = None
        return True

    def can_recover_name(self, context, now):
        if not self.fresh(context, now) or self.anchor is None:
            return False
        _, world, map_id = self.anchor
        moved = any(abs(context['world'][i]-world[i]) > max(1., context.get('steps',(0,0))[i])
                    for i in (0,1))
        return context.get('map_id') == map_id and (self.uncertain or
                context.get('world_basis') != self.anchor_basis or
                (moved and context.get('camera_epoch',0) != self.anchor_epoch))

    def note_motion_gap(self, context, now):
        # Also covers manual teleports: fresh yellow movement plus a broken
        # camera basis means cached screen coordinates are no longer usable.
        if self.uncertain or not self.can_recover_name(context,now):
            return False
        self.uncertain = True
        self.pending = None
        return True

    @staticmethod
    def fresh(context, now):
        return bool(context and context.get('fresh') and context.get('world') is not None
                    and 0 <= now-context.get('observed_at', 0) <= .25)

    @staticmethod
    def recovery_gap_limit(context):
        # Low-rate localization must still be able to collect three real votes.
        return max(.25,min(2.,float((context or {}).get('player_measure_period_sec',0))*1.75))

    def accepts(self, screen, context, now, frame_width):
        if not self.fresh(context, now) or self.anchor is None:
            return True
        old_screen, old_world, old_map = self.anchor
        if context.get('map_id') != old_map:
            return True
        steps = context.get('steps', (0, 0))
        # One minimap pixel represents a map-dependent world interval, not 15px.
        scale = frame_width / 1366.
        tolerances = [max(24.*scale, 2.*max(1., s)) for s in steps]
        expected = self.expected(context)
        if expected is None:
            # Small stationary jitter can still be checked locally, but world
            # displacement cannot be projected across a broken camera basis.
            stationary = all(abs(context['world'][i]-old_world[i]) <= max(1., steps[i]*.5)
                             for i in (0,1))
            accepted = not self.uncertain and stationary and all(
                abs(screen[i]-old_screen[i]) <= tolerances[i] for i in (0,1))
        else:
            accepted = all(abs(screen[i]-expected[i]) <= tolerances[i] for i in (0, 1))
        self.last_decision = dict(anchor=old_screen, anchor_world=old_world, candidate=tuple(screen),
                                  expected=expected, residual=(tuple(screen[i]-expected[i] for i in (0,1))
                                                             if expected is not None else None),
                                  teleport_at=self.teleport_at, uncertain=self.uncertain,
                                  camera=context.get('camera_offset', (0.,0.)),
                                  camera_valid=context.get('camera_valid', False),
                                  camera_epochs=(self.anchor_epoch,context.get('camera_epoch',0)))
        return accepted

    def confirm(self, screen, context, now, strong=False, force=False):
        if not self.fresh(context, now):
            return
        self.latest = (tuple(screen), tuple(context['world']),
                       tuple(context.get('camera_offset',(0.,0.))),
                       context.get('camera_epoch',0), context.get('map_id'))
        self.latest_basis = context.get('world_basis')
        if self.anchor is not None and not force:
            _, old_world, old_map = self.anchor
            steps = context.get('steps', (0, 0))
            if old_map == context.get('map_id') and all(
                    abs(context['world'][i]-old_world[i]) <= max(1., steps[i]*.5) for i in (0, 1)):
                if strong:
                    self.anchor_strong = True
                    if context.get('camera_valid',False) and context.get('camera_epoch',0) != self.anchor_epoch:
                        # A recovered camera reference may replace its coordinate
                        # basis only after actual independent identity verification.
                        self.anchor = (tuple(screen),tuple(context['world']),context.get('map_id'))
                        self.anchor_camera = tuple(context.get('camera_offset',(0.,0.)))
                        self.anchor_epoch = context.get('camera_epoch',0)
                return  # Never ratchet a stationary anchor towards another player.
        self.anchor = (tuple(screen), tuple(context['world']), context.get('map_id'))
        self.anchor_camera = tuple(context.get('camera_offset', (0., 0.)))
        self.anchor_epoch = context.get('camera_epoch', 0)
        self.anchor_at, self.anchor_strong = now, strong
        self.anchor_basis = context.get('world_basis')
        self.pending = None
        self.uncertain = False

    def recovery_candidate(self, screen, context, now, strong, name_only=False, unique_glyph=False):
        """Three independent real observations, never history votes, rebuild a bad anchor."""
        if not strong or not self.fresh(context, now) or self.anchor is None:
            self.pending = None
            return False
        _, world, map_id = self.anchor
        steps = context.get('steps', (0,0))
        moved = any(abs(context['world'][i]-world[i]) > max(1., steps[i]) for i in (0,1))
        # A stationary, trusted identity cannot be taken over by a second person.
        eligible = (self.uncertain or not self.anchor_strong or moved
                    or (context.get('camera_valid',False)
                        and context.get('camera_epoch',0) != self.anchor_epoch))
        if name_only:
            eligible = self.can_recover_name(context, now)
        if unique_glyph:
            # A globally unique COMPLETE saved name is stronger identity than
            # shared costume/nameplate decoration. It may repair a drifting
            # world/camera projection even without a camera epoch change.
            eligible = True
        if not eligible or (not self.uncertain and now-self.anchor_at < .35) or context.get('map_id') != map_id:
            self.pending = None
            return False
        self.uncertain = True
        count = 1
        if self.pending is not None:
            previous, old_context, at, count = self.pending
            camera_known = (context.get('camera_epoch',0) == old_context.get('camera_epoch',0)
                            and context.get('world_basis') == old_context.get('world_basis'))
            scale = float(context.get('world_screen_scale',1.))
            if camera_known:
                expected = [previous[i] + (context['world'][i]-old_context['world'][i])*scale
                            + context.get('camera_offset',(0,0))[i]-old_context.get('camera_offset',(0,0))[i]
                            for i in (0,1)]
                tolerances = [max(12.,steps[i]*1.5) for i in (0,1)]
            else:
                # Confirm actual observations, not an invented cross-epoch
                # transform. A stable on-screen name survives repeated LK resets.
                expected = previous
                tolerances = [max(32.,steps[i]*2) for i in (0,1)]
            coherent = 0 <= now-at <= self.recovery_gap_limit(context) and all(abs(screen[i]-expected[i]) <= tolerances[i] for i in (0,1))
            if unique_glyph and old_context.get('_unique_glyph',False):
                # Do not force three real identity observations to agree with
                # the very transform being rebuilt. Require local screen
                # continuity instead; jumps/ambiguity restart the sequence.
                coherent |= (0 < now-at <= self.recovery_gap_limit(context) and
                             all(abs(screen[i]-previous[i]) <= max(32.,steps[i]*2)
                                 for i in (0,1)))
            if unique_glyph != old_context.get('_unique_glyph',False) or (unique_glyph and now<=at):
                coherent = False
            count = count+1 if coherent else 1
        self.pending = (tuple(screen), dict(context,_unique_glyph=unique_glyph), now, count)
        return count >= 3

    def retained_screen(self, context, now):
        if self.uncertain or self.latest is None or not self.fresh(context, now):
            return None
        screen, world, camera, epoch, map_id = self.latest
        if (context.get('map_id') != map_id or context.get('camera_epoch',0) != epoch
                or context.get('world_basis') != self.latest_basis):
            return None
        scale = float(context.get('world_screen_scale',1.))
        current_camera = context.get('camera_offset',(0.,0.))
        return tuple(round(screen[i] + (context['world'][i]-world[i])*scale
                           + (current_camera[i]-camera[i]
                              if context.get('camera_epoch',0) == epoch else 0.)) for i in (0,1))


def name_recovery_evidence(patch, template):
    """Independent, distributed saved-name evidence for discontinuity recovery.

    The ordinary full-name matcher/thresholds remain unchanged. Pet/attack
    occlusion may hide a quadrant, but two diagonally separated broad regions
    must still match the SAME candidate, in both texture and color.
    """
    if patch is None or template is None or patch.shape != template.shape:
        return False
    h,w = template.shape[:2]
    if h < 16 or w < 40:
        return False
    border = max(1,min(3,h//10,w//10))
    verified = set()
    for row,(y1,y2) in enumerate(((border,h//2-border),(h//2+border,h-border))):
        for col,(x1,x2) in enumerate(((border,w//2),(w//2,w-border))):
            ref = template[y1:y2,x1:x2]
            current = patch[y1:y2,x1:x2]
            gray = cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY) if ref.ndim == 3 else ref
            current_gray = cv2.cvtColor(current,cv2.COLOR_BGR2GRAY) if current.ndim == 3 else current
            if np.std(gray) < 12:
                continue
            score = float(cv2.matchTemplate(current_gray,gray,cv2.TM_CCOEFF_NORMED)[0,0])
            color_error = float(np.abs(current.astype(np.float32)-ref.astype(np.float32)).mean())
            if math.isfinite(score) and score >= .90 and color_error <= 30:
                verified.add((row,col))
    return any((1-row,1-col) in verified for row,col in verified)


def wall_nametag_candidates(frame, full_part, context, regions, score_mask, now, previous=None):
    """Two independent strips of the saved nameplate + fresh wall-side yellow dot.

    This is a gated occlusion fallback, not a lower threshold for normal matching.
    It never uses a single generic tiny patch, or an old yellow-dot measurement.
    """
    if (not MinimapPlayerGuard.fresh(context, now) or not context.get('wall_side')
            or context.get('climbing') or full_part is None):
        return []
    _, tpl_bgr, tpl_gray, off_x, off_y = full_part
    h, w = tpl_gray.shape
    if w < 72 or h < 28:
        return []
    crop_w = max(24, int(round(w*.30)))
    y = int(round(h*.58))
    band_h = h-y
    split = band_h//2
    if split < 6:
        return []
    fh, fw = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    x1, x2 = (0, fw//2) if context['wall_side'] == 'left' else (fw//2, fw)
    y1, y2 = 0, fh
    if previous is not None:
        px, py = previous
        radius = max(32, int(max(context.get('steps', (0, 0)))*2*fw/1366))
        x1, x2 = max(x1, px-w-radius), min(x2, px+w+radius)
        y1, y2 = max(0, py-radius), min(fh, py+h+radius)
    if x2-x1 < crop_w or y2-y1 < band_h:
        return []
    roi = gray[y1:y2, x1:x2]
    candidates = []
    for x in (0, w-crop_w):
        band = tpl_gray[y:, x:x+crop_w]
        if min(float(np.std(band[:split])), float(np.std(band[split:]))) < 12:
            continue
        upper = cv2.matchTemplate(roi, band[:split], cv2.TM_CCOEFF_NORMED)
        lower = cv2.matchTemplate(roi, band[split:], cv2.TM_CCOEFF_NORMED)
        rows = roi.shape[0]-band_h+1
        scores = np.minimum(upper[:rows], lower[split:split+rows])
        score_mask(scores, (x1,y1), band.shape, regions)
        for _ in range(2):
            _, value, _, loc = cv2.minMaxLoc(scores)
            if not math.isfinite(value) or value < .90:
                break
            lx, ly = loc
            patch = frame[y1+ly:y1+ly+band_h, x1+lx:x1+lx+crop_w]
            ref = tpl_bgr[y:, x:x+crop_w]
            color_error = float(np.abs(patch.astype(np.float32)-ref.astype(np.float32)).mean())
            if color_error <= 30:
                px = int(round(x1+lx+w/2-x-off_x))
                py = int(round(y1+ly-y+off_y))
                if not any(r['x'] <= px < r['x']+r['w'] and r['y'] <= py < r['y']+r['h'] for r in regions):
                    candidates.append((px,py,value*1.5,'wall_nametag_partial'))
            scores[max(0,ly-20):ly+21,max(0,lx-20):lx+21] = -1
    candidates.sort(key=lambda v:v[2], reverse=True)
    if candidates and any(abs(v[0]-candidates[0][0]) > 10 or abs(v[1]-candidates[0][1]) > 10
                          for v in candidates[1:] if candidates[0][2]-v[2] < .06):
        return []  # Ambiguous duplicate label: do not invent a screen location.
    return candidates[:1]
