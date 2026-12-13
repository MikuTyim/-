"""Yellow-world -> camera -> screen prior, independent of template identity.

Camera is a two-axis random-walk Kalman estimate (diagonal covariance). Sparse
background flow is a control/displacement with bounded inter-sample velocity
prediction, not an identity observation. Only
verified visual anchors correct the camera. Predictions never renew those anchors.
"""
import math
from collections import deque


def render_scale_context(shape, *, adaptive=False, correction=1., automatic=True):
    """World WZ pixels -> native client pixels, distinct from minimap scale.

    Split-WZ CW renders its world relative to the 768px client-height baseline.
    Original clients retain native world pixels. Correction remains user-owned;
    disabling automatic scaling preserves an explicit absolute legacy factor.
    """
    height=float(shape[0])
    correction=float(correction)
    if not math.isfinite(height) or height<=0 or not math.isfinite(correction) or not .25<=correction<=4:
        raise ValueError('Invalid client height or world/screen correction')
    base=height/768. if adaptive and automatic else 1.
    return dict(world_screen_scale=base*correction,world_screen_scale_base=base,
                world_screen_scale_correction=correction,world_screen_scale_auto=bool(automatic))


class PlayerCameraPrior:
    def __init__(self):
        self.reset()

    def reset(self):
        self.key = None
        self.camera = None
        self.variance = None
        self.follow = None
        self.at = None
        self.visual_at = None
        self.flow = None
        self.flow_at = None
        self.last_trusted_flow_at = None
        self.flow_velocity = [0., 0.]
        self.flow_extrapolated = [0., 0.]
        self.raw_reference = None
        self.raw_changed_at = None
        self.raw_history = deque(maxlen=120)
        self.deferred_visual = None
        self.conflicted = False
        self.packet = None

    @staticmethod
    def fresh(context, now):
        try:
            return bool(context and context.get('fresh') and len(context['world']) == 2
                        and all(math.isfinite(float(v)) for v in context['world'])
                        and 0 <= now-context.get('observed_at', 0) <= .25)
        except (KeyError, TypeError, ValueError):
            return False

    @staticmethod
    def _scale(context):
        scale = float(context.get('world_screen_scale', 1.))
        # The UI correction is <=4; a high-DPI client's effective scale may be
        # larger after resolution conversion. Never silently turn it back to 1.
        return scale if math.isfinite(scale) and .1 <= scale <= 32 else 1.

    @staticmethod
    def _world(context):
        raw = context['world']
        filtered = context.get('filtered_world')
        steps = context.get('steps', (1., 1.))
        # A stale/unrelated navigation estimate must not move the screen prior.
        if (filtered is not None and all(math.isfinite(float(v)) for v in filtered)
                and all(abs(filtered[i]-raw[i]) <= max(2., steps[i]*2) for i in (0, 1))):
            return tuple(float(v) for v in filtered)
        return tuple(float(v) for v in raw)

    @staticmethod
    def _clamp_camera(camera, context, shape, scale):
        bounds = context.get('camera_bounds') or {}
        result = list(camera)
        for i, (low, high, extent) in enumerate((('left', 'right', shape[1]),
                                                ('top', 'bottom', shape[0]))):
            try:
                lo, hi = float(bounds[low]), float(bounds[high])
                if not math.isfinite(lo+hi) or hi <= lo:
                    continue
                viewport = extent/scale
                result[i] = (lo+hi-viewport)/2 if hi-lo < viewport else min(hi-viewport, max(lo, camera[i]))
            except (KeyError, TypeError, ValueError):
                pass  # Platform bounds are deliberately NOT a camera boundary.
        return result

    def update(self, context, now, shape, body=(65, 100)):
        now = (context or {}).get('frame_at',now)
        if not self.fresh(context, now):
            self.packet = None
            return None
        fh, fw = shape[:2]
        scale = self._scale(context)
        quality = max(.1,min(1.,float(context.get('camera_quality',1.))))
        key = (context.get('map_id'), context.get('world_basis'), fw, fh, scale)
        if key != self.key or (self.at is not None and now-self.at > .5):
            self.reset()
            self.key = key
        world = self._world(context)
        steps = tuple(max(1., abs(float(v))) for v in context.get('steps', (1., 1.)))
        if self.raw_reference is None:
            self.raw_reference = list(context['world'])
            self.raw_changed_at = [now, now]
        for i in (0, 1):
            if abs(context['world'][i]-self.raw_reference[i]) > max(1., steps[i]*1.75):
                self.raw_reference[i] = context['world'][i]
                self.raw_changed_at[i] = now
        stationary = [now-self.raw_changed_at[i] >= .25 for i in (0, 1)]
        # Missing input is NOT evidence of rest. A coherent yellow trajectory
        # can prove slow movement even before it covers 1.75 quantization cells.
        # Alternating cell-edge jitter must not grant moving scenery a vote.
        if not self.raw_history or now > self.raw_history[-1][0]:
            self.raw_history.append((now, tuple(context['world'])))
        while len(self.raw_history) > 2 and now-self.raw_history[1][0] > .8:
            self.raw_history.popleft()
        yellow_moving = [False, False]
        if len(self.raw_history) >= 3:
            for i in (0, 1):
                changes = [b[1][i]-a[1][i] for a,b in zip(self.raw_history, list(self.raw_history)[1:])]
                net, travel = sum(changes), sum(abs(v) for v in changes)
                yellow_moving[i] = bool(abs(net) >= max(1., steps[i]*.5)
                    and travel > 0 and abs(net)/travel >= .85
                    and sum(abs(v) > 1e-6 for v in changes) >= 2)
                if yellow_moving[i]:
                    stationary[i] = False
        # A coarse minimap cell can last longer than .25s while walking. A fresh
        # input-aware moving state outranks the cell timer, but a blocked state
        # must still reject parallax while the direction key is held at a wall.
        if context.get('horizontal_moving'):
            stationary[0] = False
        dt = max(0., min(.25, now-self.at)) if self.at is not None else 0.
        if self.follow is None:
            self.follow = [fw*.5/scale, fh*.55/scale]
        target = self._clamp_camera([world[i]-self.follow[i] for i in (0, 1)], context, shape, scale)
        current_flow = (context.get('camera_epoch'), tuple(context.get('camera_offset', (0., 0.))))
        try:
            flow_at = float(context.get('camera_observed_at', now))
            flow_fresh = math.isfinite(flow_at) and -.001 <= now-flow_at <= .15
        except (TypeError, ValueError):
            flow_at, flow_fresh = now, False
        source = 'map_follow'
        if self.camera is None:
            self.camera = target
            self.variance = [(fw*.22/scale)**2, (fh*.25/scale)**2]
        elif dt > 0:
            displacement = None
            if (context.get('camera_valid') and flow_fresh and self.flow is not None
                    and current_flow[0] == self.flow[0]):
                delta = [float(current_flow[1][i]-self.flow[1][i])/scale for i in (0, 1)]
                if (self.flow_at is not None and flow_at >= self.flow_at
                        and all(math.isfinite(delta[i]) and abs(delta[i]) <= max(80., (fw, fh)[i]*.15/scale) for i in (0, 1))):
                    displacement = delta
            if displacement is not None:
                self.last_trusted_flow_at = flow_at
                # A camera cannot drift indefinitely while the world dot stays
                # put. Moving players/effects/parallax can dominate sparse flow.
                # Give genuine camera settling a short lease, then prefer the
                # stationary world prior independently on each axis.
                new_sample = flow_at > self.flow_at
                if new_sample:
                    sample_dt = flow_at-self.flow_at
                    self.flow_velocity = [max(-1500./scale, min(1500./scale, -v/sample_dt))
                                          if .01 <= sample_dt <= .25 else 0. for v in displacement]
                for i in (0, 1):
                    if stationary[i]:
                        self.flow_velocity[i] = 0.
                # Compensate only between actual optical-flow samples. Remove
                # the old prediction when a new measured displacement arrives,
                # so it is NEVER counted twice. Stop extrapolating after 100ms.
                ahead = max(0., min(.10*quality, now-flow_at))
                predicted = [self.flow_velocity[i]*ahead
                             if not stationary[i] else 0. for i in (0, 1)]
                for i in (0, 1):
                    if not stationary[i]:
                        self.camera[i] += (-displacement[i] if new_sample else 0.) + predicted[i]-self.flow_extrapolated[i]
                    else:
                        # Undo outstanding between-sample lead even at rest.
                        self.camera[i] -= self.flow_extrapolated[i]
                self.flow_extrapolated = predicted
                self.variance = [v+(100. if stationary[i] else 400./quality)*dt/scale**2
                                 for i,v in enumerate(self.variance)]
                source = 'world_stationary' if all(stationary) else 'background_flow'
            else:
                self.flow_velocity = [0., 0.]
                self.flow_extrapolated = [0., 0.]
                # One rejected LK sample is not evidence that the camera jumped
                # back to the default follow center. Hold its last measured
                # transform briefly; never extend stale flow velocity. Prolonged
                # gaps still use the conservative unverified follow fallback.
                short_gap=(self.last_trusted_flow_at is not None
                    and 0 <= now-self.last_trusted_flow_at <= .12)
                if short_gap:
                    source='flow_gap_hold'
                else:
                    alpha = 1-math.exp(-dt/.25)
                    self.camera = [self.camera[i]+(0. if stationary[i] else alpha)*(target[i]-self.camera[i]) for i in (0, 1)]
                self.variance = [v+(100.*dt if stationary[i] else (180.*dt)**2)/scale**2
                                 for i,v in enumerate(self.variance)]
        self.at = now
        self.flow = current_flow if context.get('camera_valid') and flow_fresh else None
        self.flow_at = flow_at if self.flow is not None else None
        if self.deferred_visual is not None:
            point, seen_at, old_world = self.deferred_visual
            self.deferred_visual = None
            if (0 <= now-seen_at <= .25 and all(abs(world[i]-old_world[i]) <= steps[i]*2 for i in (0, 1))):
                self.camera = [world[i]-point[i]/scale for i in (0, 1)]
                self.variance = [max(4./scale**2, steps[i]**2/12)+(100.*(now-seen_at)/scale)**2 for i in (0, 1)]
                self.visual_at = seen_at  # Never promote an older match to "now".
                source = 'recent_visual'
        screen = tuple(float((world[i]-self.camera[i])*scale) for i in (0, 1))
        sigma = tuple(math.sqrt(self.variance[i]+steps[i]**2/12)*scale for i in (0, 1))
        age = now-self.visual_at if self.visual_at is not None else None
        anchored = age is not None and 0 <= age <= 8.
        half_x = max(body[0]+32, 3*sigma[0], 80.)
        half_y = max(body[1]+32, 3*sigma[1], 100.)
        x1, x2 = max(0, math.floor(screen[0]-half_x)), min(fw, math.ceil(screen[0]+half_x))
        y1, y2 = max(0, math.floor(screen[1]-half_y)), min(fh, math.ceil(screen[1]+half_y))
        roi = (x1, y1, x2-x1, y2-y1) if x2 > x1 and y2 > y1 else None
        estimated = (not self.conflicted and anchored and roi is not None and sigma[0] <= fw*.15 and sigma[1] <= fh*.18
                     and 0 <= screen[0] < fw and 0 <= screen[1] < fh)
        self.packet = dict(screen=screen, camera_world=tuple(float(v) for v in self.camera), sigma=sigma,
                           roi=roi, anchored=bool(anchored), estimated=bool(estimated), anchor_age=age,
                           conflicted=self.conflicted,
                           camera_velocity=tuple(self.flow_velocity),
                           yellow_moving=tuple(yellow_moving), stationary=tuple(stationary),
                           flow_quality=quality,
                           frame_at=now,alignment_age_ms=context.get('alignment_age_ms'),
                           flow_age_ms=max(0., (now-flow_at)*1000) if flow_fresh else None,
                           source=source, world=world, observed_at=context['observed_at'])
        return self.packet

    def accepts(self, screen):
        packet = self.packet
        if not packet or not packet['anchored']:
            return False
        return all(abs(screen[i]-packet['screen'][i]) <= max(32., 3*packet['sigma'][i]) for i in (0, 1))

    def note_identity_conflict(self):
        """An independent full-name contradiction outranks any prediction."""
        self.conflicted = True
        if self.packet:
            self.packet = dict(self.packet, estimated=False, conflicted=True)

    def confirm(self, screen, context, now, shape, allow_defer=False):
        """Correct camera with an independently verified current-frame match."""
        now = (context or {}).get('frame_at',now)
        if not self.fresh(context, now) or self.camera is None:
            if allow_defer and self.camera is not None and self.raw_reference is not None:
                self.deferred_visual = (tuple(screen), now, tuple(self.raw_reference))
            return
        world, scale = self._world(context), self._scale(context)
        self.conflicted = False
        steps = context.get('steps', (1., 1.))
        observation = [float(world[i]-screen[i]/scale) for i in (0, 1)]
        for i in (0, 1):
            r = max(4./scale**2, steps[i]**2/12)
            # Relocalization may legitimately be far from the model after teleport.
            if self.visual_at is None or abs(observation[i]-self.camera[i]) > max(32./scale, 4*math.sqrt(self.variance[i]+r)):
                self.camera[i], self.variance[i] = observation[i], r
            else:
                gain = self.variance[i]/(self.variance[i]+r)
                self.camera[i] += gain*(observation[i]-self.camera[i])
                self.variance[i] = max(r*.25, (1-gain)*self.variance[i])
            # Calibrate the fallback at the actual LAST verified screen point.
            # Blending with the initial screen center invents camera movement
            # after an occlusion even when the world/player never moved.
            self.follow[i] = screen[i]/scale
        self.visual_at = now
        self.update(context, now, shape)
