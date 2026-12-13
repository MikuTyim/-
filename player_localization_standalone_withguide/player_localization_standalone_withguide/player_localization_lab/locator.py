"""Read-only capture/world adapter around the complete production localizer.

All identity decisions, template loading, camera/occlusion handling and UI
exclusion gates live in src.vision.player_localizer, not in this adapter.
"""
import copy
import json
import math
import time
from pathlib import Path

import cv2

from src.vision.player_localizer import PlayerLocalizer
from src.vision.player_camera_prior import render_scale_context
from src.vision.feature_identity import draw_feature_identity
from player_localization_lab.performance import LabTimings
from src.vision.tracker import MinimapTracker
from src.vision.world_filter import InputAwareHorizontalKalman
from src.core.client_profiles import ClientProfiles
from player_localization_lab.geometry import MinimapGeometry

ROOT = Path(__file__).resolve().parents[1]
PLAYER_CONFIG_KEYS = (
    'recognition_exclusion_regions', 'party_list_roi', 'preview_player_id_roi',
    'enable_two_stage_feature', 'player_feature_entry_threshold',
    'player_feature_identity_policy',
)


def load_player_config(profile, project_root=ROOT):
    """Read only player settings; never copy credentials or automation state."""
    path = ClientProfiles(project_root).paths(profile)['config']
    saved = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    return {key: copy.deepcopy(saved[key]) for key in PLAYER_CONFIG_KEYS if key in saved}


def draw_predicted_feet(canvas, prior):
    """Render model output independently of visual hits; never mutate the prior."""
    if not prior:
        return 'waiting'
    if prior.get('conflicted'):
        return 'conflicted'
    try:
        sx, sy = map(float, prior['screen'])
        if not math.isfinite(sx) or not math.isfinite(sy):
            return 'invalid'
    except (KeyError, TypeError, ValueError):
        return 'invalid'
    h, w = canvas.shape[:2]
    if not (0 <= sx < w and 0 <= sy < h):
        return 'outside'
    point = (min(w - 1, round(sx)), min(h - 1, round(sy)))
    scale = max(.7, w / 1280.)
    size, radius = max(20, round(22 * scale)), max(8, round(9 * scale))
    color = (255, 80, 255)
    cv2.drawMarker(canvas, point, (12, 16, 20), cv2.MARKER_CROSS, size, 6)
    cv2.drawMarker(canvas, point, color, cv2.MARKER_CROSS, size, 3)
    cv2.circle(canvas, point, radius, (12, 16, 20), 5)
    cv2.circle(canvas, point, radius, color, 2)
    anchored = bool(prior.get('anchored'))
    label = 'PREDICTED FEET' if prior.get('anchor_age') is not None or anchored else 'INITIAL FEET PRIOR'
    text_scale = .5 * scale
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, text_scale, 1)
    tx = max(2, min(w - text_w - 2, point[0] + radius + 5))
    ty = max(text_h + 2, min(h - 4, point[1] + radius + text_h + 6))
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
        text_scale, (12, 16, 20), 4, cv2.LINE_AA)
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
        text_scale, color, 1, cv2.LINE_AA)
    return 'anchored' if anchored else 'unverified'


class PlayerLocator:
    def __init__(self, assets, settings, cache_path=None):
        self.settings = dict(settings)
        self.timing = LabTimings()
        config = load_player_config(settings['profile'])
        self.algorithms = dict(yellow=bool(settings.get('locate_yellow', True)),
            name=bool(settings.get('locate_name', False)),
            feature=bool(settings.get('locate_feature', False)))
        self.prediction_test = False
        config['player_localization_mode'] = 'world_camera' if self.algorithms['yellow'] else 'legacy'
        config['player_name_matching_enabled'] = self.algorithms['name']
        config['player_feature_matching_enabled'] = self.algorithms['feature']
        config['player_flow_resize_mode'] = settings.get('flow_resize_mode', 'two_stage')
        config['player_feature_identity_policy'] = settings.get('feature_identity_policy','balanced')
        self.detector = PlayerLocalizer(
            assets, config=config, player_feature_threshold=settings['feature_threshold'])
        # Explicit experiment selection overrides the saved desktop feature switch.
        self.detector.enable_two_stage_feature = self.algorithms['feature']
        self.base_exclusions = config.get('recognition_exclusion_regions', [])
        self.context = None
        self.detector.player_location_context_getter = lambda: self.context if self.algorithms['yellow'] else None
        self.cache_path = cache_path
        self.resolution_adaptive = ClientProfiles(ROOT).get(settings['profile']).get('format') == 'split_wz'
        self.frame_shape = None
        self.effective_minimap_scale = settings['minimap_scale']
        self.screen_scale_context = render_scale_context((768,),adaptive=self.resolution_adaptive,
            correction=settings['world_screen_scale'],automatic=settings.get('world_screen_scale_auto',settings['world_screen_scale']==1.))
        self.tracker = MinimapTracker(search_roi=(0, 0, 720, 540), enable_template_tracking=False)
        self.tracker.set_yellow_dot_algorithm(settings.get('yellow_algorithm', 'outlined'))
        self.tracker.set_minimap_display_scale(settings['minimap_scale'], adaptive=self.resolution_adaptive)
        self.geometry = MinimapGeometry(cache_path, settings['minimap_scale']) if cache_path else None
        if self.geometry:
            g = self.geometry
            if str(g.map_id)!=str(int(settings['map_id'])):
                raise ValueError('地图几何 ID 与所选地图不一致')
            self.tracker.set_expected_canvas_image(g.grays[0], identity=(g.map_id, g.scale),
                image_variants=g.grays, opaque_mask=g.opaque)
        self.tracker.set_manual_inner_box(settings.get('minimap_roi'))
        self.kalman = self._new_kalman()
        if self.geometry:
            self.kalman.set_measurement_step(self.geometry.steps[0])

    def _new_kalman(self):
        return InputAwareHorizontalKalman(speed_percent=self.settings['speed_percent'],
            base_speed_px_s=self.settings['base_speed'])

    def inherit_identity(self,previous):
        if (previous is not None and self.settings['profile']==previous.settings['profile']
                and self.settings.get('hwnd')==previous.settings.get('hwnd')):
            return self.detector.feature_identity.inherit(previous.detector.feature_identity)
        return False

    def set_prediction_test(self, enabled):
        if bool(enabled) == self.prediction_test:
            return
        self.prediction_test = bool(enabled)
        self.detector.visual_matching_suppressed = bool(enabled)
        with self.timing.lock:
            self.timing.samples.clear()
        with self.detector.player_stage_timings.lock:
            self.detector.player_stage_timings.samples.clear()
        self.detector._player_name_rescue.reset()

    def _adapt_resolution(self, shape):
        size = tuple(shape[:2])
        if size == self.frame_shape:
            return
        scale = (size[0] / 768. if self.resolution_adaptive else 1.) * self.settings['minimap_scale']
        self.screen_scale_context = render_scale_context(size,adaptive=self.resolution_adaptive,
            correction=self.settings['world_screen_scale'],automatic=self.settings.get('world_screen_scale_auto',self.settings['world_screen_scale']==1.))
        self.tracker.set_minimap_display_scale(scale, adaptive=self.resolution_adaptive)
        if self.cache_path and abs(scale - self.effective_minimap_scale) > 1e-6:
            self.geometry = MinimapGeometry(self.cache_path, scale)
            g = self.geometry
            self.tracker.set_expected_canvas_image(g.grays[0], identity=(g.map_id, g.scale),
                image_variants=g.grays, opaque_mask=g.opaque)
        self.tracker.set_manual_inner_box(self.settings.get('minimap_roi'))
        if self.frame_shape is not None:
            self.detector.reset_player_tracking()
            self.kalman = self._new_kalman()
        if self.geometry:
            self.kalman.set_measurement_step(self.geometry.steps[0])
        self.effective_minimap_scale = scale
        self.frame_shape = size

    def process(self, frame, frame_at, direction=0):
        total = time.perf_counter_ns()
        self.timing.current = {}
        started = time.perf_counter_ns()
        self._adapt_resolution(frame.shape)
        self.timing.add('resolution_adaptation', started)
        started = time.perf_counter_ns()
        tr = self.tracker.detect(frame)
        self.timing.add('yellow_minimap', started)
        started = time.perf_counter_ns()
        world = self.geometry.world(tr, frame) if self.geometry else None
        self.timing.add('world_conversion', started)
        started = time.perf_counter_ns()
        self.context = dict(fresh=world is not None, world=world,
            observed_at=frame_at, frame_at=frame_at,
            map_id=self.geometry.map_id if self.geometry else 0,
            world_basis=(self.settings['profile'], self.settings['map_id'], tuple(tr.inner_box or ())),
            steps=self.geometry.steps if self.geometry else (1, 1),
            camera_bounds=self.geometry.bounds if self.geometry else {}, alignment_age_ms=0.)
        self.context.update(self.screen_scale_context)
        if world is not None:
            self.kalman.set_direction(direction, timestamp=frame_at)
            filtered = self.kalman.correct_measurement(world[0], timestamp=frame_at)
            self.context.update(filtered_world=(filtered, world[1]), horizontal_moving=bool(direction))
        rectangles = ([tr.inner_box] if tr.inner_box else []) + [
            tuple(r) for r in self.settings.get('excluded_rois', [])]
        regions = list(self.base_exclusions) + [
            dict(zip(('x', 'y', 'w', 'h'), r), player=True, monster=False) for r in rectangles]
        self.detector.set_exclusion_regions(regions)
        self.timing.add('world_filter_context', started)
        started = time.perf_counter_ns()
        found, feet, bbox = self.detector.detect_player(frame)
        self.timing.add('player_detection', started)
        detector_timings = getattr(self.detector, 'last_player_timings_ms', {})
        # The production detector includes camera work. Keep its boundary, and
        # expose the remaining matching/validation work without double-counting.
        self.timing.current['player_matching'] = max(0.,
            self.timing.current['player_detection'] - detector_timings.get('background_flow', 0.)
            - detector_timings.get('camera_prior', 0.))
        prior = self.detector._player_camera_prior.packet
        raw_source = self.detector.last_player_source if found else 'none'
        observed = bool(found and self.detector.last_player_matched_this_frame)
        if raw_source == 'world_camera_estimate':
            source = 'estimated'
        elif found and not observed:
            source = 'retained'
        elif raw_source == 'nametag_feature_joint':
            source = 'joint_match'
        elif 'nametag' in raw_source:
            source = 'name_match'
        elif found:
            source = 'feature_match'
        else:
            source = 'none'
        feature_identity=copy.deepcopy(getattr(self.detector,'last_feature_identity',None))
        if raw_source.startswith('two_stage_identity_') and observed:
            source='feature_confirmed'
        elif feature_identity and feature_identity.get('state')=='pending' and not observed:
            source='feature_pending'
        yellow_only = self.algorithms['yellow'] and not (self.algorithms['name'] or self.algorithms['feature'])
        suppressed = bool(self.detector.visual_matching_suppressed or yellow_only)
        if self.prediction_test:
            source = 'prediction_test'
        elif yellow_only:
            source = 'yellow_only'
        for key, value in detector_timings.items():
            if key != 'localization_total':
                self.timing.current[key] = self.timing.current.get(key, 0.) + value
        self.timing.add('localization_total', total)
        timings = self.timing.finish()
        identity = self.detector.nameplate_identity
        packet = dict(source=source, detector_source=raw_source,
            visual_matching_suppressed=suppressed,
            algorithms=dict(self.algorithms),
            active_algorithms=dict(yellow=self.algorithms['yellow'],
                name=self.algorithms['name'] and not self.prediction_test,
                feature=self.algorithms['feature'] and not self.prediction_test),
            rescue=dict(busy=self.detector._player_name_rescue.busy,
                        last_ms=self.detector._player_name_rescue.elapsed_ms),
            implementation='src.vision.player_localizer.PlayerLocalizer',
            feet=feet, world=world, prior=prior, kalman=self.kalman.snapshot(advance=False),
            yellow=bool(tr.is_detected), minimap_box=tr.inner_box,
            search_roi=prior.get('roi') if prior else None, frame_at=frame_at,
            minimap_scale=self.effective_minimap_scale, minimap_adaptive=self.resolution_adaptive,
            **self.screen_scale_context,
            minimap_status=('手动框选' if self.settings.get('minimap_roi') else '自动框选已确认')
                if tr.inner_box else '自动框选尚未确认',
            name_loaded=bool(identity and identity.gray is not None),
            feature_count=len(self.detector.facing_templates_gray),
            observed=observed, conflicted=self.detector.player_localization_conflicted,
            player_bbox=bbox, feature_bbox=self.detector.last_feature_bbox,
            joint_identity=copy.deepcopy(self.detector.last_player_joint_evidence),
            feature_identity=feature_identity,
            feature_identity_blocked=getattr(self.detector,'feature_identity_blocked',False),
            template_resolution=copy.deepcopy(self.detector.template_resolution_status),
            nameplate_diagnostics=copy.deepcopy(self.detector.last_nameplate_diagnostics),
            yellow_subpixel=copy.deepcopy(getattr(tr,'subpixel_pos',None)),
            world_context=copy.deepcopy(self.context),
            camera_diagnostics=dict(flow_offset=tuple(self.detector._player_background_motion.offset),
                flow_epoch=self.detector._player_background_motion.epoch,
                flow_valid=self.detector._player_background_motion.valid,
                flow_at=self.detector._player_background_motion.at,
                flow_quality=self.detector._player_background_motion.quality,
                camera_variance=copy.deepcopy(self.detector._player_camera_prior.variance),
                follow_offset=copy.deepcopy(self.detector._player_camera_prior.follow),
                extrapolated=copy.deepcopy(self.detector._player_camera_prior.flow_extrapolated),
                visual_anchor_at=self.detector._player_camera_prior.visual_at),
            exclusions=self.detector.player_exclusions_for_frame(frame.shape),
            background_flow_executed='background_flow' in detector_timings,
            flow_resize_mode=self.detector._player_background_motion.resize_mode,
            flow_resize_method=self.detector._player_background_motion.last_resize_method,
            timings_ms=timings, timings_summary=self.timing.summary(),
            timings_groups=self.timing.grouped_summary())
        if packet['nameplate_diagnostics'] is not None:
            packet['nameplate_diagnostics']['frame_at']=frame_at
        preview_started = time.perf_counter_ns()
        canvas = frame.copy()

        def box(rect, color, label):
            x, y, w, h = map(round, rect)
            cv2.rectangle(canvas, (x, y), (x+w, y+h), (0, 0, 0), 5)
            cv2.rectangle(canvas, (x, y), (x+w, y+h), color, 2)
            cv2.putText(canvas, label, (x, max(16, y-6)),
                cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)

        if tr.inner_box:
            box(tr.inner_box, (40, 240, 60), 'MINIMAP')
            if getattr(tr, 'subpixel_pos', None):
                x, y, _, _ = tr.inner_box
                cv2.circle(canvas, (round(x+tr.subpixel_pos[0]), round(y+tr.subpixel_pos[1])),
                    7, (0, 255, 255), 2)
        if prior and prior['roi']:
            box(prior['roi'], (255, 210, 40), 'CAMERA SEARCH ROI')
        if bbox:
            color = (255, 180, 40) if source in ('estimated', 'retained', 'prediction_test', 'yellow_only','feature_pending') else (0, 255, 255)
            label = 'ESTIMATED / FEATURE PENDING' if source=='feature_pending' and raw_source=='world_camera_estimate' else source.upper()
            box(bbox, color, label)
        if found and self.detector.last_feature_bbox:
            box(self.detector.last_feature_bbox, (255, 80, 255), 'FEATURE')
        draw_feature_identity(canvas,feature_identity)
        # Draw last so the yellow match / feature rectangle cannot hide it.
        packet['camera_marker_status'] = draw_predicted_feet(canvas, prior)
        if suppressed:
            cv2.rectangle(canvas, (8,8), (min(canvas.shape[1]-1,760),42), (20,15,45), -1)
            label = ('F8 PREDICTION TEST: NAME + FEATURE MATCHING DISABLED' if self.prediction_test
                else 'YELLOW + CAMERA ONLY: NO VISUAL CORRECTION')
            cv2.putText(canvas, label, (16,31),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (255,110,255), 2, cv2.LINE_AA)
        packet['runtime_timings_ms'] = dict(preview_draw=(time.perf_counter_ns()-preview_started)/1e6)
        return canvas, packet

