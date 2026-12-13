"""Complete shared player localization pipeline.

Both the desktop detector and the read-only web lab use this implementation.
This module owns no capture, GUI, combat, navigation or input injection.
"""
import os
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.vision.party_reader import resolve_party_roi
from src.vision.player_name_identity import NameplateIdentity
from src.vision.player_name_diagnostics import NameplateDiagnostics
from src.vision.feature_identity import FeatureIdentity
from src.vision.template_resolution import TemplateSources, scale_profile
from src.vision.player_camera_prior import PlayerCameraPrior
from src.vision.player_localization_core import (
    StageTimings, scan_verified_name, match_player_feature, active_player_timings, BackgroundNameSearch,
)
from src.vision.player_location_guard import (
    BackgroundMotion, MinimapPlayerGuard, name_recovery_evidence,
    wall_nametag_candidates,
)

FACING_FEATURE_VISIBLE_SCORE = 0.60
FACING_SWITCH_MIN_SCORE = 0.60
FACING_SWITCH_MIN_MARGIN = 0.025
FACING_SWITCH_IMMEDIATE_SCORE = 0.75
FACING_SWITCH_IMMEDIATE_MARGIN = 0.10


class PlayerLocalizer:
    """Stateful player-only detector; the main detector inherits this directly."""

    @property
    def visual_matching_suppressed(self):
        return getattr(self, '_visual_matching_suppressed', False)

    @visual_matching_suppressed.setter
    def visual_matching_suppressed(self, enabled):
        previous = getattr(self, '_visual_matching_suppressed', False)
        self._visual_matching_suppressed = bool(enabled)
        if previous and not enabled:
            # The open-loop model may have drifted out of its local ROI. One
            # real full search on restore must not be delayed by an old budget.
            self._force_visual_reacquire = True
            self._last_name_text_global_at = -1e9

    def __init__(self, template_dir=None, *, config=None, player_feature_threshold=0.58):
        self._init_player_localization(template_dir, config, player_feature_threshold)

    def _init_player_localization(self, template_dir=None, config=None, player_feature_threshold=0.58):
        base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.template_dir = str(template_dir or os.path.join(base, "assets", "templates"))
        self.attack_config = config
        self.player_feature_threshold = float(player_feature_threshold)
        self.exclusion_regions = []
        self.player_templates_gray = {}
        self.facing_templates_gray = {}
        self.facing_template_masks = {}
        self.costume_template_bgr = None
        self.costume_template_gray = None
        self.costume_template_flipped_gray = None
        self.costume_template_mask = None
        self.costume_template_flipped_mask = None
        self.costume_size = None
        self.costume_feet_offset_y = 55
        # Optional ablation switches. Production callers retain all channels.
        self.name_matching_enabled = bool((config or {}).get('player_name_matching_enabled', True))
        self.feature_matching_enabled = bool((config or {}).get('player_feature_matching_enabled', True))
        self.enable_costume_verification = self.feature_matching_enabled
        self.enable_two_stage_feature = self.feature_matching_enabled and bool((config or {}).get("enable_two_stage_feature", True))
        self.two_stage_profile = None
        self.current_facing = "right"
        self.facing_lock_until = 0.0
        self._facing_pending_direction = None
        self._facing_pending_count = 0
        self.last_facing_scores = (0.0, 0.0)
        self.last_player_pos = None
        self.last_player_bbox = None
        self.last_feature_bbox = None
        self.last_player_time = self.last_player_observed_time = 0.0
        self.player_location_context_getter = None
        self.player_location_frame_context_getter = None
        self.player_location_log_fn = None
        self._minimap_player_guard = MinimapPlayerGuard()
        self._player_background_motion = BackgroundMotion(
            resize_mode=(config or {}).get('player_flow_resize_mode', 'two_stage'))
        self._player_camera_prior = PlayerCameraPrior()
        self._player_name_rescue = BackgroundNameSearch()
        self.visual_matching_suppressed = False  # Ephemeral lab injection, never a saved setting.
        self.player_stage_timings = StageTimings()
        self._player_prior_mode = None
        self.last_player_source = "none"
        self.last_player_matched_this_frame = False
        self._complete_name_observation = None
        self.last_player_joint_evidence = None
        self.last_nameplate_diagnostics = None
        self._last_nameplate_log_at = -1e9
        self._last_player_location_log_at = 0.0
        self.player_vx = self.player_vy = 0.0
        self._load_player_templates()
        self.set_exclusion_regions((config or {}).get("recognition_exclusion_regions", []))

    def lock_facing_during_attack(self, facing: Optional[str] = None, duration_sec: float = 0.45):
        now = time.perf_counter()
        if facing in ("left", "right"):
            self.current_facing = facing
        self._facing_pending_direction = None
        self._facing_pending_count = 0
        self.facing_lock_until = max(
            self.facing_lock_until, now + max(0.0, float(duration_sec))
        )


    def _load_player_templates(self):
        """加载角色专属名字牌（多部件空间分解）、勋章与朝向特征"""
        self._template_sources = TemplateSources(self.template_dir)
        self.player_templates_gray = {}
        shape = getattr(self, '_template_frame_shape', None)
        self._template_sources.check_player_geometry(shape)
        read = lambda name, flags=cv2.IMREAD_COLOR: self._template_sources.read(name, shape, flags)
        native_profile = None
        self.player_parts = []
        self.facing_templates_gray = {}
        self.facing_template_masks = {}
        self.nametag_color_profile = None
        self.nameplate_identity = None
        self._last_name_text_global_at = -1e9
        
        # 1. 加载名字牌/角色特征并分解为空间部件（精准对齐脚底 Foothold 锚点与真实身材尺寸）
        fpath_name = os.path.join(self.template_dir, "player_nametag.png")
        if os.path.exists(fpath_name):
            img = read('player_nametag.png')
            if img is not None:
                h, w = img.shape[:2]
                g_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                self.player_templates_gray["nametag"] = g_full
                self.nameplate_identity = NameplateIdentity(img)
                
                # 智能识别框选范围与真实脚底站立线 (Foothold Line):
                aspect = float(w) / float(max(1, h))
                if aspect >= 1.8 or h <= 50:
                    # 模式 1：名牌/勋章条模式 (包含单独名牌、勋章或名牌+勋章，w/h >= 1.8 或 h <= 50)
                    # 脚底就在名牌的最顶边 (feet_offset_y = 0)
                    feet_offset_y = 0
                    name_scale = self._template_sources.scale('player_nametag.png', shape)
                    char_h = round(55 * name_scale)
                    char_w = round(max(45 * name_scale, min(65 * name_scale, w * 0.45)))
                    self.player_bbox_size = (char_w, char_h)
                else:
                    # 模式 2：角色全身大框模式 (包含帽子到脚底名牌，h > 50 且方形/立正竖框)
                    # 帽子在 y=0，脚底位于名牌上方 (距离框底约 45 像素)
                    feet_offset_y = max(45, h - 45)
                    char_h = feet_offset_y
                    char_w = w
                    self.player_bbox_size = (char_w, char_h)




                # 动态自适应提取名字牌主色调特征 (Color Fingerprint)，摆脱写死 85~115 青蓝色的局限
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                # 排除边缘纯黑 (V < 35) 和中间白字文字笔画 (S < 30 且 V > 200)，提取真正的底色像素
                valid_bg_mask = (hsv[:, :, 2] >= 35) & ~((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 200))
                if np.any(valid_bg_mask):
                    dom_h = float(np.median(hsv[:, :, 0][valid_bg_mask]))
                    dom_s = float(np.median(hsv[:, :, 1][valid_bg_mask]))
                    dom_v = float(np.median(hsv[:, :, 2][valid_bg_mask]))
                else:
                    dom_h, dom_s, dom_v = float(hsv[:, :, 0].mean()), float(hsv[:, :, 1].mean()), float(hsv[:, :, 2].mean())

                # 自适应容差范围 (H±18, S 动态下限, V 动态下限)
                h_low = max(0, int(dom_h - 18))
                h_high = min(179, int(dom_h + 18))
                s_low = max(25, int(dom_s - 75))
                v_low = max(35, int(dom_v - 75))

                tpl_bg_hits = np.count_nonzero(
                    cv2.inRange(hsv, np.array([h_low, s_low, v_low], dtype=np.uint8),
                                     np.array([h_high, 255, 255], dtype=np.uint8))
                )
                expected_ratio = float(tpl_bg_hits) / float(max(1, h * w))

                self.nametag_color_profile = {
                    "h_range": (h_low, h_high),
                    "s_range": (s_low, 255),
                    "v_range": (v_low, 255),
                    "expected_ratio": expected_ratio,
                    "dominant_h": dom_h,
                    "dominant_s": dom_s,
                    "dominant_v": dom_v,
                    "is_adaptive": True
                }

                # 登记多部件: (name, bgr_tpl, gray_tpl, offset_x_from_center, feet_offset_y)
                self.player_parts.append(("nametag_full", img, g_full, 0, feet_offset_y))
                if w >= 24:
                    g_left = g_full[:, :w//2]
                    g_right = g_full[:, w//2:]
                    g_mid = g_full[:, w//4: 3*w//4]
                    self.player_parts.append(("nametag_left", img[:, :w//2], g_left, -w//4, feet_offset_y))
                    self.player_parts.append(("nametag_right", img[:, w//2:], g_right, w//4, feet_offset_y))
                    self.player_parts.append(("nametag_mid", img[:, w//4: 3*w//4], g_mid, 0, feet_offset_y))

                # 遮挡鲁棒锚点：梯子、技能光效通常只遮住名字牌的局部。
                # 使用重叠的小块（而非只切左右两半），随后按同一个完整名字
                # 牌中心聚类投票。x/y 偏移必须保留，才能从小块还原人物位置。
                if w >= 48 and h >= 24:
                    anchor_specs = [
                        ("top_left", 0, max(30, w * 40 // 100), 0, h // 2),
                        ("top_mid", w * 22 // 100, w * 68 // 100, 0, h // 2),
                        ("top_right", w * 55 // 100, w, 0, h // 2),
                        ("bottom_left", 0, max(30, w * 40 // 100), h // 2, h),
                        ("bottom_mid", w * 22 // 100, w * 68 // 100, h // 2, h),
                        ("bottom_right", w * 55 // 100, w, h // 2, h),
                    ]
                    for label, x1, x2, y1, y2 in anchor_specs:
                        if x2 - x1 < 20 or y2 - y1 < 12:
                            continue
                        part_bgr = img[y1:y2, x1:x2]
                        part_gray = g_full[y1:y2, x1:x2]
                        center_offset_x = ((x1 + x2) / 2.0) - (w / 2.0)
                        self.player_parts.append((
                            f"nametag_anchor_{label}", part_bgr, part_gray,
                            center_offset_x, feet_offset_y - y1,
                        ))





        # 2. 加载勋章
        fpath_medal = os.path.join(self.template_dir, "player_medal.png")
        if os.path.exists(fpath_medal) and getattr(self, "is_nametag_strip", False):
            img = read('player_medal.png')
            if img is not None:
                g_medal = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                self.player_templates_gray["medal"] = g_medal
                self.player_parts.append(("medal", img, g_medal, 0, 0))

        # 3. 加载朝向特征
        for fname, key in [("player_facing_right.png", "right"), ("player_facing_left.png", "left")]:
            fpath = os.path.join(self.template_dir, fname)
            if os.path.exists(fpath):
                img = read(fname, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    self.facing_templates_gray[key] = img

        # 4. 加载服饰/魔法帽特征（双重保险）
        self.costume_template_bgr = None
        self.costume_template_gray = None
        self.costume_template_flipped_gray = None
        self.costume_template_mask = None
        self.costume_template_flipped_mask = None
        self.costume_size = None

        hat_paths = [
            os.path.join(self.template_dir, "player_hat.png"),
            os.path.join(self.template_dir, "player_costume.png")
        ]
        base_assets = os.path.dirname(self.template_dir)
        fallback_head = os.path.join(base_assets, "char_head_template.png")
        if not any(os.path.exists(p) for p in hat_paths) and os.path.exists(fallback_head):
            hat_paths.append(fallback_head)

        for fpath_hat in hat_paths:
            if os.path.exists(fpath_hat):
                img_hat = read(os.path.basename(fpath_hat)) if os.path.dirname(fpath_hat) == self.template_dir else cv2.imread(fpath_hat)
                if img_hat is not None and img_hat.shape[0] >= 10 and img_hat.shape[1] >= 10:
                    self.costume_template_bgr = img_hat
                    g_hat = cv2.cvtColor(img_hat, cv2.COLOR_BGR2GRAY) if len(img_hat.shape) == 3 else img_hat
                    self.costume_template_gray = g_hat
                    self.costume_template_flipped_gray = cv2.flip(g_hat, 1)
                    self.costume_size = (img_hat.shape[1], img_hat.shape[0])
                    bh = getattr(self, "player_bbox_size", (55, 60))[1]
                    self.costume_feet_offset_y = max(30, min(75, int(bh * 0.75)))
                    print(f"[MainViewDetector] 载入服饰/魔法帽特征: {os.path.basename(fpath_hat)} ({self.costume_size[0]}x{self.costume_size[1]})")
                    break

        # 5. 加载两段式全身掩膜与局部特征 (两段式标定体系)
        self.two_stage_profile = None
        prof_path = os.path.join(self.template_dir, "player_profile.json")
        f_r_path = os.path.join(self.template_dir, "player_feature_right.png")
        f_l_path = os.path.join(self.template_dir, "player_feature_left.png")
        m_r_path = os.path.join(self.template_dir, "player_feature_mask_right.png")
        m_l_path = os.path.join(self.template_dir, "player_feature_mask_left.png")
        if os.path.exists(prof_path) and os.path.exists(f_r_path) and os.path.exists(f_l_path):
            try:
                with open(prof_path, "r", encoding="utf-8") as f:
                    native_profile = json.load(f)
                if not isinstance(native_profile,dict):raise ValueError('人物几何配置必须是对象')
                feature_scale = self._template_sources.scale('player_feature_right.png', shape)
                self.two_stage_profile = scale_profile(native_profile, feature_scale)

                img_fr = read('player_feature_right.png')
                img_fl = read('player_feature_left.png')
                if img_fr is not None and img_fl is not None:
                    g_fr = cv2.cvtColor(img_fr, cv2.COLOR_BGR2GRAY) if len(img_fr.shape) == 3 else img_fr
                    g_fl = cv2.cvtColor(img_fl, cv2.COLOR_BGR2GRAY) if len(img_fl.shape) == 3 else img_fl
                    mask_r = read('player_feature_mask_right.png', cv2.IMREAD_GRAYSCALE) if os.path.exists(m_r_path) else None
                    mask_l = read('player_feature_mask_left.png', cv2.IMREAD_GRAYSCALE) if os.path.exists(m_l_path) else None
                    if mask_r is not None and mask_r.shape != g_fr.shape:
                        mask_r = None
                    if mask_l is not None and mask_l.shape != g_fl.shape:
                        mask_l = None
                    if mask_r is not None:
                        mask_r = np.where(mask_r >= 128, 255, 0).astype(np.uint8)
                    if mask_l is not None:
                        mask_l = np.where(mask_l >= 128, 255, 0).astype(np.uint8)
                    self.two_stage_profile["feature_r_bgr"] = img_fr
                    self.two_stage_profile["feature_l_bgr"] = img_fl
                    self.two_stage_profile["feature_r_gray"] = g_fr
                    self.two_stage_profile["feature_l_gray"] = g_fl
                    self.two_stage_profile["feature_r_mask"] = mask_r
                    self.two_stage_profile["feature_l_mask"] = mask_l

                    # 提取色彩指纹 (HSV 主色调与饱和度分布)，用于严格色彩门控
                    fr_hsv = cv2.cvtColor(img_fr, cv2.COLOR_BGR2HSV) if len(img_fr.shape) == 3 else None
                    if fr_hsv is not None:
                        valid = mask_r > 0 if mask_r is not None else np.ones(fr_hsv.shape[:2], dtype=bool)
                        s_mean = float(np.mean(fr_hsv[:, :, 1][valid]))
                        h_mean = float(np.mean(fr_hsv[:, :, 0][valid]))
                        v_mean = float(np.mean(fr_hsv[:, :, 2][valid]))
                        bgr_mean = [float(np.mean(img_fr[:, :, c][valid])) for c in range(3)]
                        self.two_stage_profile["color_profile"] = {
                            "s_mean": s_mean,
                            "h_mean": h_mean,
                            "v_mean": v_mean,
                            "bgr_mean": bgr_mean,
                            "is_saturated": s_mean >= 60.0,
                        }

                    # 设为朝向模板与服饰模板
                    self.facing_templates_gray["right"] = g_fr
                    self.facing_templates_gray["left"] = g_fl
                    self.facing_template_masks["right"] = mask_r
                    self.facing_template_masks["left"] = mask_l
                    self.costume_template_bgr = img_fr
                    self.costume_template_gray = g_fr
                    self.costume_template_flipped_gray = g_fl
                    self.costume_template_mask = mask_r
                    self.costume_template_flipped_mask = mask_l
                    self.costume_size = (img_fr.shape[1], img_fr.shape[0])
                    char_w = self.two_stage_profile.get("char_w", 55)
                    char_h = self.two_stage_profile.get("char_h", 65)
                    self.player_bbox_size = (char_w, char_h)
                    self.costume_feet_offset_y = self.two_stage_profile.get("offset_from_feet_y", int(char_h * 0.7))
                    print(f"[MainViewDetector] 成功载入两段式标定特征! 全身: {char_w}x{char_h}, 特征: {img_fr.shape[1]}x{img_fr.shape[0]}")
            except Exception as e:
                print(f"[MainViewDetector] 加载两段式配置失败: {e}")
                self._template_sources.warn(f'player_profile.json：几何配置不可用（{type(e).__name__}），请重新标定')
                native_profile=None;self.two_stage_profile=None

        old_identity=getattr(self,'feature_identity',None)
        # Identity is fingerprinted in ORIGINAL pixels; a resolution switch is
        # not a different person. Torso evidence is normalised locally, not by
        # resizing the whole video frame.
        body=self._template_sources.read('player_body.png')
        identity_profile=dict(native_profile or {})
        for key,name in (('feature_r_gray','player_feature_right.png'),('feature_l_gray','player_feature_left.png')):
            identity_profile[key]=self._template_sources.read(name,flags=cv2.IMREAD_GRAYSCALE)
        self.feature_identity=FeatureIdentity(FeatureIdentity.fingerprint_for(
            self._template_sources.read('player_nametag.png',flags=cv2.IMREAD_GRAYSCALE),identity_profile,body),body,
            body_offset=min(58,max(36,(native_profile or {}).get('offset_from_feet_y',81)-18)),
            policy=(self.attack_config or {}).get('player_feature_identity_policy','balanced'))
        self.feature_identity.inherit(old_identity)
        body_source=next((name for name in ('player_body.png','player_feature_right.png','player_hat.png')
            if os.path.isfile(os.path.join(self.template_dir,name))), 'player_body.png')
        self.feature_identity.viewport_scale=self._template_sources.scale(body_source,shape)
        self.last_feature_identity=None
        self.feature_identity_blocked=False
        self.template_resolution_status=self._template_sources.status(shape)
        for warning in self.template_resolution_status['warnings']:
            print(f'[模板分辨率] {warning}')

    def _adapt_player_templates(self, frame):
        if frame is None or not frame.size:
            return
        shape=tuple(frame.shape[:2])
        if shape == getattr(self,'_template_frame_shape',None):
            return
        previous=getattr(self,'_template_frame_shape',None)
        self._template_frame_shape=shape
        sources=self._template_sources
        sources.check_player_geometry(shape)
        changed=any(abs(sources.scale(name,shape)-sources.scale(name,previous))>1e-9
                    for name in sources.entries)
        if changed:
            self._load_player_templates()
        else:
            self.template_resolution_status=sources.status(shape)
        if previous is not None:
            self.reset_player_tracking()


    def reset_player_tracking(self, clear_monsters: bool = True) -> None:
        """丢弃旧地图/遮挡阶段的角色位置与速度，不保留1秒坐标兜底。"""
        self._complete_name_observation = None
        self.last_player_pos = None
        self.last_player_bbox = None
        self.last_feature_bbox = None
        self.last_player_time = 0.0
        self.last_player_observed_time = 0.0
        self.last_player_matched_this_frame = False
        self.last_player_joint_evidence = None
        self.player_vx = 0.0
        self.player_vy = 0.0
        if hasattr(self, '_minimap_player_guard'):
            self._minimap_player_guard.reset()
        if hasattr(self, '_player_background_motion'):
            self._player_background_motion.reset()
        if hasattr(self, '_player_camera_prior'):
            self._player_camera_prior.reset()
        if hasattr(self, '_player_name_rescue'):
            self._player_name_rescue.reset()
        if hasattr(self,'feature_identity'):
            self.feature_identity.reset_geometry()
        self.last_feature_identity=None
        self.feature_identity_blocked=False
        self._facing_pending_direction = None
        self._facing_pending_count = 0
        self.facing_lock_until = 0.0


    def set_player_feature_threshold(self, threshold: float) -> None:
        """更新人物识别基础准入门限（服饰核验、兜底救援、特征框激活线等同步绑定此门限）。"""
        val = float(threshold)
        if not 0.1 <= val <= 1.0:
            raise ValueError("人物基础准入门限必须在 0.1~1.0 之间")
        self.player_feature_threshold = val


    def set_exclusion_regions(self, regions: Optional[List[Dict[str, Any]]]) -> None:
        """设置不参与怪物/人物识别的原始捕获帧区域。"""
        clean = []
        for item in regions or []:
            try:
                x, y, w, h = (int(round(float(item[k]))) for k in ("x", "y", "w", "h"))
                if w <= 0 or h <= 0:
                    continue
                clean.append({"x": x, "y": y, "w": w, "h": h,
                              "monster": bool(item.get("monster", True)),
                              "player": bool(item.get("player", True))})
            except Exception:
                continue
        self.exclusion_regions = clean


    def _point_excluded(self, x: float, y: float, kind: str) -> bool:
        return any(
            r.get(kind, False) and r["x"] <= x <= r["x"] + r["w"] and
            r["y"] <= y <= r["y"] + r["h"] for r in self.exclusion_regions
        )


    def player_exclusions_for_frame(self, shape):
        """The saved party panel is UI even when its alarm is disabled."""
        regions = [r for r in getattr(self, 'exclusion_regions', ()) if r.get('player', False)]
        config = getattr(self, 'attack_config', None) or {}
        rect = resolve_party_roi(shape, config.get('party_list_roi'))
        if rect:
            regions.append(dict(zip(('x','y','w','h'),rect),player=True,monster=False))
        # The HUD repeats our exact name. A user-selected ID area is static UI
        # regardless of whether preview redaction itself is enabled.
        saved_id = config.get('preview_player_id_roi')
        if isinstance(saved_id, dict) and set(saved_id) == {'x','y','w','h'}:
            rect = resolve_party_roi(shape, {f'n{k}':v for k,v in saved_id.items()})
            if rect:
                regions.append(dict(zip(('x','y','w','h'),rect),player=True,monster=False))
        return regions


    def _sync_player_exclusions(self, shape):
        regions = self.player_exclusions_for_frame(shape)
        signature = tuple((r['x'],r['y'],r['w'],r['h']) for r in regions)
        if signature != getattr(self, '_player_exclusion_signature', ()):
            # A newly selected panel must invalidate an already locked UI name,
            # including the history/reuse branches, not only future searches.
            self.last_player_pos = self.last_player_bbox = self.last_feature_bbox = None
            self.last_player_time = self.last_player_observed_time = 0.0
            self.player_vx = self.player_vy = 0.0
            if hasattr(self, '_minimap_player_guard'):
                self._minimap_player_guard.reset()
            if hasattr(self, '_player_background_motion'):
                self._player_background_motion.reset()
            if hasattr(self, '_player_camera_prior'):
                self._player_camera_prior.reset()
            if hasattr(self,'feature_identity'):
                self.feature_identity.reset_geometry()
        self._player_exclusion_signature = signature
        return regions


    @staticmethod
    def allowed_player_rectangles(width, height, regions):
        """Subtract exact UI rectangles; never expand a party panel to a HUD row."""
        allowed = [(0,0,width,height)]
        for r in regions:
            remaining = []
            for x,y,w,h in allowed:
                x1,y1=max(x,r['x']),max(y,r['y'])
                x2,y2=min(x+w,r['x']+r['w']),min(y+h,r['y']+r['h'])
                if x2<=x1 or y2<=y1:
                    remaining.append((x,y,w,h)); continue
                # Preserve full-height side strips (a real name at the same
                # Y as the party list remains completely matchable).
                pieces=((x,y,x1-x,h),(x2,y,x+w-x2,h),
                        (x1,y,x2-x1,y1-y),(x1,y2,x2-x1,y+h-y2))
                remaining.extend(p for p in pieces if p[2]>0 and p[3]>0)
            allowed = remaining
        return allowed


    @staticmethod
    def mask_player_match_scores(scores, origin, template_shape, regions):
        """Reject every match whose template footprint intersects a UI panel."""
        ox,oy = origin; th,tw = template_shape[:2]
        sh,sw = scores.shape[:2]
        for r in regions:
            rx,ry,rw,rh=(int(round(r[k])) for k in ('x','y','w','h'))
            x1=max(0,rx-ox-tw+1); y1=max(0,ry-oy-th+1)
            x2=min(sw,rx+rw-ox); y2=min(sh,ry+rh-oy)
            if x2>x1 and y2>y1: scores[y1:y2,x1:x2] = -1.0
        return scores


    def _bbox_excluded(self, bbox: Tuple[int, int, int, int], kind: str) -> bool:
        return self._bbox_excluded_in_regions(bbox, self.exclusion_regions, kind)


    @staticmethod
    def _bbox_excluded_in_regions(
        bbox: Tuple[int, int, int, int], regions: List[Dict[str, Any]], kind: str,
    ) -> bool:
        x, y, w, h = bbox
        return any(
            r.get(kind, False) and x < r["x"] + r["w"] and x + w > r["x"] and
            y < r["y"] + r["h"] and y + h > r["y"] for r in regions
        )


    @staticmethod
    def _match_player_feature(
        search_gray: np.ndarray,
        template_gray: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """人物局部特征匹配；新标定仅计算多边形mask内部像素。"""
        result = match_player_feature(search_gray,template_gray,mask)
        # Called as a static helper in older tests/tools as well as live code.
        return result


    def _detect_facing_direction(
        self,
        gray_frame: np.ndarray,
        player_center: Tuple[float, float],
        update_direction: bool = True,
    ) -> Tuple[str, float, bool]:
        """Match the facing feature and optionally apply it to direction state.

        Climbing still needs current-frame feature matching for player
        verification/debug rendering, but a rope animation must not decide the
        left/right attack direction.  ``update_direction=False`` preserves the
        reliable ground direction while still refreshing the blue feature box.
        """
        if not getattr(self, 'feature_matching_enabled', True):
            return self.current_facing, 0.0, False
        now = time.perf_counter()
        if update_direction and now < self.facing_lock_until:
            return self.current_facing, 1.0, True

        tpl_r = self.facing_templates_gray.get("right")
        tpl_l = self.facing_templates_gray.get("left")
        mask_r = self.facing_template_masks.get("right")
        mask_l = self.facing_template_masks.get("left")

        if tpl_r is not None and tpl_l is not None and gray_frame is not None:
            try:
                pfx, pfy = map(float, player_center)
                if not np.isfinite(pfx) or not np.isfinite(pfy):
                    raise ValueError('non-finite player position')
            except (TypeError, ValueError):
                self.last_feature_bbox = None
                return self.current_facing, 0.0, False
            fh, fw = gray_frame.shape
            tw, th = tpl_r.shape[1], tpl_r.shape[0]

            # 搜索区域：优先在标定的特征相对脚底高度与中心附近进行高精度定位
            if self.two_stage_profile and "offset_from_feet_y" in self.two_stage_profile:
                off_feet_y = self.two_stage_profile["offset_from_feet_y"]
                expected_top_y = pfy - th - off_feet_y
                margin_y = max(10, int(th * 0.5))
                y1 = max(0, expected_top_y - margin_y)
                y2 = min(fh, expected_top_y + th + margin_y)
                # 水平范围：限定在身体中心左右 (tw//2 + 10) 像素内，坚决杜绝背景杂色峰值
                margin_x = max(12, int(tw * 0.35))
                x1 = max(0, pfx - tw // 2 - margin_x)
                x2 = min(fw, pfx + tw // 2 + margin_x)
            else:
                bh = getattr(self, "player_bbox_size", (55, 65))[1]
                y1 = max(0, pfy - bh - 10)
                y2 = min(fh, pfy - 5)
                x1 = max(0, pfx - max(30, tw // 2 + 10))
                x2 = min(fw, pfx + max(30, tw // 2 + 10))

            # Kalman/camera coordinates and calibration offsets may be fractional.
            # Quantize only the raster sampling boundary, never the filter state.
            x1, y1 = int(np.floor(x1)), int(np.floor(y1))
            x2, y2 = int(np.ceil(x2)), int(np.ceil(y2))
            char_crop = gray_frame[y1:y2, x1:x2]
            if char_crop.shape[0] >= th and char_crop.shape[1] >= tw:
                res_r = self._match_player_feature(char_crop, tpl_r, mask_r)
                self.mask_player_match_scores(res_r,(x1,y1),tpl_r.shape,self.player_exclusions_for_frame(gray_frame.shape))
                _, score_r, _, loc_r = cv2.minMaxLoc(res_r)
                res_l = self._match_player_feature(char_crop, tpl_l, mask_l)
                self.mask_player_match_scores(res_l,(x1,y1),tpl_l.shape,self.player_exclusions_for_frame(gray_frame.shape))
                _, score_l, _, loc_l = cv2.minMaxLoc(res_l)

                diff = score_r - score_l
                best_s = max(score_r, score_l)
                best_loc = loc_r if score_r >= score_l else loc_l
                self.last_facing_scores = (float(score_r), float(score_l))

                if best_s >= FACING_FEATURE_VISIBLE_SCORE:
                    self.last_feature_bbox = (
                        x1 + best_loc[0], y1 + best_loc[1], tw, th
                    )

                candidate = "right" if diff > 0.0 else "left"
                margin = abs(diff)

                if not update_direction:
                    # Feature visibility is already recorded above.  Do not
                    # mutate current_facing or its pending debounce state.
                    return self.current_facing, best_s, False

                # 挥刀/受击帧的典型特征是两边都只有约 0.35~0.55，旧逻辑
                # 仅凭 0.005 的分差就会翻向。低分或近似平局一律维持最近
                # 一次可靠朝向，不累计候选。
                if (
                    best_s < FACING_SWITCH_MIN_SCORE
                    or margin < FACING_SWITCH_MIN_MARGIN
                ):
                    self._facing_pending_direction = None
                    self._facing_pending_count = 0
                    retained_score = (
                        score_r if self.current_facing == "right" else score_l
                    )
                    return self.current_facing, retained_score, False

                if candidate == self.current_facing:
                    self._facing_pending_direction = None
                    self._facing_pending_count = 0
                    return self.current_facing, best_s, False

                # 清晰转身帧立即生效；中等质量证据需连续两帧一致，既不
                # 拖慢正常转向，也不会被单帧技能光效翻转。
                if (
                    best_s >= FACING_SWITCH_IMMEDIATE_SCORE
                    and margin >= FACING_SWITCH_IMMEDIATE_MARGIN
                ):
                    self.current_facing = candidate
                    self._facing_pending_direction = None
                    self._facing_pending_count = 0
                else:
                    if self._facing_pending_direction == candidate:
                        self._facing_pending_count += 1
                    else:
                        self._facing_pending_direction = candidate
                        self._facing_pending_count = 1
                    if self._facing_pending_count >= 2:
                        self.current_facing = candidate
                        self._facing_pending_direction = None
                        self._facing_pending_count = 0

                current_score = (
                    score_r if self.current_facing == "right" else score_l
                )
                return self.current_facing, current_score, False

        # Feature-only callers must not receive a synthetic direction
        # confidence when no feature crop/template was actually matchable.
        return self.current_facing, (0.8 if update_direction else 0.0), False


    def _uses_camera_prior(self):
        return (getattr(self, 'attack_config', None) or {}).get('player_localization_mode', 'legacy') == 'world_camera'


    def _player_vote_accepted(self, screen, context, now, width):
        prior = getattr(self, '_player_camera_prior', None)
        if self._uses_camera_prior() and prior is not None and prior.packet and prior.packet['anchored']:
            accepted = prior.accepts(screen)
            expected = prior.packet['screen']
            self._minimap_player_guard.last_decision = dict(mode='world_camera', candidate=tuple(screen),
                expected=expected, residual=tuple(screen[i]-expected[i] for i in (0,1)),
                camera_world=prior.packet['camera_world'], sigma=prior.packet['sigma'],
                uncertain=prior.conflicted)
            return accepted
        return self._minimap_player_guard.accepts(screen, context, now, width)


    def _publish_camera_estimate(self, context, now, shape):
        prior = getattr(self, '_player_camera_prior', None)
        packet = prior.packet if prior is not None else None
        if not self._uses_camera_prior() or not PlayerCameraPrior.fresh(context, now) or not packet or not packet['estimated']:
            return False
        px, py = (int(round(v)) for v in packet['screen'])
        if self._point_excluded(px, py, 'player'):
            return False
        bw, bh = getattr(self, 'player_bbox_size', (65, 100))
        self.last_player_pos = (px, py)
        self.last_player_bbox = (px-bw//2, py-bh, bw, bh)
        self.last_player_source = 'world_camera_estimate'
        self.last_feature_bbox = None
        if callable(getattr(self, 'player_location_log_fn', None)) and now-getattr(self, '_last_camera_estimate_log_at', -1e9) >= 5:
            self._last_camera_estimate_log_at = now
            self.player_location_log_fn(f"🔎 [黄点镜头估算] 世界={packet['world']} "
                f"镜头={tuple(round(v,1) for v in packet['camera_world'])} 屏幕=({px},{py}) "
                f"σ={tuple(round(v,1) for v in packet['sigma'])} 搜索={packet['roi']}；非真实匹配")
        # No writes to last_player_time / last_player_observed_time here.
        return True


    def _player_motion_context(self, frame, regions):
        mode = self._uses_camera_prior()
        if getattr(self, '_player_prior_mode', None) != mode:
            if getattr(self, '_player_prior_mode', None) is not None:
                self.reset_player_tracking(clear_monsters=False)
            self._player_prior_mode = mode
        getter = getattr(self, 'player_location_context_getter', None)
        frame_getter = getattr(self,'player_location_frame_context_getter',None)
        context = None
        if callable(getter):
            try:
                context = frame_getter(frame) if callable(frame_getter) else getter()
            except Exception:
                pass
        now = time.perf_counter()
        guard = getattr(self, '_minimap_player_guard', None)
        self._player_camera_input_state = (context or {}).get('camera_input_state')
        self.last_player_frame_alignment = dict(
            same_frame=bool((context or {}).get('same_frame')),
            alignment_age_ms=(context or {}).get('alignment_age_ms'),
            input_frame_seq=(context or {}).get('input_frame_seq'),
            world_frame_seq=(context or {}).get('world_frame_seq'),
            frame_at=(context or {}).get('frame_at'))
        if guard is not None and guard.note_teleport(context, now):
            self.player_vx = self.player_vy = 0.
            if callable(getattr(self, 'player_location_log_fn', None)):
                self.player_location_log_fn('🔎 [瞬移人物重定位] 停止旧屏幕坐标外推，等待连续真实定位确认')
        if not MinimapPlayerGuard.fresh(context, now):
            if mode:
                self._player_camera_prior.update(context, now, frame.shape)
            return context
        motion = getattr(self, '_player_background_motion', None)
        if motion is None:
            motion = self._player_background_motion = BackgroundMotion(
                resize_mode=(getattr(self, 'attack_config', None) or {}).get('player_flow_resize_mode', 'two_stage'))
        fh, fw = frame.shape[:2]
        flow_now = context.get('frame_at',now)
        if flow_now-motion.at >= .06 or motion.key != (context.get('map_id'), fh, fw):
            excluded = [(r['x'],r['y'],r['w'],r['h']) for r in regions]
            box = self.last_player_bbox
            if box:
                x,y,w,h = box
                excluded.append((x-40,y-30,w+80,h+80))
            for monster in getattr(self, 'tracked_monsters', ()):
                x,y,w,h = monster.bbox
                excluded.append((x-8,y-15,w+16,h+30))
            flow_started = time.perf_counter_ns()
            motion.observe(frame, excluded, context.get('frame_at',now), context.get('map_id'))
            self.player_stage_timings.add('background_flow',flow_started)
            for key, value in motion.last_timings_ms.items():
                self.player_stage_timings.current[key] = value
        context = dict(context, camera_offset=tuple(motion.offset), camera_epoch=motion.epoch,
                       camera_valid=motion.valid, camera_observed_at=motion.at,
                       camera_quality=getattr(motion,'quality',1.))
        if mode:
            camera_started = time.perf_counter_ns()
            self._player_camera_prior.update(context, now, frame.shape, getattr(self, 'player_bbox_size', (65, 100)))
            self.player_stage_timings.add('camera_prior',camera_started)
        if guard is not None and guard.note_motion_gap(context,now):
            self.player_vx = self.player_vy = 0.
            if callable(getattr(self,'player_location_log_fn',None)):
                if context.get('world_basis') != guard.anchor_basis:
                    self.player_location_log_fn(f"🔎 [人物坐标基准失效] 小地图换算基准已更新，"
                        f"旧={guard.anchor_basis} 新={context.get('world_basis')}；停止旧锚点外推并重新确认")
                else:
                    self.player_location_log_fn('🔎 [镜头断续人物重定位] 黄点已移动但镜头参考断开，暂停旧坐标攻击并重新确认')
        return context


    def _advance_retained_player(self, context, now, shape):
        """Move the DISPLAY estimate, never renew actual template observation time."""
        if self._uses_camera_prior():
            if self._player_camera_prior.conflicted:
                # A missing world conversion cannot invalidate independently
                # verified screen text. Keep it ONLY as a local search seed;
                # no camera projection, freshness renewal or retained permission.
                if self._recent_complete_name_without_world(context, now, shape):
                    return
                self.last_player_pos = self.last_player_bbox = None
                return
            if self.last_player_source == 'world_camera_estimate':
                if not self._publish_camera_estimate(context, now, shape):
                    self.last_player_pos = self.last_player_bbox = None
                return
            packet = self._player_camera_prior.packet
            if packet and packet['estimated']:
                projected = packet['screen']
            else:
                return
        else:
            projected = None
        guard = getattr(self, '_minimap_player_guard', None)
        if self.last_player_pos is None or guard is None:
            return
        if not self._uses_camera_prior():
            projected = guard.retained_screen(context, now)
        if projected is None:
            return
        x,y = projected
        if not 0 <= x < shape[1] or not 0 <= y < shape[0] or self._point_excluded(x,y,'player'):
            return
        x, y = min(shape[1]-1,int(round(x))), min(shape[0]-1,int(round(y)))
        self.last_player_pos = (x,y)
        if self.last_player_bbox is not None:
            _,_,w,h = self.last_player_bbox
            self.last_player_bbox = (x-w//2,y-h,w,h)


    def _commit_player_location(self, vote, context, frame_width, strong=False, reset_velocity=False, identity_external=False):
        pfx, pfy = vote[:2]
        if self._point_excluded(pfx, pfy, 'player'):
            return False, None, None
        now = time.perf_counter()
        if reset_velocity:
            self.player_vx = self.player_vy = 0.
        elif self.last_player_pos is not None and self.last_player_time > 0:
            dt = max(.005, min(.5, now-self.last_player_time))
            self.player_vx = .55*self.player_vx + .45*(pfx-self.last_player_pos[0])/dt
            self.player_vy = .55*self.player_vy + .45*(pfy-self.last_player_pos[1])/dt
        self.last_player_pos = (pfx,pfy)
        self.last_player_time = self.last_player_observed_time = now
        self.last_player_source = vote[3]
        self.last_player_matched_this_frame = True
        self._complete_name_observation = (dict(at=now, map_id=(context or {}).get('map_id'),
            shape=tuple(getattr(self, '_player_prior_frame_shape', ())[:2]), context=context)
            if identity_external and vote[3] == 'nametag_text' else None)
        self.feature_identity_blocked=False
        identity=getattr(self,'feature_identity',None)
        if identity is not None:
            identity.observe(getattr(self,'_identity_current_frame',None),(pfx,pfy),context,
                (context or {}).get('frame_at',now),external=identity_external)
        if identity_external:
            identity.learn_feature_geometry(getattr(self,'_identity_current_frame',None),(pfx,pfy),
                self.last_feature_bbox,self.two_stage_profile,(context or {}).get('frame_at',now))
            self.last_feature_identity=None
        elif vote[3].startswith('two_stage_continuity_') and self.last_feature_bbox:
            self.last_feature_identity=dict(state='confirmed',confirmed=True,count=1,
                policy=identity.policy if identity else 'strict',
                reason='trusted_visual_history',origin=identity.origin if identity else 'none',
                candidate=dict(feet=(pfx,pfy),bbox=self.last_feature_bbox,score=vote[2]/1.8))
        self._minimap_player_guard.confirm((pfx,pfy), context, now, strong=strong,
                                          force=self._uses_camera_prior())
        if self._uses_camera_prior():
            self._player_camera_prior.confirm((pfx,pfy), context, now,
                                               getattr(self, '_player_prior_frame_shape', (768, frame_width)),
                                               allow_defer=strong or vote[3] == 'nametag_text')
        if vote[3] == 'wall_nametag_partial' and callable(self.player_location_log_fn) and now-self._last_player_location_log_at >= 5:
            self._last_player_location_log_at = now
            self.player_location_log_fn(f"🔎 [墙侧联合定位] 新鲜黄点世界={context['world']} + 名牌独立残片，人物屏幕=({pfx},{pfy})")
        bw,bh = getattr(self, 'player_bbox_size', (int(frame_width*.04),55))
        self.last_player_bbox = (pfx-bw//2,pfy-bh,bw,bh)
        return True, (pfx,pfy), self.last_player_bbox


    def player_localization_is_fresh(self, now=None):
        now = time.perf_counter() if now is None else now
        if getattr(self,'feature_identity_blocked',False):return False
        if self.last_player_source == 'world_camera_estimate':
            return False
        if self.player_localization_conflicted:
            return False
        if self.last_player_pos is None or not 0 <= now-self.last_player_observed_time <= .5:
            return False
        if self.last_player_source == 'wall_nametag_partial':
            try:
                context = self.player_location_context_getter()
                return MinimapPlayerGuard.fresh(context, time.perf_counter()) and bool(context.get('wall_side'))
            except Exception:
                return False
        return True


    @property
    def player_localization_conflicted(self):
        """Teleport/recovery uncertainty is distinct from ordinary occlusion."""
        proof = getattr(self, '_complete_name_observation', None)
        if (self._uses_camera_prior() and proof and self.last_player_matched_this_frame and self.last_player_source == 'nametag_text'
                and self._recent_complete_name_without_world(proof['context'], time.perf_counter(),
                    getattr(self, '_player_prior_frame_shape', ()))
                and 0 <= time.perf_counter()-proof['at'] <= .25):
            # This frame has actual full identity text, not a world prediction.
            # Leave both world guards intact: navigation/estimates remain blocked.
            return False
        guard = getattr(self, '_minimap_player_guard', None)
        prior = getattr(self, '_player_camera_prior', None)
        return bool((guard is not None and guard.uncertain)
                    or (self._uses_camera_prior() and prior is not None and prior.conflicted))

    def _recent_complete_name_without_world(self, context, now, shape):
        proof = getattr(self, '_complete_name_observation', None)
        return bool(proof and self.last_player_source == 'nametag_text'
            and self.last_player_pos is not None and context
            and not PlayerCameraPrior.fresh(context, now)
            and proof['map_id'] == context.get('map_id')
            and proof['shape'] == tuple(shape[:2]) and 0 <= now-proof['at'] < .6)


    def detect_player(self, frame: np.ndarray) -> Tuple[bool, Optional[Tuple[int, int]], Optional[Tuple[int, int, int, int]]]:
        self._adapt_player_templates(frame)
        self.last_player_matched_this_frame = False
        self._identity_current_frame=frame
        self.last_feature_identity=None
        self.feature_identity_blocked=bool(getattr(getattr(self,'feature_identity',None),'pending',None))
        self.last_player_joint_evidence = None
        timing = self.player_stage_timings
        timing.current = {}
        token = active_player_timings.set(timing)
        started = time.perf_counter_ns()
        self._name_diagnostics=NameplateDiagnostics()
        self._name_frame_at=None
        result=(False,None,None)
        try:
            result=self._detect_player_impl(frame)
            return result
        except Exception as exc:
            self._name_diagnostics.note('pipeline','exception',error=type(exc).__name__)
            raise
        finally:
            active_player_timings.reset(token)
            timing.add('localization_total',started)
            self.last_player_timings_ms = timing.finish()
            report=self._name_diagnostics.snapshot()
            report.update(found=bool(result[0]),observed=bool(self.last_player_matched_this_frame),
                          source=self.last_player_source if result[0] else 'none',feet=result[1],
                          frame_at=self._name_frame_at,
                          elapsed_ms=self.last_player_timings_ms.get('nameplate',0.))
            self.last_nameplate_diagnostics=report
            now=time.perf_counter()
            # Structured details are available every frame; terminal output is
            # limited to an unsuccessful scheduled scan at most once per 10s.
            if report['counts'].get('scan') and not self.last_player_matched_this_frame \
                    and callable(self.player_location_log_fn) and now-self._last_nameplate_log_at>=10.:
                self._last_nameplate_log_at=now
                reasons={k:v for k,v in report['counts'].items() if k not in ('scan','glyph_candidates','glyph_verified')}
                self.player_location_log_fn(f"🔎 [名牌诊断] 真实匹配=否 输出={report['source']} 原因={reasons}")


    def _detect_player_impl(self, frame: np.ndarray) -> Tuple[bool, Optional[Tuple[int, int]], Optional[Tuple[int, int, int, int]]]:
        """
        工业级抗遮挡多部件空间投票 + 色彩门控定位引擎 (统一标准脚底 Foothold 锚点):
          1. 采用名字牌/角色身体多部件空间投票
          2. 最终输出的 player_pos (pfx, pfy) 严格对齐角色站立脚底线 (Foothold Contact Line)
          3. player_bbox 底部贴合脚底，向上紧密包裹角色全身
        """
        # A feature box is evidence from exactly one frame.  Never let a box
        # found on the ground survive after the character climbs onto a rope
        # where the feature becomes occluded.
        self.last_feature_bbox = None
        if frame is None or frame.size == 0:
            self._name_diagnostics.note('pipeline','empty_frame')
            return False, None, None

        fh, fw = frame.shape[:2]
        self._player_prior_frame_shape = frame.shape
        player_exclusions = self._sync_player_exclusions(frame.shape)
        context = self._player_motion_context(frame, player_exclusions)
        self._name_frame_at=(context or {}).get('frame_at',(context or {}).get('observed_at'))
        self._advance_retained_player(context, time.perf_counter(), frame.shape)
        names_enabled = getattr(self, 'name_matching_enabled', True)
        if not names_enabled:self._name_diagnostics.note('pipeline','name_matching_disabled')
        features_enabled = getattr(self, 'feature_matching_enabled', True)
        player_parts = self.player_parts if names_enabled else []
        if getattr(self, 'visual_matching_suppressed', False) or not (names_enabled or features_enabled):
            self._name_diagnostics.note('pipeline','visual_matching_suppressed')
            # Inject an actual detector miss, not a painted-over preview. Keep
            # yellow/camera/flow running; NO name, costume, facing or wall rescue.
            self.last_feature_bbox = None
            if self._publish_camera_estimate(context, time.perf_counter(), frame.shape):
                return True, self.last_player_pos, self.last_player_bbox
            self.last_player_pos = self.last_player_bbox = None
            self.last_player_source = 'none'
            return False, None, None
        if not player_parts and not (features_enabled and self.two_stage_profile):
            if names_enabled:self._name_diagnostics.note('pipeline','invalid_glyph_template')
            return False, None, None
        # Once jointly established, verify the small visible strip locally first.
        # If it disappears, fall back to the unchanged full name/body detector.
        if names_enabled and self.last_player_source == 'wall_nametag_partial' and self.last_player_pos is not None:
            now = time.perf_counter()
            full_part = next((p for p in player_parts if p[0] == 'nametag_full'), None)
            partial = wall_nametag_candidates(frame, full_part, context, player_exclusions,
                                             self.mask_player_match_scores, now, self.last_player_pos)
            if partial and self._player_vote_accepted(partial[0][:2], context, now, fw):
                return self._commit_player_location(partial[0], context, fw)
        bgr_frame = frame if len(frame.shape) == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        gray_frame = None  # 延迟按需加载，局部追踪时不执行昂贵的全屏转灰度，耗时仅 0.01ms
        strong_name_votes = []
        recovery_name_votes = []
        complete_glyph_votes = []
        joint_name_votes = []
        continuity_features = {}
        identity_feature_candidates=[]
        verified_identity_features={}
        joint_evidence = {}
        global_text_votes = None
        global_text_pending = False
        recovered_location = False
        name_identity = getattr(self, 'nameplate_identity', None) if names_enabled else None
        has_text_identity = name_identity is not None and name_identity.gray is not None
        if names_enabled and not has_text_identity:self._name_diagnostics.note('pipeline','invalid_glyph_template')
        full_name_part = next((p for p in player_parts if p[0] == 'nametag_full'), None)
        identity_cache = {}
        glyph_evidence_by_feet = {}
        # A frame/candidate has immutable pixels. Reuse verification in scoring
        # and final publish, but never cache evidence across frames/occlusions.
        costume_cache = {}
        feature_cache = {}
        camera_packet = self._player_camera_prior.packet if self._uses_camera_prior() else None
        force_reacquire = getattr(self, '_force_visual_reacquire', False)
        self._force_visual_reacquire = False
        trusted_camera = bool(not force_reacquire and camera_packet and camera_packet['estimated']
                              and not self._minimap_player_guard.uncertain)
        # Bootstrap uncertainty can cover the whole 1080p screen. Never run
        # that expensive search in the yellow/camera update thread.
        async_bootstrap = bool(self._uses_camera_prior() and has_text_identity
                               and not trusted_camera and fw*fh>1000000)

        def _feature_bounds(rx1, ry1, rx2, ry2, template):
            if not trusted_camera:
                return rx1, ry1, rx2, ry2
            px, py = camera_packet['screen']
            sx, sy = camera_packet['sigma']
            profile = self.two_stage_profile or {}
            margin_x, margin_y = max(32., 3*sx), max(32., 3*sy)
            off_x = abs(profile.get('offset_from_center_x', 0))
            off_y = profile.get('offset_from_feet_y', self.costume_feet_offset_y)
            th, tw = template.shape[:2]
            return (max(rx1, int(np.floor(px-off_x-tw/2-margin_x))),
                    max(ry1, int(np.floor(py-off_y-th-margin_y))),
                    min(rx2, int(np.ceil(px+off_x+tw/2+margin_x))),
                    min(ry2, int(np.ceil(py-off_y+margin_y))))

        def _feature_scores(gray, template, mask, bounds):
            key = (tuple(bounds), id(template), id(mask))
            if key not in feature_cache:
                feature_cache[key] = self._match_player_feature(gray, template, mask)
            return feature_cache[key]

        def _name_identity_ok(pfx, pfy):
            if not has_text_identity or full_name_part is None:
                return True
            key = (pfx, pfy)
            if key not in identity_cache:
                _, _, template, off_x, off_y = full_name_part
                th, tw = template.shape[:2]
                nx = int(np.floor(pfx + off_x - tw/2))
                ny = int(round(pfy - off_y))
                guard = self._minimap_player_guard
                partial = (guard.anchor_strong and MinimapPlayerGuard.fresh(context, time.perf_counter())
                           and self._player_vote_accepted((pfx,pfy), context, time.perf_counter(), fw))
                # Odd-width nameplates have half-pixel centers. Rounding the
                # foot to int loses that bit; check both valid raster origins.
                checks=[];identity_cache[key]=False
                for xx in (nx,nx+1):
                    if xx<0 or ny<0 or xx+tw>fw or ny+th>fh:continue
                    check=name_identity.assess(bgr_frame[ny:ny+th,xx:xx+tw],allow_partial=partial)
                    checks.append(dict(origin=(xx,ny),evidence=check))
                    if check['accepted']:
                        identity_cache[key]=True
                        break
                if not identity_cache[key]:
                    self._name_diagnostics.note('identity','glyph_identity_rejected',feet=key,checks=checks)
            return identity_cache[key]

        def _check_color_profile(patch_bgr, tpl_bgr, evidence=None):
            if not self.nametag_color_profile or patch_bgr.size == 0 or patch_bgr.shape != tpl_bgr.shape:
                return True
            prof = self.nametag_color_profile
            patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
            if prof.get("is_adaptive"):
                hl, hh = prof["h_range"]
                sl, sh = prof["s_range"]
                vl, vh = prof["v_range"]
                hits = np.count_nonzero(cv2.inRange(patch_hsv, np.array([hl, sl, vl], dtype=np.uint8),
                                                              np.array([hh, sh, vh], dtype=np.uint8)))
                ratio = float(hits) / float(patch_bgr.shape[0] * patch_bgr.shape[1])
                min_ratio = max(0.04, prof["expected_ratio"] * 0.30)
                if evidence is not None:evidence.update(mode='adaptive',ratio=ratio,minimum=min_ratio,
                                                        hue_range=[hl,hh],saturation_min=sl,value_min=vl)
                return ratio >= min_ratio
            elif prof.get("is_cyan_blue", True):
                blue_cnt = np.count_nonzero(cv2.inRange(patch_hsv, np.array([85, 45, 120]), np.array([115, 255, 255])))
                blue_ratio = blue_cnt / float(patch_bgr.shape[0] * patch_bgr.shape[1])
                if evidence is not None:evidence.update(mode='cyan_blue',ratio=float(blue_ratio),minimum=.10)
                return blue_ratio >= 0.10
            else:
                diff = np.mean(np.abs(patch_bgr.astype(float) - tpl_bgr.astype(float)))
                if evidence is not None:evidence.update(mode='colour_difference',difference=float(diff),maximum=60.)
                return diff <= 60.0

        def _check_feature_color(
            patch_bgr: np.ndarray,
            feature_mask: Optional[np.ndarray] = None,
        ) -> bool:
            """
            两段式核心特征色彩门控：
            验证候选区域的色彩分布是否与标定的特征（如魔法帽、服饰、发色）相符，
            杜绝暗色树皮、木质平台或天空背景仅凭灰度边缘虚假匹配。
            """
            if not self.two_stage_profile or "color_profile" not in self.two_stage_profile:
                return True
            if patch_bgr is None or patch_bgr.size == 0:
                return False
            cp = self.two_stage_profile["color_profile"]
            patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV) if len(patch_bgr.shape) == 3 else None
            if patch_hsv is None:
                return True

            if feature_mask is not None and feature_mask.shape == patch_hsv.shape[:2]:
                valid = feature_mask > 0
                if int(np.count_nonzero(valid)) < 8:
                    return False
            else:
                valid = np.ones(patch_hsv.shape[:2], dtype=bool)

            p_s = float(np.mean(patch_hsv[:, :, 1][valid]))
            p_h = float(np.mean(patch_hsv[:, :, 0][valid]))

            if cp.get("is_saturated", False):
                min_s = max(30.0, cp["s_mean"] * 0.35)
                if p_s < min_s:
                    return False
                if abs(p_s - cp["s_mean"]) > 95.0:
                    return False
                h_dist = min(abs(p_h - cp["h_mean"]), 180.0 - abs(p_h - cp["h_mean"]))
                if h_dist > 35.0:
                    return False
            else:
                bgr_diff = sum(
                    abs(float(np.mean(patch_bgr[:, :, c][valid])) - cp["bgr_mean"][c])
                    for c in range(3)
                ) / 3.0
                if bgr_diff > 75.0:
                    return False
            return True

        def _verify_costume_uncached(pfx: int, pfy: int) -> Tuple[bool, float]:
            """
            服饰/魔法帽双重保险核验：
            在脚底 pfy 上方头部区域极速匹配帽子/服饰，并执行色彩门控。
            同时匹配原图和水平镜像（支持左右转向切换），保留原有门限与色彩校验。
            """
            if self.costume_template_gray is None or not getattr(self, "enable_costume_verification", True):
                return True, 1.0

            c_w, c_h = self.costume_size
            bw, bh = getattr(self, "player_bbox_size", (55, 60))
            hy1 = max(0, pfy - bh - 25)
            hy2 = min(fh, pfy - 10)
            hx1 = max(0, pfx - max(35, c_w // 2 + 15))
            hx2 = min(fw, pfx + max(35, c_w // 2 + 15))

            if (hy2 - hy1) < c_h or (hx2 - hx1) < c_w:
                return False, 0.0

            head_roi = bgr_frame[hy1:hy2, hx1:hx2]
            head_gray = cv2.cvtColor(head_roi, cv2.COLOR_BGR2GRAY) if len(head_roi.shape) == 3 else head_roi

            res_norm = self._match_player_feature(
                head_gray, self.costume_template_gray, self.costume_template_mask
            )
            self.mask_player_match_scores(res_norm,(hx1,hy1),self.costume_template_gray.shape,player_exclusions)
            _, v_norm, _, loc_norm = cv2.minMaxLoc(res_norm)

            res_flip = self._match_player_feature(
                head_gray,
                self.costume_template_flipped_gray,
                self.costume_template_flipped_mask,
            )
            self.mask_player_match_scores(res_flip,(hx1,hy1),self.costume_template_flipped_gray.shape,player_exclusions)
            _, v_flip, _, loc_flip = cv2.minMaxLoc(res_flip)

            best_score = max(v_norm, v_flip)
            best_loc = loc_norm if v_norm >= v_flip else loc_flip
            best_mask = (
                self.costume_template_mask
                if v_norm >= v_flip else self.costume_template_flipped_mask
            )
            lx, ly = best_loc
            patch_head = head_roi[ly:ly+c_h, lx:lx+c_w]
            if not _check_feature_color(patch_head, best_mask):
                return False, 0.0

            # 特征框激活线与核验通过门限同步绑定基础准入门限
            th = self.player_feature_threshold
            if best_score >= th:
                self.last_feature_bbox = (hx1 + lx, hy1 + ly, c_w, c_h)

            return (best_score >= th), best_score

        def _verify_costume(pfx: int, pfy: int) -> Tuple[bool, float]:
            if self.costume_template_gray is None or not getattr(self, 'enable_costume_verification', True):
                return True, 1.0
            key = (pfx, pfy)
            if key not in costume_cache:
                result = _verify_costume_uncached(pfx, pfy)
                # Failed verification must not restore another candidate's box.
                # A successful hit restores its OWN current-frame box, even after
                # final publication explicitly clears last_feature_bbox.
                costume_cache[key] = (result, self.last_feature_bbox if result[0] else None)
            result, feature_bbox = costume_cache[key]
            if feature_bbox is not None:
                self.last_feature_bbox = feature_bbox
            return result

        def _scan_name_text(rx1, ry1, rx2, ry2):
            if not has_text_identity or full_name_part is None:
                return []
            roi = bgr_frame[ry1:ry2,rx1:rx2]
            if roi.size == 0:
                return []
            _, tpl_bgr, tpl_g, off_x, off_y = full_name_part
            th, tw = tpl_g.shape[:2]
            result = []
            # Mask actual UI footprints before peak selection. Subtracting UI
            # into disjoint rectangles creates artificial full-height seams:
            # a name above the HUD can straddle a seam without touching the HUD.
            def mask_text(scores):
                gx,gy,_,_ = name_identity.rect
                self.mask_player_match_scores(scores,(rx1-gx,ry1-gy),tpl_g.shape,player_exclusions)
            name_started = time.perf_counter_ns()
            evidence_by_origin={}
            candidates = scan_verified_name(bgr_frame,name_identity,full_name_part,
                (rx1,ry1,rx2-rx1,ry2-ry1),score_filter=mask_text,
                allow_partial=self._minimap_player_guard.anchor_strong and MinimapPlayerGuard.fresh(context,time.perf_counter()),
                diagnostics=self._name_diagnostics,candidate_evidence=evidence_by_origin)
            self.player_stage_timings.add('nameplate',name_started)
            for pfx,pfy,score,complete,nx,ny in candidates:
                patch = bgr_frame[ny:ny+th,nx:nx+tw]
                evidence=evidence_by_origin.get((nx,ny),{})
                glyph_evidence_by_feet[(pfx,pfy)]=evidence
                if not complete and not _name_identity_ok(pfx,pfy):
                    self._name_diagnostics.note('identity','partial_identity_rejected',feet=(pfx,pfy))
                    continue
                color_evidence={}
                color_ok=_check_color_profile(patch,tpl_bgr,evidence=color_evidence)
                strong_glyph=complete and evidence.get('strong_glyph',False)
                if not color_ok:
                    self._name_diagnostics.note('colour','plate_colour_soft_bypass' if strong_glyph else 'plate_colour_rejected',
                                                feet=(pfx,pfy),evidence=evidence,colour=color_evidence)
                    if not strong_glyph:continue
                if complete:identity_cache[(pfx,pfy)]=True
                if complete:
                    complete_glyph_votes.append((pfx,pfy))
                if self._minimap_player_guard.can_recover_name(context,time.perf_counter()):
                    recovery_name_votes.append((pfx,pfy))
                c_ok,c_score = _verify_costume(pfx,pfy)
                if c_ok and c_score >= max(.80,self.player_feature_threshold):
                    feature = self.last_feature_bbox
                    if feature is not None:
                        fx,fy,cw,ch = feature
                        profile = self.two_stage_profile or {}
                        foot_y = fy+ch+profile.get('offset_from_feet_y',self.costume_feet_offset_y)
                        off = abs(profile.get('offset_from_center_x',0))
                        if min(abs(pfx-(fx+cw/2-off)),abs(pfx-(fx+cw/2+off))) <= 16 and abs(pfy-foot_y) <= 16:
                            strong_name_votes.append((pfx,pfy))
                result.append((pfx,pfy,float(score)*1.8,'nametag_text'))
            return result

        def _global_name_text():
            nonlocal global_text_votes,global_text_pending
            if global_text_pending:return None
            if trusted_camera or async_bootstrap:
                if global_text_votes is None:
                    # Whole-screen rescue is not on the prediction critical path.
                    # Old-frame coordinates only nominate small current-frame ROIs.
                    rescue = self._player_name_rescue
                    search_context=context or {}
                    key = (self._player_camera_prior.key, fw, fh,
                           search_context.get('world_basis') if async_bootstrap else search_context.get('camera_epoch'),
                           id(name_identity), id(self.two_stage_profile), features_enabled,
                           self.player_feature_threshold,
                           tuple((r['x'], r['y'], r['w'], r['h']) for r in player_exclusions))
                    candidates = rescue.take(key, search_context.get('frame_at', time.perf_counter()))
                    if candidates is not None:
                        self._name_diagnostics.note('background','background_result',
                            role='nomination_only_current_frame_reverification_required',
                            candidates=len(candidates),diagnostics=rescue.last_diagnostics)
                    specs=[]
                    if async_bootstrap and features_enabled and self.enable_two_stage_feature and self.two_stage_profile:
                        profile=self.two_stage_profile
                        for tag,sign in (('r',-1),('l',1)):
                            tpl=profile.get('feature_'+tag+'_gray')
                            if tpl is not None:
                                specs.append((tpl,profile.get('feature_'+tag+'_mask'),
                                    sign*profile.get('offset_from_center_x',0),profile.get('offset_from_feet_y',0)))
                    submitted=rescue.submit(key, search_context.get('frame_at', time.perf_counter()), bgr_frame,
                                  name_identity, full_name_part, player_exclusions, self.mask_player_match_scores,
                                  feature_specs=tuple(specs),interval=.5 if async_bootstrap else .25)
                    self._name_diagnostics.note('background','background_search_submitted' if submitted else 'background_search_pending')
                    global_text_votes = []
                    for proposal in candidates or ():
                        px,py=proposal[:2]
                        bounds=(max(0,px-100),max(0,py-120),min(fw,px+100),min(fh,py+70))
                        global_text_votes.extend(_scan_name_text(*bounds))
                        if len(proposal)>6 and proposal[6]=='feature_proposal' and not global_text_votes:
                            global_text_votes.extend(_joint_name_feature(*bounds,nominated_feet=(px,py)))
                    if candidates is None:
                        # No completed job is NOT an observed empty scene. It
                        # must not clear an independent identity sequence.
                        global_text_votes=None;global_text_pending=True
                return global_text_votes
            if global_text_votes is None and (time.perf_counter()-getattr(self,'_last_name_text_global_at',-1e9) >= .12):
                self._last_name_text_global_at = time.perf_counter()
                global_text_votes = _scan_name_text(0,0,fw,fh)
            elif global_text_votes is None:
                self._name_diagnostics.note('search','global_search_throttled')
            return global_text_votes

        def _scan_roi(rx1, ry1, rx2, ry2, allow_early_exit: bool = True):
            roi_bgr = bgr_frame[ry1:ry2, rx1:rx2]
            if roi_bgr.size == 0:
                return []
            roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if len(roi_bgr.shape) == 3 else roi_bgr
            votes = []
            if has_text_identity and not (self._minimap_player_guard.anchor_strong
                                          and MinimapPlayerGuard.fresh(context,time.perf_counter())):
                # Without yellow-backed identity, repeating decorative border
                # scans cannot supply the missing glyphs and only wastes CPU.
                return []

            # 1. 主力定位：优先以完整名牌做单模快速匹配 (Early-Exit)
            full_part = next((p for p in player_parts if p[0] == "nametag_full"), None)
            if full_part is not None:
                pname, tpl_bgr, tpl_g, off_x, off_y = full_part
                if tpl_g is not None and tpl_g.shape[0] <= roi_gray.shape[0] and tpl_g.shape[1] <= roi_gray.shape[1]:
                    res = cv2.matchTemplate(roi_gray, tpl_g, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    lx, ly = max_loc
                    if max_val >= 0.65:
                        patch = roi_bgr[ly:ly+tpl_g.shape[0], lx:lx+tpl_g.shape[1]]
                        if (_check_color_profile(patch, tpl_bgr) and _name_identity_ok(
                                int(round(rx1 + lx + tpl_g.shape[1] / 2.0 - off_x)),
                                int(round(ry1 + ly + off_y)))):
                            pfx = int(round(rx1 + lx + tpl_g.shape[1] / 2.0 - off_x))
                            pfy = int(round(ry1 + ly + off_y))
                            if (self._minimap_player_guard.can_recover_name(context,time.perf_counter())
                                    and name_recovery_evidence(patch,tpl_bgr)):
                                recovery_name_votes.append((pfx,pfy))
                            # 服饰/头部特征辅助核验 + 视觉朝向判定 (仅作为加权加分，不一票否决名牌)
                            c_ok, c_score = _verify_costume(pfx, pfy)
                            if max_val >= .90 and c_ok and c_score >= max(.80,self.player_feature_threshold):
                                feature = self.last_feature_bbox
                                if feature is not None and self.costume_template_gray is not None:
                                    fx,fy,cw,ch = feature
                                    profile = self.two_stage_profile or {}
                                    foot_y = fy+ch+profile.get('offset_from_feet_y',self.costume_feet_offset_y)
                                    offset_x = abs(profile.get('offset_from_center_x',0))
                                    x_error = min(abs(pfx-(fx+cw/2-offset_x)),abs(pfx-(fx+cw/2+offset_x)))
                                    if x_error <= 16 and abs(pfy-foot_y) <= 16:
                                        strong_name_votes.append((pfx,pfy))
                            boost = 1.3 if c_ok else (1.1 if c_score >= self.player_feature_threshold else 1.0)
                            if allow_early_exit and max_val >= 0.72:
                                return [(pfx, pfy, max_val * 1.5 * boost, pname)]
                            votes.append((pfx, pfy, max_val * 1.3 * boost, pname))

            # 2. 完整名牌受阻时，启动多部件空间分解联合投票
            for pname, tpl_bgr, tpl_g, off_x, off_y in player_parts:
                if trusted_camera and has_text_identity:
                    # Glyph search already tested complete/allowed broad partial
                    # names. Decorative fragments add no independent identity.
                    continue
                if pname == "nametag_full" and votes:
                    continue
                if tpl_g is None or tpl_g.shape[0] > roi_gray.shape[0] or tpl_g.shape[1] > roi_gray.shape[1]:
                    continue
                res = cv2.matchTemplate(roi_gray, tpl_g, cv2.TM_CCOEFF_NORMED)

                # 多重峰值提取
                for _ in range(2):
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    threshold = 0.42 if pname == "nametag_full" else (0.44 if "nametag_anchor" in pname else (0.50 if "nametag" in pname else 0.70))
                    if max_val < threshold:
                        break

                    lx, ly = max_loc
                    patch = roi_bgr[ly:ly+tpl_g.shape[0], lx:lx+tpl_g.shape[1]]
                    if "nametag" in pname and not _check_color_profile(patch, tpl_bgr):
                        self._name_diagnostics.note('colour','part_colour_rejected',part=pname,
                                                    origin=(rx1+lx,ry1+ly),score=float(max_val))
                        cv2.rectangle(res, (max(0, lx-4), max(0, ly-4)),
                                      (min(res.shape[1], lx+tpl_g.shape[1]+4), min(res.shape[0], ly+tpl_g.shape[0]+4)), 0, -1)
                        continue

                    # 计算脚底 Foothold 坐标
                    pfx = int(round(rx1 + lx + tpl_g.shape[1] / 2.0 - off_x))
                    pfy = int(round(ry1 + ly + off_y))
                    if 'nametag' in pname and not _name_identity_ok(pfx,pfy):
                        cv2.rectangle(res, (max(0,lx-4),max(0,ly-4)),
                                      (lx+tpl_g.shape[1]+4,ly+tpl_g.shape[0]+4), -1, -1)
                        continue
                    if (pname in ('nametag_full','nametag_left','nametag_right','nametag_mid')
                            and max_val >= .70
                            and not any(abs(pfx-x)<=6 and abs(pfy-y)<=6 for x,y in strong_name_votes)
                            and not self._player_vote_accepted((pfx,pfy),context,time.perf_counter(),fw)):
                        # Pets can hide the other half of the name/medal. Keep
                        # the ORIGINAL part thresholds, but independently check
                        # an actual calibrated body feature at this same location.
                        c_ok,c_score = _verify_costume(pfx,pfy)
                        feature = self.last_feature_bbox
                        if (c_ok and c_score >= max(.80,self.player_feature_threshold)
                                and feature is not None and self.costume_template_gray is not None):
                            fx,fy,cw,ch = feature
                            profile = self.two_stage_profile or {}
                            foot_y = fy+ch+profile.get('offset_from_feet_y',self.costume_feet_offset_y)
                            offset_x = abs(profile.get('offset_from_center_x',0))
                            x_error = min(abs(pfx-(fx+cw/2-offset_x)),abs(pfx-(fx+cw/2+offset_x)))
                            if x_error <= 16 and abs(pfy-foot_y) <= 16:
                                strong_name_votes.append((pfx,pfy))
                    weight = 1.3 if "nametag" in pname else 0.8
                    votes.append((pfx, pfy, max_val * weight, pname))
                    break

            # 3. 辅助兜底救援：当名牌被遮挡或未匹配到时，启动两段式特征挽救定位 (需开启两段式特征开关)
            if (not votes and self.two_stage_profile and getattr(self, "enable_two_stage_feature", True)
                    and not (self._uses_camera_prior() and has_text_identity)):
                f_r = self.two_stage_profile.get("feature_r_gray")
                f_l = self.two_stage_profile.get("feature_l_gray")
                f_r_mask = self.two_stage_profile.get("feature_r_mask")
                f_l_mask = self.two_stage_profile.get("feature_l_mask")
                if f_r is not None and f_l is not None and roi_gray.shape[0] >= f_r.shape[0] and roi_gray.shape[1] >= f_r.shape[1]:
                    fx1, fy1, fx2, fy2 = _feature_bounds(rx1, ry1, rx2, ry2, f_r)
                    feature_roi = bgr_frame[fy1:fy2, fx1:fx2]
                    if feature_roi.shape[0] < f_r.shape[0] or feature_roi.shape[1] < f_r.shape[1]:
                        return votes
                    feature_gray = cv2.cvtColor(feature_roi, cv2.COLOR_BGR2GRAY)
                    feature_bounds = (fx1, fy1, fx2, fy2)
                    res_r = _feature_scores(feature_gray, f_r, f_r_mask, feature_bounds)
                    self.mask_player_match_scores(res_r, (fx1,fy1), f_r.shape, player_exclusions)
                    _, v_r, _, loc_r = cv2.minMaxLoc(res_r)
                    res_l = _feature_scores(feature_gray, f_l, f_l_mask, feature_bounds)
                    self.mask_player_match_scores(res_l, (fx1,fy1), f_l.shape, player_exclusions)
                    _, v_l, _, loc_l = cv2.minMaxLoc(res_l)

                    best_v = max(v_r, v_l)
                    # 基础准入门限门控，杜绝地图树皮、岩石等杂色低分虚假匹配
                    if best_v >= self.player_feature_threshold:
                        facing = "right" if v_r >= v_l else "left"
                        lx, ly = loc_r if v_r >= v_l else loc_l
                        best_feature_mask = f_r_mask if v_r >= v_l else f_l_mask
                        fw_tpl, fh_tpl = f_r.shape[1], f_r.shape[0]
                        patch_feat = feature_roi[ly:ly+fh_tpl, lx:lx+fw_tpl]

                        # 色彩门控过滤木质平台与背景
                        if _check_feature_color(patch_feat, best_feature_mask):
                            off_feet_y = self.two_stage_profile["offset_from_feet_y"]
                            off_center_x = self.two_stage_profile["offset_from_center_x"]

                            if facing == "right":
                                pfx = int(round(fx1 + lx + fw_tpl / 2.0 - off_center_x))
                            else:
                                pfx = int(round(fx1 + lx + fw_tpl / 2.0 + off_center_x))
                            pfy = int(round(fy1 + ly + fh_tpl + off_feet_y))

                            # 此处分数用于“人物在哪里”的兜底定位，不能同时
                            # 作为“人物朝哪边”的结论。攻击动画可能让反向模板
                            # 暂时略高；统一交给带质量门槛与防抖的朝向判定器。
                            self.last_feature_bbox = (fx1 + lx, fy1 + ly, fw_tpl, fh_tpl)
                            if best_v >= 0.75 and allow_early_exit:
                                return [(pfx, pfy, best_v * 1.8, f"two_stage_{facing}")]
                            votes.append((pfx, pfy, best_v * 1.5, f"two_stage_{facing}"))

            return votes

        def _joint_name_feature(rx1, ry1, rx2, ry2, nominated_feet=None):
            # Yellow -> camera ROI FIRST. No partial-name global search and no
            # bare costume bootstrap: two independent current-frame modalities.
            if (not has_text_identity or full_name_part is None or not camera_packet
                    or not PlayerCameraPrior.fresh(context,time.perf_counter())
                    or not self.two_stage_profile or not self.enable_two_stage_feature):
                return []
            profile=self.two_stage_profile
            prior_roi=camera_packet.get('roi')
            if not prior_roi: return []
            qx,qy,qw,qh=prior_roi
            rx1,ry1,rx2,ry2=max(rx1,qx),max(ry1,qy),min(rx2,qx+qw),min(ry2,qy+qh)
            if rx2<=rx1 or ry2<=ry1: return []
            candidates=[]
            threshold=max(.85,self.player_feature_threshold)
            for facing in ('right','left'):
                tag='r' if facing=='right' else 'l'
                tpl=profile.get('feature_'+tag+'_gray')
                mask=profile.get('feature_'+tag+'_mask')
                if tpl is None: continue
                th,tw=tpl.shape
                x1,y1,x2,y2=_feature_bounds(rx1,ry1,rx2,ry2,tpl)
                if nominated_feet is not None:
                    # Background proposals do not justify repeating a masked
                    # scan of the whole body/name ROI. Only refine its hat band.
                    px,py=nominated_feet
                    dx=abs(profile.get('offset_from_center_x',0))
                    dy=profile.get('offset_from_feet_y',self.costume_feet_offset_y)
                    x1=max(x1,round(px-dx-tw/2-48));x2=min(x2,round(px+dx+tw/2+48))
                    y1=max(y1,round(py-dy-th-24));y2=min(y2,round(py-dy+24))
                if x2-x1<tw or y2-y1<th: continue
                roi=cv2.cvtColor(bgr_frame[y1:y2,x1:x2],cv2.COLOR_BGR2GRAY)
                bounds=[(x1,y1,x2,y2)]
                if roi.size>200000:
                    # Initial camera uncertainty can span most of the screen.
                    # Nominate on a cheap pyramid; verify ORIGINAL pixels only.
                    scale=.35
                    small=cv2.resize(roi,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                    st=cv2.resize(tpl,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                    sm=cv2.resize(mask,(st.shape[1],st.shape[0]),interpolation=cv2.INTER_NEAREST) if mask is not None else None
                    if small.shape[0]<st.shape[0] or small.shape[1]<st.shape[1]: continue
                    coarse=self._match_player_feature(small,st,sm)
                    bounds=[]
                    for _ in range(4):
                        _,v,_,loc=cv2.minMaxLoc(coarse)
                        if v<.35: break
                        xx,yy=x1+round(loc[0]/scale),y1+round(loc[1]/scale)
                        bounds.append((max(x1,xx-12),max(y1,yy-12),min(x2,xx+tw+12),min(y2,yy+th+12)))
                        cv2.rectangle(coarse,(max(0,loc[0]-5),max(0,loc[1]-5)),(loc[0]+5,loc[1]+5),-1,-1)
                for bounds_ in bounds:
                    ax,ay,bx,by=bounds_
                    fine=roi if bounds_==(x1,y1,x2,y2) else cv2.cvtColor(bgr_frame[ay:by,ax:bx],cv2.COLOR_BGR2GRAY)
                    if fine.shape[0]<th or fine.shape[1]<tw: continue
                    scores=_feature_scores(fine,tpl,mask,bounds_)
                    self.mask_player_match_scores(scores,(ax,ay),tpl.shape,player_exclusions)
                    # Do not let one high-scoring wrong person hide runner-ups.
                    working=scores.copy()
                    for _ in range(3):
                        _,v,_,loc=cv2.minMaxLoc(working)
                        if v<threshold: break
                        fx,fy=ax+loc[0],ay+loc[1]
                        if _check_feature_color(bgr_frame[fy:fy+th,fx:fx+tw],mask):
                            dx=profile['offset_from_center_x']
                            px=round(fx+tw/2+(-dx if facing=='right' else dx))
                            py=round(fy+th+profile['offset_from_feet_y'])
                            px,py=self.feature_identity.feature_feet((fx,fy,tw,th),facing,(px,py))
                            if not self._point_excluded(px,py,'player'):
                                identity_feature_candidates.append(dict(feet=(px,py),score=float(v),bbox=(fx,fy,tw,th),facing=facing))
                            if (not camera_packet['anchored'] or self._player_vote_accepted((px,py),context,time.perf_counter(),fw)):
                                candidates.append((px,py,float(v),(fx,fy,tw,th)))
                        cv2.rectangle(working,(max(0,loc[0]-8),max(0,loc[1]-8)),(loc[0]+8,loc[1]+8),-1,-1)
            _,tpl_bgr,tpl_gray,off_x,off_y=full_name_part
            nh,nw=tpl_gray.shape
            started=time.perf_counter_ns()
            votes=[]
            for px,py,score,feature in candidates:
                origin=(px+off_x-nw/2,py-off_y)
                origins=name_identity.occluded_near(bgr_frame,origin)
                if not origins:self._name_diagnostics.note('joint','separated_glyphs_missing',feet=(px,py),feature_score=score,
                    feature_matched=True,identity_accepted=False,camera_anchored=camera_packet['anchored'],
                    reason_detail='Feature found, but too few unoccluded saved-name glyphs to establish identity.')
                for nx,ny,name_score in origins:
                    name_feet=(round(nx+nw/2-off_x),round(ny+off_y))
                    if max(abs(name_feet[0]-px),abs(name_feet[1]-py))>16:
                        self._name_diagnostics.note('joint','glyph_feature_geometry_rejected',
                                                    name_feet=name_feet,feature_feet=(px,py))
                        continue
                    if any(nx<r['x']+r['w'] and nx+nw>r['x'] and ny<r['y']+r['h'] and ny+nh>r['y']
                           for r in player_exclusions):
                        self._name_diagnostics.note('joint','joint_ui_excluded',origin=(nx,ny))
                        continue
                    if not _check_color_profile(bgr_frame[ny:ny+nh,nx:nx+nw],tpl_bgr):
                        self._name_diagnostics.note('joint','joint_plate_colour_rejected',origin=(nx,ny),glyph_ends_score=name_score)
                        continue
                    if self._point_excluded(px,py,'player'): continue
                    strong_name_votes.append((px,py));joint_name_votes.append((px,py))
                    votes.append((px,py,min(score,name_score)*1.8,'nametag_feature_joint'))
                    joint_evidence[(px,py)]=dict(feature_score=score,glyph_ends_score=name_score,
                        feature_bbox=feature,name_origin=(nx,ny),name_feet=name_feet,feature_feet=(px,py),
                        search_roi=(rx1,ry1,rx2-rx1,ry2-ry1))
                    break
            self.player_stage_timings.add('nameplate',started)
            return votes

        def _continue_feature(rx1, ry1, rx2, ry2):
            # A continuation of an established identity, NEVER a costume-only
            # bootstrap/recovery. Even a .99 generic hat cannot identify its owner.
            if not (has_text_identity and features_enabled and self.enable_two_stage_feature
                    and self.two_stage_profile and trusted_camera):
                if has_text_identity and features_enabled and self.two_stage_profile and not trusted_camera:
                    self._name_diagnostics.note('feature','feature_requires_identity_anchor',
                        reason_detail='A shared costume cannot bootstrap identity without readable saved glyphs.')
                return []
            guard = self._minimap_player_guard
            now = time.perf_counter()
            if (not PlayerCameraPrior.fresh(context, now) or not camera_packet.get('anchored')
                    or camera_packet.get('conflicted') or guard.uncertain
                    or not guard.anchor_strong or guard.anchor is None
                    or guard.anchor[2] != context.get('map_id')
                    or guard.anchor_basis != context.get('world_basis')
                    or guard.anchor_epoch != context.get('camera_epoch', 0)):
                self._name_diagnostics.note('feature', 'feature_continuity_untrusted')
                return []
            px0, py0 = camera_packet['screen']
            tolerance = tuple(min(24., max(12., 3*float(s))) for s in camera_packet['sigma'])
            threshold = max(.85, self.player_feature_threshold)
            candidates = []
            profile = self.two_stage_profile
            for facing, tag in (('right', 'r'), ('left', 'l')):
                tpl, mask = profile.get('feature_'+tag+'_gray'), profile.get('feature_'+tag+'_mask')
                if tpl is None: continue
                th, tw = tpl.shape
                x1,y1,x2,y2 = _feature_bounds(rx1,ry1,rx2,ry2,tpl)
                if x2-x1 < tw or y2-y1 < th: continue
                gray = cv2.cvtColor(bgr_frame[y1:y2,x1:x2],cv2.COLOR_BGR2GRAY)
                scores = _feature_scores(gray,tpl,mask,(x1,y1,x2,y2))
                self.mask_player_match_scores(scores,(x1,y1),tpl.shape,player_exclusions)
                working = scores.copy()
                for _ in range(3):
                    _,score,_,loc = cv2.minMaxLoc(working)
                    if score < threshold-.05: break
                    fx,fy = x1+loc[0],y1+loc[1]
                    dx = profile['offset_from_center_x']
                    px = round(fx+tw/2+(-dx if facing=='right' else dx))
                    py = round(fy+th+profile['offset_from_feet_y'])
                    px,py=self.feature_identity.feature_feet((fx,fy,tw,th),facing,(px,py))
                    if (abs(px-px0) <= tolerance[0] and abs(py-py0) <= tolerance[1]
                            and not (self.feature_identity.policy=='balanced' and self.feature_identity.balanced_motion_conflict((px,py),context,now))
                            and not self._point_excluded(px,py,'player')
                            and self._player_vote_accepted((px,py),context,now,fw)
                            and _check_feature_color(bgr_frame[fy:fy+th,fx:fx+tw],mask)):
                        candidates.append((px,py,float(score),(fx,fy,tw,th),facing))
                    cv2.rectangle(working,(max(0,loc[0]-8),max(0,loc[1]-8)),
                                  (loc[0]+8,loc[1]+8),-1,-1)
            unique = []
            for candidate in sorted(candidates,key=lambda c:c[2],reverse=True):
                if not any(abs(candidate[0]-c[0])<=8 and abs(candidate[1]-c[1])<=8 for c in unique):
                    unique.append(candidate)
            if not unique or unique[0][2] < threshold:
                self._name_diagnostics.note('feature','feature_continuity_no_match',threshold=threshold)
                return []
            if len(unique)>1 and unique[0][2]-unique[1][2] < .05:
                self._name_diagnostics.note('feature','feature_continuity_ambiguous',
                    candidates=[dict(feet=c[:2],score=c[2]) for c in unique[:3]])
                return []
            px,py,score,box,facing = unique[0]
            continuity_features[(px,py)] = box
            self._name_diagnostics.note('feature','feature_continuity_accepted',
                feet=(px,py),feature_bbox=box,score=score,threshold=threshold,
                expected=(px0,py0),tolerance=tolerance,identity='established_identity_continuation')
            return [(px,py,score*1.8,'two_stage_continuity_'+facing)]

        allowed_player_regions = self.allowed_player_rectangles(
            fw, fh, player_exclusions
        )

        def _scan_identity_features(bounds):
            if not (features_enabled and self.enable_two_stage_feature and self.two_stage_profile):return
            x1,y1,x2,y2=bounds
            if (x2-x1)*(y2-y1)>300000:return  # Never reintroduce a synchronous full scan.
            gray=cv2.cvtColor(bgr_frame[y1:y2,x1:x2],cv2.COLOR_BGR2GRAY)
            profile=self.two_stage_profile
            for facing,tag in (('right','r'),('left','l')):
                tpl=profile.get('feature_'+tag+'_gray');mask=profile.get('feature_'+tag+'_mask')
                if tpl is None:continue
                th,tw=tpl.shape
                if x2-x1<tw or y2-y1<th:continue
                scores=_feature_scores(gray,tpl,mask,bounds).copy()
                self.mask_player_match_scores(scores,(x1,y1),tpl.shape,player_exclusions)
                for _ in range(3):
                    _,score,_,loc=cv2.minMaxLoc(scores)
                    if score<max(.85,self.player_feature_threshold):break
                    fx,fy=x1+loc[0],y1+loc[1];dx=profile.get('offset_from_center_x',0)
                    px=round(fx+tw/2+(-dx if facing=='right' else dx));py=round(fy+th+profile['offset_from_feet_y'])
                    px,py=self.feature_identity.feature_feet((fx,fy,tw,th),facing,(px,py))
                    if not self._point_excluded(px,py,'player') and _check_feature_color(bgr_frame[fy:fy+th,fx:fx+tw],mask):
                        identity_feature_candidates.append(dict(feet=(px,py),score=float(score),bbox=(fx,fy,tw,th),facing=facing))
                    cv2.rectangle(scores,(max(0,loc[0]-8),max(0,loc[1]-8)),(loc[0]+8,loc[1]+8),-1,-1)

        def _scan_allowed(rx1, ry1, rx2, ry2):
            """只在未屏蔽的子区域执行角色模板扫描。"""
            text_votes = _scan_name_text(rx1,ry1,rx2,ry2)
            if text_votes:
                return text_votes
            joint_votes=_joint_name_feature(rx1,ry1,rx2,ry2)
            if joint_votes:
                return joint_votes
            continuity_votes = _continue_feature(rx1,ry1,rx2,ry2)
            if continuity_votes:
                return continuity_votes
            if self._uses_camera_prior() and has_text_identity and (rx2-rx1)*(ry2-ry1)>300000:
                self._name_diagnostics.note('search','decorative_global_scan_skipped')
                return []
            result = []
            for ax, ay, aw, ah in allowed_player_regions:
                ix1, iy1 = max(rx1, ax), max(ry1, ay)
                ix2, iy2 = min(rx2, ax + aw), min(ry2, ay + ah)
                if ix2 > ix1 and iy2 > iy1:
                    result.extend(_scan_roi(ix1, iy1, ix2, iy2))
            return result

        # 1. 动态速度前瞻局部追踪窗口 (Velocity Anticipation ROI)：
        # 当已知历史位置且时效在 0.6s 内时，基于实时速度前瞻预判角色中心，并在前瞻点周围开窗
        now_t = time.perf_counter()
        prior_packet = self._player_camera_prior.packet if self._uses_camera_prior() else None
        prior_roi = prior_packet['roi'] if prior_packet else None
        if self._recent_complete_name_without_world(context, now_t, frame.shape):
            prior_roi = None
        if prior_roi and not prior_packet['anchored']:
            if now_t-getattr(self, '_last_camera_bootstrap_scan_at', -1e9) < .12:
                prior_roi = None
            else:
                self._last_camera_bootstrap_scan_at = now_t
        has_recent_pos = (self.last_player_pos is not None and (now_t - self.last_player_time) < 0.6)
        if prior_roi is not None:
            min_x, min_y, rw, rh = prior_roi
            max_x, max_y = min_x+rw, min_y+rh
            if async_bootstrap and rw*rh>300000:
                self._name_diagnostics.note('search','bootstrap_search_offloaded',roi=prior_roi)
                self._name_diagnostics.note('feature','feature_requires_identity_anchor',
                    reason_detail='Background proposals are not identity; waiting for current-frame name/feature evidence.')
                votes=[]
            else:
                votes = _scan_allowed(min_x, min_y, max_x, max_y)
            has_recent_pos = bool(prior_packet['anchored'])
        elif has_recent_pos:
            lx, ly = self.last_player_pos
            dt_pred = min(0.08, max(0.01, now_t - self.last_player_time))
            pred_x = int(round(lx + self.player_vx * dt_pred))
            pred_y = int(round(ly + self.player_vy * dt_pred))

            # 速度自适应窗口扩展：同时以 pred 点和上次确认点为中心做并集，杜绝速度惯性导致名牌被甩出视野
            speed = np.hypot(self.player_vx, self.player_vy)
            extra_w = min(80, int(speed * 0.06))
            extra_h = min(90, int(speed * 0.07))
            local_w = max(130, int(fw * 0.15)) + extra_w
            local_h = max(110, int(fh * 0.17)) + extra_h

            min_x = max(0, min(pred_x, lx) - local_w)
            max_x = min(fw, max(pred_x, lx) + local_w)
            min_y = max(0, min(pred_y, ly) - local_h)
            max_y = min(fh, max(pred_y, ly) + local_h)
            votes = _scan_allowed(min_x, min_y, max_x, max_y)
        else:
            votes = []

        # Verify the pending real candidate locally on following frames. Do not
        # rerun expensive global rescue against a known-bad retained location.
        pending = self._minimap_player_guard.pending
        if pending is not None and 0 <= now_t-pending[2] <= self._minimap_player_guard.recovery_gap_limit(context):
            px,py = pending[0]
            pending_votes = _scan_allowed(max(0,px-140),max(0,py-120),min(fw,px+140),min(fh,py+120))
            votes = pending_votes or votes

        # Rejected local votes are a LOST localization, not a reason to skip
        # the existing global coarse/fine search forever. Limit rescue scans.
        rejected_local_votes = []
        allow_global_rescan = True
        if votes and not any(self._player_vote_accepted(v[:2],context,now_t,fw) for v in votes):
            self._name_diagnostics.note('spatial','local_spatial_rejected',candidates=[v[:2] for v in votes[:3]],
                                        decision=dict(self._minimap_player_guard.last_decision or {}))
            rejected_local_votes, votes = votes, []
            verified_pending = pending is not None and any(
                abs(v[0]-x)<=6 and abs(v[1]-y)<=6
                for v in rejected_local_votes for x,y in strong_name_votes+recovery_name_votes)
            allow_global_rescan = (not verified_pending and
                now_t-getattr(self,'_last_rejected_player_scan_at',-100.) >= .12)
            if allow_global_rescan:
                self._last_rejected_player_scan_at = now_t

        # 2. 若无历史位置或局部丢失：使用 0.35x 金字塔全屏极速粗检 + 局部精修 (耗时仅 2ms，比 1080P 原图全扫快 70 倍！)
        if not votes and allow_global_rescan and has_text_identity:
            # Native-size text rescue avoids destroying tiny name glyphs in
            # the 0.35x pyramid. It only runs after local identity is lost.
            votes.extend(_global_name_text() or [])
        if not votes and allow_global_rescan and not has_text_identity:
            # 候选探测模板列表：优先使用名字牌，两段式特征也作为备用探测源 (需开启两段式开关)
            coarse_templates = []
            if names_enabled and self.player_templates_gray.get("nametag") is not None:
                coarse_templates.append(("nametag", self.player_templates_gray["nametag"]))
            if getattr(self, "enable_two_stage_feature", True) and self.two_stage_profile and self.two_stage_profile.get("feature_r_gray") is not None:
                f_tpl = self.two_stage_profile["feature_r_gray"]
                if not any(tpl is f_tpl for _, tpl in coarse_templates):
                    coarse_templates.append((
                        "feature",
                        f_tpl,
                        self.two_stage_profile.get("feature_r_mask"),
                    ))

            # If the WHOLE name is too occluded even for coarse search, try the
            # already-calibrated halves. Fine matching and identity gates are
            # unchanged; no new tiny/generic text fragments are introduced.
            if self._minimap_player_guard.anchor is not None:
                for pname,_,part_gray,_,_ in player_parts:
                    if pname in ('nametag_left','nametag_right','nametag_mid') and part_gray is not None:
                        coarse_templates.append((pname,part_gray))

            p_scale = 0.35
            inv_p = 1.0 / p_scale

            normalized_coarse_templates = [
                item if len(item) == 3 else (item[0], item[1], None)
                for item in coarse_templates
            ]
            for tpl_name, main_tpl_g, main_mask in normalized_coarse_templates:
                if votes:
                    break
                s_tpl = cv2.resize(main_tpl_g, (0, 0), fx=p_scale, fy=p_scale, interpolation=cv2.INTER_AREA)
                s_mask = None
                if main_mask is not None:
                    s_mask = cv2.resize(
                        main_mask,
                        (s_tpl.shape[1], s_tpl.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                # 各未屏蔽 ROI 分别做粗检，避免把角色模板匹配到屏蔽区。
                for ax, ay, aw, ah in allowed_player_regions:
                    roi_bgr = bgr_frame[ay:ay + ah, ax:ax + aw]
                    if roi_bgr.size == 0:
                        continue
                    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if len(roi_bgr.shape) == 3 else roi_bgr
                    s_gray = cv2.resize(roi_gray, (0, 0), fx=p_scale, fy=p_scale, interpolation=cv2.INTER_AREA)
                    if s_tpl.shape[0] >= s_gray.shape[0] or s_tpl.shape[1] >= s_gray.shape[1]:
                        continue
                    res_p = self._match_player_feature(s_gray, s_tpl, s_mask)
                    
                    candidate_votes = []
                    # 遍历粗检候选，交由原图精修和色彩门控过滤
                    for _ in range(8):
                        _, p_max_v, _, p_max_l = cv2.minMaxLoc(res_p)
                        if p_max_v < 0.25:
                            break
                        gx = ax + int(p_max_l[0] * inv_p)
                        gy = ay + int(p_max_l[1] * inv_p)
                        rx1 = max(ax, gx - 45)
                        ry1 = max(ay, gy - 45)
                        rx2 = min(ax + aw, gx + main_tpl_g.shape[1] + 45)
                        ry2 = min(ay + ah, gy + main_tpl_g.shape[0] + 45)
                        c_votes = _scan_allowed(rx1, ry1, rx2, ry2)
                        if (self._minimap_player_guard.anchor is not None
                                and MinimapPlayerGuard.fresh(context,now_t)):
                            c_votes = [v for v in c_votes
                                       if self._player_vote_accepted(v[:2],context,now_t,fw)
                                       or any(abs(v[0]-x)<=6 and abs(v[1]-y)<=6
                                              for x,y in strong_name_votes+recovery_name_votes)]
                        if c_votes:
                            candidate_votes.extend(c_votes)
                            # 如果已有强特征通过色彩门控确立，或者多部件聚类成功，提前早退
                            if any(v[2] >= 1.25 for v in c_votes):
                                break
                        px, py = p_max_l
                        cv2.rectangle(res_p, (max(0, px - 8), max(0, py - 8)),
                                      (min(res_p.shape[1], px + s_tpl.shape[1] + 8),
                                       min(res_p.shape[0], py + s_tpl.shape[0] + 8)), 0, -1)
                    if candidate_votes:
                        votes = candidate_votes
                        break

        # Keep the independent name observations awaiting guard recovery.
        # A weak costume fallback must not replace them, fail its own gate,
        # and prevent the three-frame recovery counter from ever advancing.
        if not votes and rejected_local_votes:
            votes = rejected_local_votes

        # 3. 若名字牌被完全遮挡（如梯子、绳索、伤害数字），尝试用服饰/魔法帽在局部追踪窗口内挽救定位
        if (not votes and self.costume_template_gray is not None and has_recent_pos
                and not (self._uses_camera_prior() and has_text_identity)
                and not (trusted_camera and self.two_stage_profile)
                and getattr(self, "enable_costume_verification", True) and getattr(self, "enable_two_stage_feature", True)):
            c_w, c_h = self.costume_size
            local_roi_bgr = bgr_frame[min_y:max_y, min_x:max_x]
            if local_roi_bgr.shape[0] >= c_h and local_roi_bgr.shape[1] >= c_w:
                local_roi_gray = cv2.cvtColor(local_roi_bgr, cv2.COLOR_BGR2GRAY) if len(local_roi_bgr.shape) == 3 else local_roi_bgr
                res_norm = self._match_player_feature(
                    local_roi_gray,
                    self.costume_template_gray,
                    self.costume_template_mask,
                )
                self.mask_player_match_scores(res_norm,(min_x,min_y),self.costume_template_gray.shape,player_exclusions)
                _, v_norm, _, loc_norm = cv2.minMaxLoc(res_norm)
                res_flip = self._match_player_feature(
                    local_roi_gray,
                    self.costume_template_flipped_gray,
                    self.costume_template_flipped_mask,
                )
                self.mask_player_match_scores(res_flip,(min_x,min_y),self.costume_template_flipped_gray.shape,player_exclusions)
                _, v_flip, _, loc_flip = cv2.minMaxLoc(res_flip)

                best_v, best_loc = (v_norm, loc_norm) if v_norm >= v_flip else (v_flip, loc_flip)
                if best_v >= self.player_feature_threshold:
                    hx, hy = best_loc
                    pfx = int(round(min_x + hx + c_w / 2.0))
                    pfy = int(round(min_y + hy + c_h + self.costume_feet_offset_y))
                    votes.append((pfx, pfy, best_v * 1.6, "costume_rescue"))

        # Independent appearance/trajectory recovery. The old camera prior is
        # NOT a hard veto and is corrected only AFTER identity confirmation.
        if self._uses_camera_prior() and features_enabled and not force_reacquire and PlayerCameraPrior.fresh(context,time.perf_counter()):
            identity=self.feature_identity
            live_name=bool(votes and any('nametag' in v[3] and self._player_vote_accepted(v[:2],context,now_t,fw) for v in votes))
            live_feature=bool(votes and any(v[3].startswith('two_stage_continuity_')
                and self._player_vote_accepted(v[:2],context,now_t,fw) for v in votes))
            if not has_text_identity and self.two_stage_profile:
                # Feature-only ablation still uses the SAME identity policy;
                # disabling name matching must not bypass pending confirmation.
                profile=self.two_stage_profile
                for v in votes:
                    if v[3] not in ('two_stage_right','two_stage_left'):continue
                    facing=v[3].rsplit('_',1)[-1];tag='r' if facing=='right' else 'l'
                    tpl=profile.get('feature_'+tag+'_gray')
                    if tpl is None:continue
                    th,tw=tpl.shape;dx=profile.get('offset_from_center_x',0)
                    fx=round(v[0]-tw/2+(dx if facing=='right' else -dx))
                    fy=round(v[1]-th-profile['offset_from_feet_y'])
                    identity_feature_candidates.append(dict(feet=v[:2],score=v[2]/1.8,bbox=(fx,fy,tw,th),facing=facing))
                votes=[]
            if not live_name and not live_feature:
                at=context.get('frame_at',now_t)
                bounds=identity.search_roi(context,at,frame.shape)
                if bounds and (identity.references or (identity.policy=='balanced' and not trusted_camera)):_scan_identity_features(bounds)
                identity_prior=dict(self._player_camera_prior.packet or {})
                guard=self._minimap_player_guard
                identity_prior['identity_trusted']=bool(not guard.uncertain and guard.anchor_strong and guard.anchor
                    and guard.anchor[2]==context.get('map_id') and guard.anchor_basis==context.get('world_basis')
                    and guard.anchor_epoch==context.get('camera_epoch',0))
                self.last_feature_identity=identity.evaluate(identity_feature_candidates,bgr_frame,context,at,
                    self.player_feature_threshold,exclusions=player_exclusions,prior=identity_prior)
                report=self.last_feature_identity
                if report.get('candidate'):
                    self._name_diagnostics.note('feature_identity',report['reason'],state=report['state'],
                        count=report['count'],candidate=report['candidate'],origin=report['origin'])
                    self.feature_identity_blocked=not report['confirmed']
                if report['confirmed']:
                    candidate=report['candidate'];px,py=candidate['feet']
                    verified_identity_features[(px,py)]=candidate['bbox']
                    votes=[(px,py,candidate['score']*1.8,'two_stage_identity_'+candidate['facing'])]
                    recovered_location=True

        if votes:
            # 同一名字牌的多个小锚点会映射回几乎相同的 pfx/pfy。将它们
            # 聚类，优先选择“有多个独立部件支持”的候选，避免单一 UI
            # 纹理在低阈值下抢走结果。尤其是天空云层能偶然匹配到下方
            # 蓝色条，因此小锚点必须同时包含上、下两行的几何支持。
            def _supporters(candidate):
                cx, cy = candidate[0], candidate[1]
                return [v for v in votes if abs(v[0] - cx) <= 10 and abs(v[1] - cy) <= 10]

            def _is_structurally_valid(candidate):
                supporters = _supporters(candidate)
                names = [v[3] for v in supporters]
                if any("costume_rescue" in name or "two_stage_" in name or name=='nametag_feature_joint' for name in names):
                    return True
                has_top = any("nametag_anchor_top_" in name for name in names)
                has_bottom = any("nametag_anchor_bottom_" in name for name in names)
                has_large_template = any(name in ("nametag_full", "nametag_left", "nametag_right", "nametag_mid") for name in names)
                return has_large_template or (has_top and has_bottom)

            valid_votes=[]
            for v in votes:
                if not (_is_structurally_valid(v) or v[3]=='nametag_text'):
                    self._name_diagnostics.note('structure','part_geometry_rejected',feet=v[:2],source=v[3])
                    continue
                identity_ok=(v[:2] in verified_identity_features or not has_text_identity or _name_identity_ok(v[0],v[1])
                    or (v[3]=='nametag_feature_joint' and v[:2] in joint_name_votes)
                    or ('nametag' not in v[3] and self._minimap_player_guard.anchor_strong
                        and MinimapPlayerGuard.fresh(context,now_t)
                        and self._player_vote_accepted(v[:2],context,now_t,fw)))
                if identity_ok:valid_votes.append(v)
                else:self._name_diagnostics.note('identity','glyph_identity_rejected',feet=v[:2],source=v[3])
            votes = valid_votes

            # 服饰双重保险过滤与加权：若启用服饰特征，仅作增益加分/降权，不再一票否决肉眼真名牌
            if self.costume_template_gray is not None and getattr(self, "enable_costume_verification", True) and getattr(self, "enable_two_stage_feature", True):
                c_filtered = []
                for v in votes:
                    if v[3] == "costume_rescue":
                        c_filtered.append(v)
                        continue
                    c_ok, c_score = _verify_costume(v[0], v[1])
                    if c_ok:
                        c_filtered.append((v[0], v[1], v[2] * (1.2 + 0.3 * c_score), v[3]))
                    elif c_score >= self.player_feature_threshold:
                        c_filtered.append(v)
                    else:
                        # 服饰未对上时仅做适度降权 (乘 0.85)，绝不剔除高分名牌，防止攻击/遮挡动作时名牌被弃用
                        c_filtered.append((v[0], v[1], v[2] * 0.85, v[3]))
                if c_filtered:
                    votes = c_filtered

        if votes:
            accepted=[]
            for v in votes:
                if v[:2] in verified_identity_features or self._player_vote_accepted(v[:2], context, now_t, fw):accepted.append(v)
                else:self._name_diagnostics.note('spatial','spatial_guard_rejected',feet=v[:2],
                                                decision=dict(self._minimap_player_guard.last_decision or {}))
            if not accepted:
                # After teleport/camera discontinuity, the saved FULL name can
                # re-establish identity even if the attack pose hides the body.
                # Partial names and history never count toward this recovery.
                supported = [v for v in votes if any(abs(v[0]-x)<=6 and abs(v[1]-y)<=6
                                                     for x,y in strong_name_votes+recovery_name_votes)]
                candidate = max(supported,key=lambda v:v[2]) if supported else None
                name_only = candidate is not None and not any(
                    abs(candidate[0]-x)<=6 and abs(candidate[1]-y)<=6 for x,y in strong_name_votes)
                unique_glyph = False
                global_candidates = _global_name_text() if has_text_identity else None
                pending_identity = self._minimap_player_guard.pending
                if (global_candidates is None and pending_identity is not None
                        and pending_identity[1].get('_unique_glyph',False)):
                    continued=[v for v in votes if self._uses_camera_prior() and any(abs(v[0]-x)<=2 and abs(v[1]-y)<=2
                        for x,y in complete_glyph_votes) and all(abs(v[i]-pending_identity[0][i])<=24 for i in (0,1))]
                    if continued:
                        # Same CURRENT complete name continues the previously
                        # unique identity; do not mix in partial/feature votes.
                        candidate=max(continued,key=lambda v:v[2]);unique_glyph=True;name_only=False
                    else:
                        candidate = None
                if global_candidates and not trusted_camera:
                    # A delayed search nominates ROIs, never global uniqueness.
                    # Discontinuity recovery still requires a same-frame scan.
                    complete = [v for v in global_candidates if any(
                        abs(v[0]-x)<=2 and abs(v[1]-y)<=2 for x,y in complete_glyph_votes)]
                    if complete and all(abs(v[0]-complete[0][0])<=8 and abs(v[1]-complete[0][1])<=8
                                        for v in global_candidates):
                        candidate = max(complete,key=lambda v:v[2])
                        unique_glyph, name_only = True, False
                        if self._uses_camera_prior() and PlayerCameraPrior.fresh(context,now_t):
                            self._player_camera_prior.note_identity_conflict()
                    elif complete:
                        self._name_diagnostics.note('identity','duplicate_full_identity',candidates=[v[:2] for v in complete[:3]])
                        candidate = None  # Duplicate identity/UI labels: never select one by history alone.
                recovered = False
                # A throttled scan is not a missing observation. Do not erase
                # the pending identity sequence between scheduled rescans.
                if candidate is not None or (allow_global_rescan and (not has_text_identity or global_candidates is not None)):
                    recovered = self._minimap_player_guard.recovery_candidate(
                        candidate[:2] if candidate else (0,0), context, now_t,
                        candidate is not None, name_only=name_only, unique_glyph=unique_glyph)
                if recovered:
                    recovered_location = True
                    self._minimap_player_guard.confirm(candidate[:2],context,now_t,strong=True,force=True)
                    accepted = [candidate]
                    self._name_diagnostics.note('recovery','identity_recovered',feet=candidate[:2])
                    if callable(self.player_location_log_fn):
                        evidence = ('全局唯一完整名字文字' if unique_glyph else
                                    '名牌分区（瞬移/镜头断续）' if name_only else '名牌+身体特征')
                        self.player_location_log_fn(f"✅ [人物锚点重建] 连续3次真实{evidence}一致，"
                                                    f"人物={candidate[:2]} 黄点世界={context['world']}")
                elif candidate is not None:
                    self._name_diagnostics.note('recovery','awaiting_identity_confirmation',feet=candidate[:2])
            if not accepted and callable(self.player_location_log_fn) and now_t-self._last_player_location_log_at >= 2:
                self._last_player_location_log_at = now_t
                decision = self._minimap_player_guard.last_decision
                self.player_location_log_fn(f"⚠️ [人物黄点不一致] 拒绝与黄点/镜头运动不符的候选："
                                            f"显示={self.last_player_pos} 候选={votes[0][:2]} "
                                            f"黄点世界={context.get('world') if context else None} 校验={decision}")
            votes = accepted
        if not votes:
            full_part = next((p for p in player_parts if p[0] == 'nametag_full'), None)
            self.last_feature_bbox = None
            partial = wall_nametag_candidates(frame, full_part, context, player_exclusions,
                                             self.mask_player_match_scores, now_t, self.last_player_pos)
            votes = [v for v in partial if self._player_vote_accepted(v[:2], context, now_t, fw)]

        if votes:
            def _vote_score(candidate):
                cx, cy = candidate[0], candidate[1]
                supporters = [v for v in votes if abs(v[0]-cx) <= 10 and abs(v[1]-cy) <= 10]
                score = sum(v[2] for v in supporters) + 0.14 * max(0, len(supporters) - 1)
                if self.last_player_pos is not None:
                    lx, ly = self.last_player_pos
                    score -= min(0.35, np.hypot(cx - lx, cy - ly) / float(fw * 0.35))
                return score

            best_vote = max(votes, key=_vote_score)
            self._name_diagnostics.note('selection','candidate_selected',feet=best_vote[:2],source=best_vote[3],
                                        evidence=glyph_evidence_by_feet.get(best_vote[:2]))
            self.last_player_joint_evidence=joint_evidence.get(best_vote[:2]) if best_vote[3]=='nametag_feature_joint' else None

            pfx, pfy = best_vote[0], best_vote[1]
            if any(r['x'] <= pfx < r['x']+r['w'] and r['y'] <= pfy < r['y']+r['h'] for r in player_exclusions):
                return False, None, None
            strong = any(abs(pfx-x)<=6 and abs(pfy-y)<=6 for x,y in strong_name_votes)
            if best_vote[3].startswith('two_stage_continuity_') and best_vote[:2] in continuity_features:
                # Preserve prior identity provenance across real, spatially
                # consistent observations, including yellow-confirmed movement.
                strong = True
                self.last_feature_bbox = continuity_features[best_vote[:2]]
            if best_vote[:2] in verified_identity_features:
                strong=True
                self.last_feature_bbox=verified_identity_features[best_vote[:2]]
            if self._uses_camera_prior() and best_vote[3] == 'nametag_text':
                strong = True  # Complete identity text, not just its decoration.
            # Do not publish a feature box left by verification of another vote.
            if 'nametag' in best_vote[3] and self.costume_template_gray is not None:
                self.last_feature_bbox = None
                _verify_costume(pfx,pfy)
            return self._commit_player_location(best_vote, context, fw, strong=strong,
                reset_velocity=recovered_location,identity_external=bool(best_vote[3]=='nametag_text'
                    and glyph_evidence_by_feet.get(best_vote[:2],{}).get('complete')))

        if self._uses_camera_prior() and self._publish_camera_estimate(context, time.perf_counter(), frame.shape):
            return True, self.last_player_pos, self.last_player_bbox

        if self._uses_camera_prior() and self._player_camera_prior.conflicted:
            self.last_player_pos = self.last_player_bbox = self.last_feature_bbox = None
            return False, None, None

        if self.last_player_source == 'world_camera_estimate':
            self.last_player_pos = self.last_player_bbox = None
            return False, None, None
        if self.last_player_pos is not None and (time.perf_counter() - self.last_player_time) < 1.0:
            px, py = self.last_player_pos
            bw, bh = getattr(self, "player_bbox_size", (int(fw * 0.04), int(fh * 0.08)))
            if any(r['x'] <= px < r['x']+r['w'] and r['y'] <= py < r['y']+r['h'] for r in player_exclusions):
                return False, None, None
            return True, (px, py), (px - bw // 2, py - bh, bw, bh)

        return False, None, None


