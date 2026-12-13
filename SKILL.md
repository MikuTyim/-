---
name: mxd-kvm-bot-blueprint
description: >-
  Pure-instruction architectural blueprint for building a dual-machine
  MapleStory Classic KVM automation bot from scratch in any clean workspace.
  Use when the user asks an AI to re-implement, port, or scaffold a headless
  SHM-capture + TCP-HID automation bot with WZ/JSON map navigation, 60 Hz
  minimap localization, hybrid YOLO+CV vision, combat/patrol FSM, high-priority
  minigame TCP override, and a localhost Web UI.
---

# Dual-Machine MapleStory KVM Bot Blueprint (Pure-Instruction)

Build a complete, hardware-isolated dual-machine automation bot from zero in the target workspace. All visual inputs come from read-only shared memory video frames, and all keyboard/mouse outputs go strictly over a loopback TCP HID gateway.

> **Portability Rule**: Never hardcode drive letters, absolute machine paths, local LAN IPs, private usernames, or single-map workarounds. Store all user settings relative to the workspace in `config/` and resolve external paths from config or CLI arguments.

---

## Step 0: Pre-Flight Environment Intake

Before writing code in a new workspace, inspect existing files and ask the user only for missing environment parameters (provide sane defaults):
1. **Target workspace root** & Python version (Python 3.10+ recommended; verify `numpy`, `opencv-python`, `onnxruntime` / `torch`, `RapidOCR` / OCR engine availability).
2. **Capture SHM & HID gateway**: shared memory name (default `LocalKVM_Frame_v1`) and TCP HID gateway `host:port` (default `127.0.0.1:24900`, optional auth token).
3. **Map & skill metadata source**: path to exported WZ/JSON client map directory (footholds, `ladderRopes`, `portals`, `mobs`, `miniMap` canvases/metadata, optional skill JSONs).
4. **Target game display & bindings**: raw capture resolution (e.g., `1920x1080`) vs work grid resolution (`1280x720`), in-game keybindings (`left`, `right`, `up`, `down`, `jump`, `teleport`, `attack`, `skill_1`, `skill_2`, `pickup`, `hp_pot`, `mp_pot`), and optional ONNX/PT YOLO weights path.

---

## Step 1: Hard Architecture & Safety Invariants

Enforce these invariants across every module and unit test:
1. **Strict Dual-Machine Boundary**:
   - **Zero** local Win32/OS synthetic input (`SendInput`, `SetCursorPos`, `keybd_event`) and **zero** local screen-grab (`mss`, `BitBlt`, `PIL.ImageGrab`) in runtime code.
   - **Zero** shared memory creation, writes, or `unlink()` in capture clients: always attach with `SharedMemory(name=..., create=False)` and only `close()` the local handle.
2. **Zero Game Memory Reading in Production**:
   - Never import or call `ReadProcessMemory` or game-memory inspection tools from production packages (`kvm/`, `map_data/`, `navigation/`, `vision/`, `combat/`, `web/`). If you build an optional QA/calibration audit script under `tools/`, enforce zero imports from production modules via a static isolation test.
3. **Concurrency, Latency & Key-Safety**:
   - Call `cv2.setNumThreads(1)` in vision/capture entrypoints to prevent OpenCV thread-pool CPU spikes.
   - Always wrap live HID execution in `try ... finally: release_all()`.
   - Never block `60 Hz` capture/localization or `30 Hz` main loops on slow synchronous I/O (OCR, TCP gateway health polls, JPEG encoding). Isolate OCR in a subprocess/worker or background thread, and move JPEG preview encoding off the hot loop.
   - Zero idle waste: encode preview/minimap JPEGs only when a UI client holds an active short lease (~2.5s), and pause all capture reads, vision inference, OCR, and JPEG encoding during high-priority minigame override.

---

## Step 2: Modular Repository Layout

Scaffold the following clean package layout:
```text
<workspace>/
├── config/
│   ├── bot_config.json          # SHM/HID, vision, navigation, combat, status_bar, override_server, web
│   ├── physics_profile.json     # Calibrated gravity, jump_vy0, walk_speed, feet_offset, teleport_dist, obs_lag
│   └── map_ocr_aliases.json     # Optional street/map OCR correction aliases & Roman numeral mappings
├── kvm/
│   ├── shm_capture.py           # Read-only double-buffer anti-tear SHM client + KvmFrameGrabber
│   ├── hid_client.py            # Persistent TCP_NODELAY=1 NDJSON client for LocalKVM gateway
│   ├── character_actions.py     # Action abstraction, hid_lock, human_priority/override gates, interruptible sleeps
│   └── override_server.py       # Loopback plaintext NDJSON TCP server (default 127.0.0.1:24910)
├── map_data/
│   ├── map_loader.py            # Unified WZ/JSON loader (footholds, ropes, portals, mobs, minimap metadata/canvas)
│   ├── ocr_worker.py            # Isolated OCR worker process/wrapper preventing main-loop stalls
│   ├── map_reader.py            # Map title ROI detection + JSON fuzzy matching + canvas disambiguation
│   └── minimap_tracker.py       # 60 Hz canvas matching, 2^mag transform, dot filter, 1D Kalman + scroll consensus
├── navigation/
│   ├── physics.py               # PhysicsProfile, reachability math, speed_pct & teleport_distance scaling
│   ├── platform_graph.py        # Sloped/merged platforms, ropes, intra-map portals, jump/drop/tp edge builder
│   ├── path_planner.py          # Position-aware Dijkstra over platforms/ropes/portals
│   ├── navigator.py             # Non-blocking tick FSM (walk/jump/climb/rope-grab/teleport/down-jump/narrow ledges)
│   ├── world_graph.py           # Global inter-map portal graph
│   └── world_navigator.py       # Non-blocking cross-map waypoint FSM
├── vision/
│   ├── yolo_detector.py         # CUDA FP16 Graph / ONNX DirectML / CPU inference wrapper + warmup
│   ├── cv_interframe_tracker.py # Optical-flow camera shift + tight-ROI template matching bridging YOLO misses
│   ├── hybrid_pipeline.py       # Async YOLO keyframes + foreground CV bridge (>=30 FPS) + debug overlay drawer
│   ├── facing_detector.py       # Multi-signal visual facing estimator (HOG/template/pose/motion hysteresis)
│   └── status_bar_reader.py     # 10 Hz HSV HP/MP/EXP bar color reader + decoupled OCR fallback + EXP/h tracker
├── combat/
│   ├── attack_skills.py         # Single & AoE skill models, WZ hitbox helper, 1D sweep-line AoE cluster finder
│   └── combat_engine.py         # Coexist/single/AoE FSM, hold-attack, anti-oscillation chase/sweep logic
├── web/
│   ├── server.py                # Localhost-only ThreadingHTTPServer (REST + static assets + CORS/Host guards)
│   ├── runtime_engine.py        # Orchestrator owning threads, state snapshots, leases, and override sleep/resume
│   └── static/                  # Vanilla HTML/CSS/JS dashboard (no bundler required)
├── tests/                       # Unit & concurrency tests using synthetic SHM/mock HID (no live hardware needed)
└── run_bot.py                   # CLI entrypoint with graceful SIGINT/SIGTERM release_all shutdown
```

---

## Step 3: Build Sequence & Core Algorithms

Implement and unit-test phase by phase:

### Phase 1 — Capture & HID Transport (`kvm/`)
1. **Read-Only SHM Reader (`kvm/shm_capture.py`)**:
   - Parse 64-byte header `<4sIIIIIIIQQI12x`: `magic=b"LKVM"`, `version=1`, `slot_size`, `active_slot (0|1)`, `width`, `height`, `fmt_code` (`0=YUY2`, `1=BGR`, `2=NV12`), `data_len`, `seq`, `timestamp_ns`, `writer_pid`.
   - Validate `len(buf) >= 64 + 2 * slot_size` and exact `data_len` for the format.
   - Anti-tear read: unpack header `H1`, copy slot payload out of `shm.buf`, unpack `H2`. Accept only if `H2[:48] == H1[:48]` (Case A) or `seq2 == seq1 + 1` and `slot2 == 1 - slot1` with unchanged dimensions/format (Case B).
   - Reset `last_seq = 0` automatically when `seq1 < last_seq` (producer restarted).
   - In `KvmFrameGrabber`, support `set_paused(paused: bool)` via `threading.Event` and `cancel_event` inside `read_raw(...)`: when paused, stop polling/decoding/resizing SHM immediately without closing or unlinking SHM, report `stalled=False` and `capture_fps=0.0`, and resume cleanly on `set_paused(False)`.
2. **TCP HID Gateway & `CharacterActions` (`kvm/hid_client.py`, `kvm/character_actions.py`)**:
   - Persistent socket (`TCP_NODELAY=1`, thread lock, auto-reconnect). Batch multi-step combos (`down + jump`, `dir + teleport`) via atomic `send_input` event arrays.
   - Honor gateway `human_active` (`human_priority=true`) by setting `human_paused=True` and releasing held keys.
   - Expose shared `hid_lock: threading.RLock`, `override_active: bool`, `override_pause_event`, `override_resume_event`, and `wait_interruptible(duration_s)`. Every bot HID write must pass an internal gateway guard that drops/aborts normal bot actions whenever `override_active` or `human_paused` is set (unless `bypass_override=True` for emergency/teardown `release_all`).
   - Record horizontal tap impulses (`consume_tap_impulse`) so sub-frame taps feed into the 60 Hz minimap Kalman filter.

### Phase 2 — Map Loader, Fuzzy Map OCR & 60 Hz Minimap Localization (`map_data/`)
1. **Map Data & OCR (`map_loader.py`, `map_reader.py`, `ocr_worker.py`)**:
   - Load platforms (preserving exact slope segments + wall/boundary hints), `ladderRopes` (upper-bound sorted IDs), portals, mob spawns, and minimap `width`/`height`/`centerX`/`centerY`/`magnification` plus optional PNG/raw canvas.
   - Normalize OCR map titles: handle Roman numeral lookalikes (`I`/`II`/`III`/`IV`/`1`/`l`), trailing suffix disambiguation, fuzzy matching against aliases JSON, and canvas-match fallback/verification when multiple candidate maps share similar names.
   - Clamp title ROI strictly before text-signature checks so bright skies never bloat OCR crops.
2. **Minimap Canvas & Tracking (`minimap_tracker.py`)**:
   - **Standard Half-Up Scaling**: Always scale minimap dimensions using `int(math.floor(x + 0.5))` rather than Python `round()` (banker's rounding causes 1 px template offset and systematic horizontal bias on `n % 4 == 3` canvases under `1.5x` 1080p DPI scaling).
   - Support alpha-aware template matching (opaque core mask + border-chrome penalty avoiding bright antialiased frames) and scrolling minimap viewports (3-frame consensus before accepting scroll jumps).
   - **World Coordinate Inversion (`2^mag`)**: Compute `scale = 2 ** mag`; add `+0.5` native-cell centering on X (`(dx_native + 0.5) * scale - center_x`) while calibrating `feet_offset` on Y (`dy_native * scale - center_y`).
   - **False Yellow-Dot Rejection**: Subtract static canvas BGR background and apply target-area/shape scoring to reject yellow sandstone tiles or NPC quest bulbs.
   - **1D Input-Aware Kalman & Rope Anchoring**: Update Kalman with `dir_cmd` and atomic `apply_tap_impulse`. When stationary/climbing on a rope (`ladder_id` stable or `EXEC_CLIMB` with `dir_cmd == 0` and `abs(rope.x - raw_wx) <= step_x`), anchor X cleanly onto `rope.x`; keep sub-pixel Kalman filtering while walking on ground.

### Phase 3 — Physics, Platform Graph & Navigation FSM (`navigation/`)
1. **Calibrated Physics (`physics.py`, `config/physics_profile.json`)**:
   - Parameterize `gravity` (~`2000 px/s^2`), `jump_vy0` (~`-555 px/s`), `max_fall_speed` (~`670`), base `walk_speed` (`125 px/s` scaled by `character_speed_pct` in `[50..200]`), `feet_offset` (~`56 px`), `obs_lag_sec` (~`0.115s` compensating frame/minimap transport lag), configurable `teleport_dist_x/y` (`40..500 px`), and `down_jump` press/hold timing.
2. **Graph & Non-Blocking `PlatformNavigator` (`platform_graph.py`, `path_planner.py`, `navigator.py`)**:
   - Build directed edges: `WALK`, `JUMP_UP`, `JUMP_SIDE`, `JUMP_DROP`, `WALK_DROP`, `CLIMB` (jump-climb & direct climb), `ROPE_TRANSFER`, `TELEPORT_*`, `PORTAL`. Keep edge generation platform-agnostic (never hardcode platform IDs).
   - Tick FSM states cleanly without blocking: idle/plan -> align/approach takeoff X -> commit jump/teleport/climb -> settle/verify landing -> replan on miss.
   - **Narrow-Ledge & Rope Stability Rules**:
     - Apply micro-tap alignment ONLY on narrow-to-narrow transitions; skip micro-alignment on narrow-to-wide jumps/drops where landing margin is generous.
     - On narrow ledges, use atomic `tap_key` + brief settle rest (`~80ms`) instead of variable sleeps; release directional holds cleanly on `EXEC_JUMP` exit and keep cliff safety margins (`~8.5–11.5 px`).
     - Use lag-compensated `_eff_wx = wx + vx * obs_lag_sec` for rope-grab timing (`jump_grab_rope`) and maintain a ~150 ms post-jump lockout guard against premature grab checks on low ropes.
3. **Cross-Map World Navigation (`world_graph.py`, `world_navigator.py`)**:
   - Build global map-portal graph, route multi-waypoint tours (including looped patrols), enable intra-map portal edges during world transit when configured, and trigger fast map-change OCR checks upon portal arrival.

### Phase 4 — Vision, Facing & Status Bar (`vision/`)
1. **Hybrid >=30 FPS Detection (`yolo_detector.py`, `cv_interframe_tracker.py`, `hybrid_pipeline.py`)**:
   - Prefer CUDA FP16 (plus optional CUDA Graph at fixed rect input), fallback cleanly to ONNX Runtime (DirectML/CPU). Keep `target_fps`, `cap_fps_30`, and `show_box_labels` live-configurable.
   - Exclude minimap and bottom HUD rectangles from monster inference. Separate live mobs, dying mobs, drops, and player L/C/R pose classes so dying animations do not attract wasted single-target casts.
   - On inter-frame steps, estimate global camera delta `(dx, dy)` and track bounding boxes via lightweight template/ROI matching so combat sees smooth >=30 FPS targets without GPU stalls.
2. **Visual Facing (`facing_detector.py`)**:
   - Predict player facing independently of locator source (fast mirrored HOG linear / lightweight classifier + YOLO directional pose + motion hysteresis) so wrong-facing single-target attacks stay minimal even after turns/knockbacks.
3. **10 Hz Status Bar + EXP Rate (`status_bar_reader.py`)**:
   - User-selectable (or auto-detected) bottom HUD ROI stored normalized (`nx, ny, nw, nh`).
   - Run 10 Hz fast HSV color-bar fill measurement for near-zero-lag HP/MP percentages; run decoupled lower-rate OCR (e.g., 0.5–1 Hz or 10 s HP/MP max calibration) to populate exact denominators and EXP integers with outlier/digit-insertion rejection and a 10-minute rolling EXP/h + EXP/min + hunt-session tracker.

### Phase 5 — Combat & Patrol Engine (`combat/`)
1. **Skill Model & Clustering (`attack_skills.py`)**:
   - Support single-target & AoE skills with independent reach (`reach_x`, `behind_x`, `reach_y_up`, `reach_y_down`, `cast_lock_ms`), mode selector (`coexist` / `single_only` / `aoe_only`), and 1D sweep-line `find_best_aoe_stand_x(...)`.
2. **Anti-Oscillation Combat FSM (`combat_engine.py`)**:
   - Support unified patrol + combat: empty custom platform list defaults cleanly to all monster-spawning platforms; `sweeps=0` means infinite cycles; toggling auto-combat off runs pure platform patrol on the same schedule.
   - Support `hold-attack-while-valid` (`~100 ms` empty grace) while gating movement keys inside `CAST_LOCK` and enforcing post-teleport settle barriers (`~0.39s`) so stale pre-TP frames never pull the character backward.
   - Commit directional chase targets with a bounded chase budget & cooldown (`chase_lock_ttl_sec`, `chase_budget_sec`, `chase_abort_cooldown_sec`) and advance sweep waypoints monotonically.
   - Provide `reset_transient_state_on_resume(now)` (and `navigator.reset_transient_on_resume(now)`) to wipe stale held keys, cast locks, chase locks, and velocity estimates whenever override or human pause ends.

### Phase 6 — High-Priority Minigame Override TCP Server (`kvm/override_server.py`)
1. **Wire Protocol (Plaintext Loopback TCP NDJSON, default `127.0.0.1:24910`, `TCP_NODELAY=1`, 64 KB max line)**:
   - Requests with `"noreply": true` execute silently with zero reply; otherwise echo `"id"` and `{"ok": true/false, ...}\n`.
   - Ops: `ping`, `start` (`ttl_ms` clamped `500..30000` default `2000`, `mouse_mode`, `release_all`, `game_type`, `phase`), `heartbeat`, `move_px`, `mouse_down`, `mouse_up`, `click`, `release_all`, `end`.
   - When `start` is active: interrupt bot sleeps (`override_pause_event`), acquire `hid_lock`, release all bot keys, switch `mouse_mode` (saving prior mode), and map pixel coords `(x, y, width, height)` to signed 16-bit HID `[-32768..32767]` via `round(((clamp(c) + 0.5) / dim) * 65535) - 32768` (or forward `move_px` directly if gateway supports it).
   - Reject control ops when inactive (`code="not_active"`) or from non-owning sockets (`code="not_owner"`), while allowing clean reconnect takeover via `start` (new `session_seq`, releasing any held buttons from old owner).
   - Use a single coalescing worker thread (`KvmOverrideMover`, latest-wins) for `noreply` 60 Hz `move_px` without acquiring `_state_lock`, paired with a strict DAG lock hierarchy (`_state_lock` -> flush pending move -> `hid_lock` -> `_stats_lock`) to avoid AB-BA deadlocks.
   - Watchdog thread (20–50 ms interval) & socket `finally:` must auto-release held mouse/keyboard inputs, restore `mouse_mode`, clear override state, and resume bot loops cleanly if `end` is missed, TCP drops, or TTL expires.
2. **Low-Compute Sleep & Status Exposure (`runtime_engine.py`)**:
   - Expose `override_active`, `override_game_type`, `override_phase`, `override_started_at` in state & live topology APIs.
   - During override: call `grabber.set_paused(True)`, drop pending OCR/preview jobs, cancel active preview leases, return HTTP `204` + `X-Override-Active: 1` from frame endpoints, and keep background threads sleeping on `override_resume_event`. Resume automatically on exit.

### Phase 7 — Localhost Web Control Plane (`web/`)
1. **Security & Endpoints (`web/server.py`)**:
   - Bind loopback only; validate `Host`, `Origin`, and `Sec-Fetch-Site` headers; strictly allowlist `/api/command` actions and reject non-finite numbers (`NaN`/`Infinity`).
   - Provide `/api/state`, `/api/logs`, `/api/topology`, `/api/topology/live` (>=15 Hz lightweight dynamic payload), `/api/frame` (`200 JPEG` / `204` unchanged / `204 + X-Override-Active: 1` / `503` waiting), and `/api/minimap_frame`.
2. **Frontend UI (`web/static/`)**:
   - Responsive dark UI (both desktop and portrait viewports): **Overview** (metrics, live annotated canvas, KVM/hunt controls, HP/MP/EXP bars & logs), **Platform Topology** (static SVG layers + high-Hz dynamic YOU dot applying `feet_offset`, route overlay, zoom/pan, patrol selectors, speed/tp params, zoomed minimap), **Vision & Keys** (model/stride/facing toggles, skill editor + SVG reach preview, live key test).
   - During `override_active`: render a centered static card **`小游戏高优接管中`** (with `game_type`/`phase`/start time), pause frame/minimap/topology-live polling, suppress disconnect/`no-frame` error banners, guard all in-flight fetches after every `await`, and automatically dismiss the card and resume live polling when `override_active` returns to `false` without requiring a manual page reload.

### Phase 8 — Graceful Entrypoint & Self-Verification (`run_bot.py`, `tests/`)
1. **Test Suite**: Write comprehensive standalone tests (with synthetic SHM buffers and mock HID gateways—zero live game required) covering SHM anti-tear & pause/resume, HID combos & `release_all`, `minimap_tracker` half-up scaling & `2^mag` math, graph/navigator edge cases, combat anti-oscillation, override 60 Hz coalescing/TTL/disconnect recovery/zero-encode sleep, Web server localhost rules & `204 + X-Override-Active: 1`, plus a static isolation scan confirming zero production memory-oracle or SHM-`unlink` violations.
2. **Verification Gate before Delivery**:
   - Run `python -m unittest discover -s tests -v` -> all pass.
   - Run `node --check web/static/app.js` -> exit code 0.
   - Confirm zero matches for Win32 `SendInput`/`SetCursorPos`/`mss` and zero production `SharedMemory(...create=True)` / `.unlink()` / `ReadProcessMemory` hits.
