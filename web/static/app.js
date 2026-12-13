/* web/static/app.js — 本地控制台前端（无构建、无外部依赖）
 *
 * 硬约束（对应 SKILL.md Phase 7-2）：
 * 1. 接管期：显示静态卡片，暂停 frame/minimap/topology-live 轮询，抑制断连与
 *    无帧横幅；所有 await 之后都要重新检查接管状态，陈旧响应一律丢弃。
 * 2. 接管结束：卡片自动消失、实时轮询自动恢复，不需要手动刷新页面。
 * 3. 轮询互相独立（各自的 setTimeout 链），任何一个端点变慢都不会拖住其他端点。
 */
"use strict";

const API = {
  state: "/api/state",
  logs: "/api/logs",
  topology: "/api/topology",
  live: "/api/topology/live",
  frame: "/api/frame",
  minimap: "/api/minimap_frame",
  command: "/api/command",
};

const TICK = {
  state: 1000,
  live: 66,        // 15 Hz
  frame: 100,      // 10 Hz，与引擎 preview_hz 对齐
  minimap: 250,
  logs: 1500,
};

const app = {
  tab: "overview",
  epoch: 0,                 // 接管状态切换即自增，用来作废在途请求
  override: { active: false, game_type: "", phase: "", started_at: 0, seen_at: 0 },
  state: null,
  live: null,
  topology: null,
  frameSeq: -1,
  mmSeq: -1,
  frameUrl: "",
  mmUrl: "",
  logsText: "",
  patrol: new Set(),
  view: { left: 0, top: 0, w: 1000, h: 1000 },
  bounds: null,
  drag: null,
  connected: true,
  pending: {},
};

/* ------------------------------------------------------------------ */
/* DOM helpers                                                         */
/* ------------------------------------------------------------------ */
const el = (id) => document.getElementById(id);
const svgEl = (name) => document.createElementNS("http://www.w3.org/2000/svg", name);

function text(id, value) {
  const node = el(id);
  if (node && node.textContent !== value) node.textContent = value;
}

function fmt(value, digits = 1, suffix = "") {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "--";
  return `${Number(value).toFixed(digits)}${suffix}`;
}

function setConnected(ok) {
  if (app.connected === ok) return;
  app.connected = ok;
  el("conn-dot").classList.toggle("is-live", ok);
  if (ok) hideBanner();
}

function showBanner(message) {
  if (app.override.active) return;          // 接管期抑制错误横幅
  const node = el("banner");
  node.textContent = message;
  node.hidden = false;
}

function hideBanner() {
  const node = el("banner");
  if (node) node.hidden = true;
}

/* ------------------------------------------------------------------ */
/* HTTP                                                                */
/* ------------------------------------------------------------------ */
class HttpError extends Error {
  constructor(status, code) {
    super(`${status} ${code}`);
    this.status = status;
    this.code = code;
  }
}

async function request(path, options = {}) {
  const { method = "GET", body = null, timeout = 3000 } = options;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    return await fetch(path, {
      method,
      body,
      cache: "no-store",
      credentials: "same-origin",
      headers: body ? { "Content-Type": "application/json" } : undefined,
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
  }
}

async function getJSON(path) {
  const res = await request(path);
  if (!res.ok) {
    let code = "http_error";
    try {
      const data = await res.json();
      if (data && data.error) code = data.error;
    } catch (_) { /* 非 JSON 错误体 */ }
    throw new HttpError(res.status, code);
  }
  return res.json();
}

async function command(action, payload = {}) {
  const res = await request(API.command, {
    method: "POST",
    body: JSON.stringify({ action, payload }),
  });
  let data = null;
  try { data = await res.json(); } catch (_) { /* ignore */ }
  if (!res.ok || !data || data.ok === false) {
    throw new HttpError(res.status, (data && data.error) || "command_failed");
  }
  return data;
}

/* ------------------------------------------------------------------ */
/* 接管状态                                                            */
/* ------------------------------------------------------------------ */
function setOverride(info) {
  const next = {
    active: !!(info && info.active),
    game_type: (info && info.game_type) || "",
    phase: (info && info.phase) || "",
    started_at: (info && info.started_at) || 0,
    seen_at: 0,
  };
  const was = app.override.active;
  if (next.active === was) {
    app.override.game_type = next.game_type || app.override.game_type;
    app.override.phase = next.phase || app.override.phase;
    if (next.started_at) app.override.started_at = next.started_at;
    if (next.active) renderOverrideCard();
    return;
  }

  next.seen_at = next.active ? Date.now() : 0;
  app.override = next;
  app.epoch += 1;                       // 作废所有在途请求的后续处理
  app.frameSeq = -1;
  app.mmSeq = -1;

  const badge = el("override-badge");
  const card = el("override-card");
  if (next.active) {
    badge.hidden = false;
    card.hidden = false;
    hideBanner();
    renderOverrideCard();
    clearPendingPreview();
  } else {
    badge.hidden = true;
    card.hidden = true;
    // 立即恢复一次，避免用户等待下一个轮询周期
    void pollState();
    void pollLive();
    if (app.tab === "overview") void pollFrame();
    if (app.tab === "topology") void pollMinimap();
  }
}

function renderOverrideCard() {
  const o = app.override;
  text("ov-game", o.game_type || "—");
  text("ov-phase", o.phase || "—");
  text("ov-since", o.seen_at ? new Date(o.seen_at).toLocaleTimeString() : "—");
  updateOverrideElapsed();
}

function updateOverrideElapsed() {
  if (!app.override.active || !app.override.seen_at) return;
  const seconds = Math.max(0, Math.floor((Date.now() - app.override.seen_at) / 1000));
  const mm = String(Math.floor(seconds / 60)).padStart(2, "0");
  const ss = String(seconds % 60).padStart(2, "0");
  text("ov-elapsed", `${mm}:${ss}`);
}

function clearPendingPreview() {
  const img = el("frame-img");
  img.removeAttribute("src");
  if (app.frameUrl) {
    URL.revokeObjectURL(app.frameUrl);
    app.frameUrl = "";
  }
  clearOverlay();
}

/* ------------------------------------------------------------------ */
/* 轮询循环                                                            */
/* ------------------------------------------------------------------ */
function startLoop(name, intervalMs, fn) {
  let stopped = false;
  const tick = async () => {
    if (stopped) return;
    try {
      await fn();
    } catch (_) {
      /* 单个循环的异常不能终止整个循环 */
    }
    if (!stopped) setTimeout(tick, intervalMs);
  };
  app.pending[name] = { stop: () => { stopped = true; } };
  setTimeout(tick, Math.random() * 80);
  return app.pending[name];
}

async function pollState() {
  const gen = app.epoch;
  try {
    const data = await getJSON(API.state);
    if (gen !== app.epoch) return;                 // await 后再判
    if (!data || typeof data !== "object") return;
    app.state = data;
    setOverride(data.override);
    setConnected(true);
    if (app.override.active) return;               // 接管期不刷新实时数字
    renderState(data);
    if (!app.topology || app.topology.ok === false) {
      text("map-name", mapNameLabel(data));
    }
  } catch (err) {
    if (gen !== app.epoch || app.override.active) return;
    setConnected(false);
    showBanner(`控制平面不可达：${err.code || err.message}`);
  }
}

async function pollLive() {
  if (app.override.active || app.tab === "vision" || document.hidden) return;
  const gen = app.epoch;
  try {
    const data = await getJSON(API.live);
    if (gen !== app.epoch || app.override.active) return;
    if (!data || data.ok === false) return;
    app.live = data;
    if (data.override && data.override.active) {
      setOverride(data.override);
      return;
    }
    renderLive(data);
    setConnected(true);
  } catch (err) {
    if (gen !== app.epoch || app.override.active) return;
    if (err.status === 503) return;
    setConnected(false);
  }
}

async function pollFrame() {
  if (app.override.active || app.tab !== "overview" || document.hidden) return;
  const gen = app.epoch;
  try {
    const res = await request(`${API.frame}?seq=${app.frameSeq}`);
    if (gen !== app.epoch) return;
    if (res.status === 204) {
      if (res.headers.get("X-Override-Active") === "1") {
        setOverride({ ...app.override, active: true });
        return;
      }
      const seq = Number(res.headers.get("X-Frame-Seq") || -1);
      if (seq >= 0) app.frameSeq = seq;
      setConnected(true);
      return;
    }
    if (res.status === 503) {
      setConnected(true);
      showFrameEmpty("等待抓帧…");
      return;
    }
    if (!res.ok) throw new HttpError(res.status, "frame_failed");
    const blob = await res.blob();
    if (gen !== app.epoch || app.override.active) return;   // blob 等待后同样要判
    applyFrame(blob, Number(res.headers.get("X-Frame-Seq") || -1));
    text("frame-meta", `#${app.frameSeq} · ${res.headers.get("X-Frame-Age-Ms") || "?"} ms`);
    setConnected(true);
  } catch (err) {
    if (gen !== app.epoch || app.override.active) return;
    if (err.status === 503) return;
    showFrameEmpty("画面不可用");
  }
}

async function pollMinimap() {
  if (app.override.active || app.tab !== "topology" || document.hidden) return;
  const gen = app.epoch;
  try {
    const res = await request(`${API.minimap}?seq=${app.mmSeq}`);
    if (gen !== app.epoch) return;
    if (res.status === 204) {
      if (res.headers.get("X-Override-Active") === "1") {
        setOverride({ ...app.override, active: true });
        return;
      }
      const seq = Number(res.headers.get("X-Frame-Seq") || -1);
      if (seq >= 0) app.mmSeq = seq;
      return;
    }
    if (res.status === 503) {
      showMinimapEmpty("等待小地图…");
      return;
    }
    if (!res.ok) throw new HttpError(res.status, "minimap_failed");
    const blob = await res.blob();
    if (gen !== app.epoch || app.override.active) return;
    applyMinimap(blob, Number(res.headers.get("X-Frame-Seq") || -1));
  } catch (err) {
    if (gen !== app.epoch || app.override.active) return;
  }
}

async function pollLogs() {
  if (app.override.active || app.tab !== "overview" || document.hidden) return;
  const gen = app.epoch;
  try {
    const data = await getJSON(`${API.logs}?limit=120`);
    if (gen !== app.epoch || app.override.active) return;
    const lines = (data && data.lines) || [];
    const joined = lines.slice(-120).join("\n");
    if (joined === app.logsText) return;
    app.logsText = joined;
    const node = el("logs");
    node.textContent = joined;
    node.scrollTop = node.scrollHeight;
    text("log-count", `${lines.length} 行`);
  } catch (_) {
    if (gen !== app.epoch) return;
  }
}

/* ------------------------------------------------------------------ */
/* 渲染：概览                                                          */
/* ------------------------------------------------------------------ */
function renderState(data) {
  const cap = data.capture || {};
  const vis = data.vision || {};
  const pos = data.position;
  const status = data.status || {};
  const combat = data.combat || {};
  const loc = data.localization || {};

  text("m-capture", `${fmt(cap.fps, 1)} Hz${cap.paused ? " · 暂停" : ""}`);
  const capWin = cap.window || null;
  if (cap.backend === "window") {
    // 窗口模式要把「绑到了哪个窗口、多大」直接摆出来，否则标题关键词写错时
    // 只能靠猜；鼠标悬停可看完整标题。
    const size = capWin && capWin.client ? `${capWin.client[0]}x${capWin.client[1]}` : "--";
    const tag = capWin && capWin.grabber ? capWin.grabber : "window";
    text("m-source", `window ${size}`);
    const node = el("m-source");
    if (node) {
      const who = capWin && capWin.title ? capWin.title : "";
      node.title = `grabber=${tag}${who ? ` · ${who}` : ""}`;
    }
  } else {
    text("m-source", cap.backend || "shm");
  }
  text("m-vision", vis.enabled ? `${fmt(vis.fps, 1)} FPS` : "关闭");
  text("m-pos", pos ? `(${fmt(pos.wx, 0)}, ${fmt(pos.wy, 0)})` : "--");
  text("m-facing", app.live ? facingLabel(app.live.you && app.live.you.facing) : "--");
  text("m-mobs", `${vis.mobs ?? 0}`);
  text("m-combat", combat.state ? `${combat.state}${combat.auto_combat ? " · 自动" : ""}` : "--");
  text("m-loc", `${loc.source || "none"}${loc.available ? "" : "（不可用）"}`);
  text("m-maptitle", mapTitleLabel(data.map_title));
  const threads = data.threads || {};
  const alive = Object.values(threads).filter(Boolean).length;
  text("m-threads", Object.keys(threads).length ? `${alive}/${Object.keys(threads).length}` : "--");
  text("uptime", `运行 ${fmt(data.uptime_s, 0, "s")}`);
  text("state-meta", `seq ${cap.frame_seq ?? "--"}`);

  setBar("hp", status.hp_pct, "val-hp");
  setBar("mp", status.mp_pct, "val-mp");
  setBar("exp", status.exp_pct, "val-exp");
  text("val-exph", status.exp_per_hour ? `${Math.round(status.exp_per_hour).toLocaleString()} /h` : "--");
  text("status-source", status.source || "none");

  if (combat && combat.state) {
    text("combat-note", `巡点 ${combat.waypoint ?? "-"}/${combat.waypoint_total ?? "-"} · 已完 ${combat.sweeps_done ?? 0} 轮` +
      (combat.note ? ` · ${combat.note}` : ""));
    const auto = el("chk-auto");
    if (document.activeElement !== auto) auto.checked = !!combat.auto_combat;
    const mode = el("sel-mode");
    if (document.activeElement !== mode && combat.mode) mode.value = combat.mode;
  }

  // 视觉面板回填（仅当用户不在操作该控件时）
  const fps = el("rng-fps");
  if (fps && document.activeElement !== fps && vis.target_fps) {
    fps.value = String(Math.round(vis.target_fps));
    text("val-fps", String(Math.round(vis.target_fps)));
  }
  const stride = el("rng-stride");
  if (stride && document.activeElement !== stride && vis.keyframe_interval_s) {
    stride.value = String(vis.keyframe_interval_s);
    text("val-stride", Number(vis.keyframe_interval_s).toFixed(3));
  }
  const cap_chk = el("chk-cap");
  if (cap_chk && document.activeElement !== cap_chk) cap_chk.checked = !!vis.cap_fps_30;
  const lab = el("chk-labels");
  if (lab && document.activeElement !== lab) lab.checked = !!vis.show_box_labels;
  const fac = el("chk-facing");
  if (fac && document.activeElement !== fac) fac.checked = !!vis.facing_enabled;
  text("vision-meta", vis.enabled ? `${fmt(vis.fps, 1)} FPS · ${vis.mobs ?? 0} 目标` : "视觉未启用");
  if (vis.error) text("vision-note", vis.error);
}

function facingLabel(value) {
  if (value === 1 || value === "right") return "右 →";
  if (value === -1 || value === "left") return "左 ←";
  return "未知";
}

/** 当前地图标签：地图 ID + 标题识别结果（识别不符时明确标出）。 */
function mapNameLabel(data) {
  const map = (data && data.map) || {};
  const mt = (data && data.map_title) || {};
  const base = map.id ? `地图 ${map.id}${map.name ? ` · ${map.name}` : ""}` : "未加载地图";
  if (mt.matched_id && mt.matched_id !== map.id) {
    return `${base}（识别到 ${mt.matched_name || mt.matched_id}，不一致）`;
  }
  return base;
}

/** 「识别」指标：优先标题命中，其次 OCR 原文，最后给原因。 */
function mapTitleLabel(mt) {
  if (!mt || !mt.enabled) return "关闭";
  if (!mt.available) return `不可用${mt.reason ? ` · ${mt.reason}` : ""}`;
  if (mt.matched_id) {
    const name = mt.matched_name || `#${mt.matched_id}`;
    return mt.consistent === false ? `${name} · 不符` : name;
  }
  if (mt.raw_title) return `${mt.raw_title} · 未命中`;
  if (mt.attempts > 0) return "标题区无文字";
  return "识别中…";
}

function setBar(name, pct, valueId) {
  const v = Math.max(0, Math.min(100, Number(pct) || 0));
  const fill = el(`bar-${name}`);
  if (fill) fill.style.width = `${v}%`;
  text(valueId, `${v.toFixed(0)}%`);
}

function showFrameEmpty(message) {
  const node = el("frame-empty");
  if (!node) return;
  node.textContent = message;
  node.hidden = false;
}

function hideFrameEmpty() {
  const node = el("frame-empty");
  if (node) node.hidden = true;
}

function applyFrame(blob, seq) {
  const img = el("frame-img");
  const url = URL.createObjectURL(blob);
  const previous = app.frameUrl;
  img.onload = () => {
    if (previous) URL.revokeObjectURL(previous);
    hideFrameEmpty();
    drawOverlay();
  };
  img.src = url;
  app.frameUrl = url;
  if (seq >= 0) app.frameSeq = seq;
}

function clearOverlay() {
  const cv = el("frame-overlay");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
}

function drawOverlay() {
  const img = el("frame-img");
  const cv = el("frame-overlay");
  if (!img || !cv) return;
  const w = img.naturalWidth || 0;
  const h = img.naturalHeight || 0;
  if (!w || !h) return;
  if (cv.width !== w || cv.height !== h) {
    cv.width = w;
    cv.height = h;
  }
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  const live = app.live;
  if (!live || !live.you || live.you.wx === null || live.you.wx === undefined) return;
  const view = live.view || { width: w, height: h, scale: 1, player_y_ratio: 0.62 };
  const k = (w / Math.max(1, view.width)) * (Number(view.scale) || 1);
  const cx = w / 2;
  const cy = h * (Number(view.player_y_ratio) || 0.62);

  ctx.lineWidth = Math.max(1, 1.6 * (w / 1280));
  for (const t of live.targets || []) {
    const [wx, wy, label] = t;
    const sx = cx + (wx - live.you.wx) * k;
    const sy = cy + (wy - live.you.wy) * k;
    if (sx < -40 || sx > w + 40 || sy < -40 || sy > h + 40) continue;
    const r = Math.max(6, 9 * k);
    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.strokeStyle = label === "dying" ? "rgba(210,153,34,.75)" : "rgba(248,81,73,.85)";
    ctx.stroke();
    ctx.fillStyle = "rgba(248,81,73,.14)";
    ctx.fill();
  }

  // 角色：脚底在 (cx, cy)，身体中心按 feet_offset 上移
  const feetUp = (Number(live.you.feet_offset) || 0) * k;
  ctx.beginPath();
  ctx.arc(cx, cy, Math.max(4, 5 * k), 0, Math.PI * 2);
  ctx.fillStyle = "rgba(75,163,255,.9)";
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(cx, cy - feetUp * 0.15);
  ctx.lineTo(cx, cy - feetUp);
  ctx.strokeStyle = "rgba(207,230,255,.55)";
  ctx.stroke();
  const face = live.you.facing || 0;
  if (face !== 0) {
    ctx.beginPath();
    ctx.moveTo(cx, cy - feetUp);
    ctx.lineTo(cx + face * 14 * k, cy - feetUp);
    ctx.strokeStyle = "rgba(207,230,255,.9)";
    ctx.stroke();
  }
}

/* ------------------------------------------------------------------ */
/* 渲染：拓扑                                                          */
/* ------------------------------------------------------------------ */
function renderLive(live) {
  if (app.tab === "overview") drawOverlay();
  if (app.tab === "topology") renderTopoLive(live);
  if (live && live.you && live.you.facing !== undefined) {
    text("m-facing", facingLabel(live.you.facing));
  }
}

function buildTopology(top) {
  app.topology = top;
  const empty = el("topo-empty");
  if (!top || top.ok === false) {
    if (empty) { empty.textContent = "未加载地图（引擎无地图数据）"; empty.hidden = false; }
    text("topo-meta", "no map");
    return;
  }
  if (empty) empty.hidden = true;
  indexPlatforms(top);                        // 边绘制依赖平台锚点，必须先建索引

  const fragFh = document.createDocumentFragment();
  for (const f of top.footholds || []) {
    const [x1, y1, x2, y2] = f;
    const line = svgEl("line");
    line.setAttribute("x1", x1); line.setAttribute("y1", y1);
    line.setAttribute("x2", x2); line.setAttribute("y2", y2);
    fragFh.appendChild(line);
  }
  el("layer-footholds").replaceChildren(fragFh);

  const fragEdges = document.createDocumentFragment();
  for (const e of top.edges || []) {
    const a = platformAnchor(top, e.src);
    const b = platformAnchor(top, e.dst);
    if (!a || !b) continue;
    const line = svgEl("line");
    line.setAttribute("x1", a[0]); line.setAttribute("y1", a[1]);
    line.setAttribute("x2", b[0]); line.setAttribute("y2", b[1]);
    fragEdges.appendChild(line);
  }
  el("layer-edges").replaceChildren(fragEdges);
  el("layer-edges").style.display = el("topo-show-edges").checked ? "" : "none";

  const fragRope = document.createDocumentFragment();
  for (const r of top.ropes || []) {
    const line = svgEl("line");
    line.setAttribute("x1", r.x); line.setAttribute("y1", r.top);
    line.setAttribute("x2", r.x); line.setAttribute("y2", r.bottom);
    if (r.ladder) line.setAttribute("class", "is-ladder");
    fragRope.appendChild(line);
  }
  el("layer-ropes").replaceChildren(fragRope);

  const fragPortal = document.createDocumentFragment();
  for (const p of top.portals || []) {
    const c = svgEl("circle");
    c.setAttribute("cx", p.x); c.setAttribute("cy", p.y); c.setAttribute("r", 7);
    fragPortal.appendChild(c);
  }
  el("layer-portals").replaceChildren(fragPortal);

  app.bounds = top.bounds || { left: 0, top: 0, right: 1000, bottom: 1000 };
  resetView();

  text("map-name", mapNameLabel({
    map: top.map,
    map_title: (app.state || {}).map_title,
  }));
  text("topo-meta", `平台 ${top.platforms.length} · 边 ${top.edges_total}${top.edges_truncated ? "（截断）" : ""} · 绳索 ${top.ropes.length} · 门 ${top.portals.length}`);
  const mm = top.minimap || {};
  text("mm-meta", `${mm.width}×${mm.height} · mag ${mm.magnification}`);
  buildPatrol(top);
  fillSkillForm(top.skills || null);
  fillPhysics(top.physics || null);
}

function platformAnchor(top, id) {
  const p = (top._index || {})[id];
  if (p) return [(p.lo + p.hi) / 2, (p.y_lo + p.y_hi) / 2];
  return null;
}

function indexPlatforms(top) {
  const index = {};
  for (const p of top.platforms || []) index[p.id] = p;
  top._index = index;
}

function resetView() {
  const b = app.bounds;
  if (!b) return;
  app.view = {
    left: b.left,
    top: b.top,
    w: Math.max(1, b.right - b.left),
    h: Math.max(1, b.bottom - b.top),
  };
  applyViewBox();
}

function applyViewBox() {
  const v = app.view;
  el("topo-svg").setAttribute("viewBox", `${v.left} ${v.top} ${v.w} ${v.h}`);
}

function zoomTopo(factor, px = 0.5, py = 0.5) {
  const v = app.view;
  const b = app.bounds;
  if (!b) return;
  const baseW = Math.max(1, b.right - b.left);
  const baseH = Math.max(1, b.bottom - b.top);
  const nextW = Math.min(baseW * 1.2, Math.max(baseW * 0.05, v.w / factor));
  const ratio = nextW / v.w;
  const nextH = v.h * ratio;
  const anchorX = v.left + px * v.w;
  const anchorY = v.top + py * v.h;
  v.left = anchorX - px * nextW;
  v.top = anchorY - py * nextH;
  v.w = nextW;
  v.h = nextH;
  applyViewBox();
}

function renderTopoLive(live) {
  if (!live) return;
  const you = live.you || {};
  const group = el("layer-you");
  if (!group) return;
  if (you.wx === null || you.wx === undefined) {
    group.replaceChildren();
  } else {
    const feetY = you.wy;
    const bodyY = (Number(you.wy) || 0) - (Number(you.feet_offset) || 0);
    let dot = group.querySelector(".you-dot");
    if (!dot) {
      const halo = svgEl("circle"); halo.setAttribute("class", "you-halo"); halo.setAttribute("r", 26);
      dot = svgEl("circle"); dot.setAttribute("class", "you-dot"); dot.setAttribute("r", 6);
      const facing = svgEl("line"); facing.setAttribute("class", "you-facing");
      const label = svgEl("text"); label.setAttribute("class", "you-label"); label.textContent = "YOU";
      group.append(halo, dot, facing, label);
      group._halo = halo;
      group._dot = dot;
      group._facing = facing;
      group._label = label;
    }
    const halo = group._halo, facing = group._facing, label = group._label;
    for (const node of [halo, dot]) {
      node.setAttribute("cx", you.wx);
      node.setAttribute("cy", bodyY);
    }
    const face = you.facing || 0;
    facing.setAttribute("x1", you.wx);
    facing.setAttribute("y1", bodyY);
    facing.setAttribute("x2", Number(you.wx) + face * 30);
    facing.setAttribute("y2", bodyY);
    facing.style.display = face === 0 ? "none" : "";
    label.setAttribute("x", Number(you.wx) + 10);
    label.setAttribute("y", bodyY - 10);
    dot.setAttribute("data-feet-y", feetY);
  }

  const routeGroup = el("layer-route");
  const route = live.route || [];
  if (!route.length) {
    routeGroup.replaceChildren();
  } else {
    let poly = routeGroup.querySelector("polyline");
    if (!poly) {
      poly = svgEl("polyline");
      routeGroup.appendChild(poly);
    }
    const pts = [];
    const first = route[0];
    if (first.y1 !== null && first.y1 !== undefined) pts.push(`${first.x1},${first.y1}`);
    for (const seg of route) {
      if (seg.y2 !== null && seg.y2 !== undefined) pts.push(`${seg.x2},${seg.y2}`);
    }
    poly.setAttribute("points", pts.join(" "));
  }

  const tGroup = el("layer-targets");
  const frag = document.createDocumentFragment();
  for (const t of live.targets || []) {
    const c = svgEl("circle");
    c.setAttribute("cx", t[0]);
    c.setAttribute("cy", t[1] - 20);
    c.setAttribute("r", 14);
    frag.appendChild(c);
  }
  tGroup.replaceChildren(frag);
}

function showMinimapEmpty(message) {
  const node = el("mm-empty");
  if (!node) return;
  node.textContent = message;
  node.hidden = false;
}

function applyMinimap(blob, seq) {
  const img = el("mm-img");
  const url = URL.createObjectURL(blob);
  const previous = app.mmUrl;
  img.onload = () => {
    if (previous) URL.revokeObjectURL(previous);
    const empty = el("mm-empty");
    if (empty) empty.hidden = true;
    // 布局可能尚未完成（图片刚插入），下一帧再量实际显示倍率
    requestAnimationFrame(() => {
      const zoom = img.naturalWidth ? (img.clientWidth / img.naturalWidth) : 1;
      if (zoom > 0) text("mm-zoom", `${zoom.toFixed(1)}×`);
    });
  };
  img.src = url;
  app.mmUrl = url;
  if (seq >= 0) app.mmSeq = seq;
}

/* ------------------------------------------------------------------ */
/* 巡逻平台                                                            */
/* ------------------------------------------------------------------ */
function buildPatrol(top) {
  const list = el("patrol-list");
  if (!list) return;
  const platforms = (top.platforms || []).slice().sort((a, b) => {
    if (b.mobs !== a.mobs) return b.mobs - a.mobs;
    return a.lo - b.lo;
  });
  const selected = new Set(top.waypoints || []);
  app.patrol = selected;
  list.replaceChildren();
  if (!platforms.length) {
    const node = document.createElement("div");
    node.className = "patrol-empty";
    node.textContent = "无平台数据";
    list.appendChild(node);
    return;
  }
  const frag = document.createDocumentFragment();
  for (const p of platforms) {
    const row = document.createElement("label");
    row.className = `patrol-item${p.narrow ? " is-narrow" : ""}`;
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = selected.has(p.id);
    box.dataset.pid = p.id;
    box.addEventListener("change", onPatrolChange);
    const pid = document.createElement("span");
    pid.className = "pid";
    pid.textContent = `${p.id} · ${Math.round(p.lo)}~${Math.round(p.hi)}${p.narrow ? " · 窄" : ""}`;
    const mobs = document.createElement("span");
    mobs.className = "pmobs";
    mobs.textContent = p.mobs ? `怪 ${p.mobs}` : "";
    row.append(box, pid, mobs);
    frag.appendChild(row);
  }
  list.appendChild(frag);
  text("patrol-note", `已选 ${selected.size} / ${platforms.length} 个平台`);
}

let patrolTimer = 0;
function onPatrolChange() {
  const boxes = Array.from(el("patrol-list").querySelectorAll("input[type=checkbox]"));
  const ids = boxes.filter((b) => b.checked).map((b) => b.dataset.pid);
  app.patrol = new Set(ids);
  text("patrol-note", `已选 ${ids.length} / ${boxes.length} 个平台`);
  clearTimeout(patrolTimer);
  patrolTimer = setTimeout(() => {
    command("combat.waypoints", { ids }).catch((err) => {
      showBanner(`巡点下发失败：${err.code || err.message}`);
    });
  }, 200);
}

async function setPatrolAll() {
  const path = el("btn-patrol-all");
  path.disabled = true;
  try {
    const data = await command("combat.waypoints", { all: true });
    const ids = new Set(data.waypoints || []);
    app.patrol = ids;
    for (const box of el("patrol-list").querySelectorAll("input[type=checkbox]")) {
      box.checked = ids.has(box.dataset.pid);
    }
    text("patrol-note", `已恢复默认 ${ids.size} 个巡点`);
  } catch (err) {
    showBanner(`恢复默认巡点失败：${err.code || err.message}`);
  } finally {
    path.disabled = false;
  }
}

/* ------------------------------------------------------------------ */
/* 物理参数                                                            */
/* ------------------------------------------------------------------ */
function fillPhysics(physics) {
  if (!physics) return;
  setRange("rng-speed", "val-speed", physics.speed_pct, 0);
  setRange("rng-tpx", "val-tpx", physics.teleport_dist_x, 0);
  setRange("rng-tpy", "val-tpy", physics.teleport_dist_y, 0);
  text("phys-meta", `走速 ${fmt(physics.walk_speed, 0)} px/s · feet ${fmt(physics.feet_offset, 0)}`);
}

function setRange(rangeId, valueId, value, digits) {
  const node = el(rangeId);
  if (!node) return;
  if (document.activeElement !== node) node.value = String(value ?? node.value);
  text(valueId, fmt(node.value, digits));
}

let physicsTimer = 0;
function onPhysicsChange() {
  text("val-speed", el("rng-speed").value);
  text("val-tpx", el("rng-tpx").value);
  text("val-tpy", el("rng-tpy").value);
  clearTimeout(physicsTimer);
  physicsTimer = setTimeout(() => {
    command("physics.update", {
      speed_pct: Number(el("rng-speed").value),
      teleport_dist_x: Number(el("rng-tpx").value),
      teleport_dist_y: Number(el("rng-tpy").value),
    }).then((data) => {
      if (data && data.physics) fillPhysics(data.physics);
    }).catch((err) => showBanner(`物理参数下发失败：${err.code || err.message}`));
  }, 180);
}

/* ------------------------------------------------------------------ */
/* 技能编辑                                                            */
/* ------------------------------------------------------------------ */
function skillInputs(slot) {
  return Array.from(document.querySelectorAll(`[data-slot="${slot}"][data-key]`));
}

function fillSkillForm(skills) {
  if (!skills) return;
  for (const slot of ["single", "aoe"]) {
    const data = skills[slot];
    if (!data) continue;
    for (const input of skillInputs(slot)) {
      const key = input.dataset.key;
      if (data[key] === undefined || data[key] === null) continue;
      if (document.activeElement === input) continue;
      input.value = String(data[key]);
    }
  }
  renderReachPreview();
}

function readSkill(slot) {
  const out = {};
  for (const input of skillInputs(slot)) {
    const key = input.dataset.key;
    const value = input.value.trim();
    if (key === "key") {
      if (value) out.key = value;             // 空键位不下发，避免技能变成不能触发
    } else if (value !== "") {
      out[key] = Number(value);
    }
  }
  return out;
}

async function applySkill(slot) {
  const payload = Object.assign({ slot }, readSkill(slot));
  try {
    const data = await command("skills.update", payload);
    if (data && data.skills) fillSkillForm(data.skills);
    text("reach-note", `${slot} 已更新`);
  } catch (err) {
    showBanner(`技能更新失败：${err.code || err.message}`);
  }
}

function renderReachPreview() {
  const single = readSkill("single");
  const aoe = readSkill("aoe");
  const maxRange = Math.max(
    120,
    Number(single.reach_x) || 0,
    Number(single.behind_x) || 0,
    Number(aoe.reach_x) || 0,
    Number(aoe.behind_x) || 0,
  );
  const originX = 70;
  const originY = 200;
  const pxPerWorld = (400 - originX) / (maxRange * 1.08);
  const draw = (rectId, labelId, skill, color, dy) => {
    const rect = el(rectId);
    const label = el(labelId);
    if (!rect || !label) return;
    const reach = Number(skill.reach_x) || 0;
    const behind = Number(skill.behind_x) || 0;
    const up = Number(skill.reach_y_up) || 0;
    const down = Number(skill.reach_y_down) || 0;
    const x = originX - behind * pxPerWorld;
    const w = Math.max(2, (reach + behind) * pxPerWorld);
    const y = originY - up * pxPerWorld + dy;
    const h = Math.max(2, (up + down) * pxPerWorld);
    rect.setAttribute("x", x.toFixed(1));
    rect.setAttribute("y", y.toFixed(1));
    rect.setAttribute("width", w.toFixed(1));
    rect.setAttribute("height", h.toFixed(1));
    label.textContent = `${skill.key || "?"} +${reach | 0}/-${behind | 0}`;
    label.setAttribute("y", (y - 3).toFixed(1));
    label.setAttribute("fill", color);
  };
  draw("rv-single", "rv-single-lbl", single, "#9ff0ff", 0);
  draw("rv-aoe", "rv-aoe-lbl", aoe, "#7cf5c4", 0);
}

/* ------------------------------------------------------------------ */
/* 命令：通用下发                                                      */
/* ------------------------------------------------------------------ */
async function runCommand(action, payload, okMessage) {
  try {
    const data = await command(action, payload);
    if (okMessage) text("key-result", okMessage(data));
    return data;
  } catch (err) {
    showBanner(`命令失败 ${action}：${err.code || err.message}`);
    return null;
  }
}

/* ------------------------------------------------------------------ */
/* 事件绑定                                                            */
/* ------------------------------------------------------------------ */
function bindTabs() {
  for (const tab of document.querySelectorAll(".tab")) {
    tab.addEventListener("click", () => setTab(tab.dataset.tab));
  }
}

function setTab(name) {
  if (!name || app.tab === name) return;
  app.tab = name;
  if (history.replaceState) history.replaceState(null, "", `#${name}`);
  for (const tab of document.querySelectorAll(".tab")) {
    const active = tab.dataset.tab === name;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
  }
  for (const panel of document.querySelectorAll(".tab-panel")) {
    panel.classList.toggle("is-active", panel.id === `tab-${name}`);
  }
  if (name === "overview") {
    void pollFrame();
    void pollLive();
    void pollLogs();
  } else if (name === "topology") {
    if (!app.topology || app.topology.ok === false) void loadTopology();
    void pollMinimap();
    void pollLive();
  }
}

async function loadTopology() {
  try {
    const data = await getJSON(API.topology);
    if (!data) return;
    buildTopology(data);
    if (data.ok === false) {
      showBanner("引擎尚未加载地图，拓扑不可用");
    }
  } catch (err) {
    if (app.override.active) return;
    showBanner(`拓扑加载失败：${err.code || err.message}`);
  }
}

function bindControls() {
  el("btn-pause").addEventListener("click", () => runCommand("engine.pause", {}, () => "引擎已暂停"));
  el("btn-resume").addEventListener("click", () => runCommand("engine.resume", {}, () => "引擎已恢复"));
  el("btn-release").addEventListener("click", () => runCommand("keys.release_all", {}, () => "已释放全部按键"));
  el("btn-loc-reset").addEventListener("click", () => runCommand("localization.reset", {}, () => "定位已复位"));

  el("chk-auto").addEventListener("change", (ev) => {
    runCommand("combat.auto", { enabled: ev.target.checked });
  });
  el("sel-mode").addEventListener("change", (ev) => {
    runCommand("combat.mode", { mode: ev.target.value });
  });
  el("num-sweeps").addEventListener("change", (ev) => {
    const value = Math.max(0, Math.min(999, Number(ev.target.value) || 0));
    ev.target.value = String(value);
    runCommand("combat.sweeps", { sweeps: value });
  });

  el("btn-patrol-all").addEventListener("click", setPatrolAll);
  el("btn-patrol-default").addEventListener("click", setPatrolAll);

  el("topo-show-edges").addEventListener("change", (ev) => {
    el("layer-edges").style.display = ev.target.checked ? "" : "none";
  });

  for (const btn of document.querySelectorAll("[data-zoom]")) {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.zoom;
      if (mode === "in") zoomTopo(1.3);
      else if (mode === "out") zoomTopo(1 / 1.3);
      else resetView();
    });
  }

  for (const node of [el("rng-speed"), el("rng-tpx"), el("rng-tpy")]) {
    node.addEventListener("input", onPhysicsChange);
  }

  el("rng-fps").addEventListener("input", (ev) => text("val-fps", ev.target.value));
  el("rng-fps").addEventListener("change", (ev) => {
    runCommand("vision.config", { target_fps: Number(ev.target.value) });
  });
  el("rng-stride").addEventListener("input", (ev) => text("val-stride", Number(ev.target.value).toFixed(3)));
  el("rng-stride").addEventListener("change", (ev) => {
    runCommand("vision.config", { keyframe_interval_s: Number(ev.target.value) });
  });
  el("chk-cap").addEventListener("change", (ev) => {
    runCommand("vision.config", { cap_fps_30: ev.target.checked });
  });
  el("chk-labels").addEventListener("change", (ev) => {
    runCommand("vision.config", { show_box_labels: ev.target.checked });
  });
  el("chk-facing").addEventListener("change", (ev) => {
    runCommand("vision.facing", { enabled: ev.target.checked },
      () => (ev.target.checked ? "朝向检测已启用" : "朝向检测已关闭"));
  });

  for (const btn of document.querySelectorAll("[data-apply]")) {
    btn.addEventListener("click", () => applySkill(btn.dataset.apply));
  }
  for (const input of document.querySelectorAll("[data-slot][data-key]")) {
    input.addEventListener("input", renderReachPreview);
  }

  el("rng-hold").addEventListener("input", (ev) => text("val-hold", ev.target.value));
  el("btn-key-test").addEventListener("click", async () => {
    const key = el("sel-key").value;
    const hold = Number(el("rng-hold").value);
    if (app.override.active) {
      text("key-result", "接管进行中，按键测试已被拒绝");
      return;
    }
    try {
      const data = await command("keys.test", { key, hold_ms: hold });
      text("key-result", `${key} 已下发（${data.hold_ms ?? hold} ms）`);
    } catch (err) {
      text("key-result", `下发失败：${err.code || err.message}`);
      if (!app.override.active) showBanner(`按键测试失败：${err.code || err.message}`);
    }
  });

  bindTopoPointer();
}

function bindTopoPointer() {
  const svg = el("topo-svg");
  const wrap = el("topo-wrap");

  svg.addEventListener("wheel", (ev) => {
    if (!app.bounds) return;
    ev.preventDefault();
    const rect = svg.getBoundingClientRect();
    const px = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
    const py = Math.min(1, Math.max(0, (ev.clientY - rect.top) / rect.height));
    zoomTopo(ev.deltaY < 0 ? 1.18 : 1 / 1.18, px, py);
  }, { passive: false });

  svg.addEventListener("pointerdown", (ev) => {
    if (!app.bounds) return;
    app.drag = { x: ev.clientX, y: ev.clientY, left: app.view.left, top: app.view.top };
    wrap.classList.add("is-panning");
    svg.setPointerCapture(ev.pointerId);
  });

  svg.addEventListener("pointermove", (ev) => {
    if (!app.drag) return;
    const rect = svg.getBoundingClientRect();
    const dx = (ev.clientX - app.drag.x) / Math.max(1, rect.width) * app.view.w;
    const dy = (ev.clientY - app.drag.y) / Math.max(1, rect.height) * app.view.h;
    app.view.left = app.drag.left - dx;
    app.view.top = app.drag.top - dy;
    applyViewBox();
  });

  const end = (ev) => {
    if (!app.drag) return;
    app.drag = null;
    wrap.classList.remove("is-panning");
    try { svg.releasePointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
  };
  svg.addEventListener("pointerup", end);
  svg.addEventListener("pointercancel", end);
  svg.addEventListener("pointerleave", (ev) => { if (ev.buttons === 0) end(ev); });
}

/* ------------------------------------------------------------------ */
/* 启动                                                                */
/* ------------------------------------------------------------------ */
function boot() {
  bindTabs();
  bindControls();
  renderReachPreview();
  setInterval(updateOverrideElapsed, 1000);

  const initial = (location.hash || "").replace(/^#/, "");
  if (initial === "topology" || initial === "vision") setTab(initial);

  startLoop("state", TICK.state, pollState);
  startLoop("live", TICK.live, pollLive);
  startLoop("frame", TICK.frame, pollFrame);
  startLoop("minimap", TICK.minimap, pollMinimap);
  startLoop("logs", TICK.logs, pollLogs);

  void loadTopology();
  void pollState();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}

