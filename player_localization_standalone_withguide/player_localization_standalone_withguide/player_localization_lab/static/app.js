'use strict';
const $=id=>document.getElementById(id);
let state=null, initialized=false, selecting=null, start=null, draft=null, objectUrl=null, previewBusy=false, lastMapId=null;
let predictionBusy=false;
let recordingBusy=false;
let persistentError='';
const numeric=['hwnd','capture_hz','player_hz','minimap_scale','world_screen_scale','base_speed','speed_percent','feature_threshold'];
const keys=['map_id','yellow_algorithm','flow_resize_mode','recording_mode','feature_identity_policy',...numeric];
const algorithmKeys=['locate_yellow','locate_name','locate_feature'];
function renderAlgorithms(){
 const s=state?.settings||{};
 const labels=algorithmKeys.filter(k=>s[k]===true).map(k=>({locate_yellow:'黄点＋镜头反推',locate_name:'名牌匹配',locate_feature:'人物特征匹配'})[k]);
 const pure=s.locate_yellow&&!s.locate_name&&!s.locate_feature;
 const policy=s.locate_feature&&['balanced','strict'].includes(s.feature_identity_policy)?` · 特征策略：${s.feature_identity_policy==='balanced'?'折中（单特征可定位）':'严格'}`:'';
 $('algorithmStatus').textContent='已应用：'+(labels.join(' ＋ ')||'等待新版实验端')+policy+(state?.prediction_only?' · F8 临时屏蔽视觉匹配':pure?' · 未视觉校正，紫色十字为估算位置':'');
}
async function api(path,body){const r=await fetch('/api/'+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const data=await r.json();if(!r.ok)throw Error(data.error||r.statusText);return data;}
function message(text,error=false){if(error)persistentError=text;$('message').textContent=text;$('message').style.color=error?'#ffa5ac':'#a7d8ce';}
function action(fn){return async e=>{persistentError='';try{await fn(e);}catch(err){message(err.message,true);}};}
function option(select,value,text){const o=document.createElement('option');o.value=String(value);o.textContent=text;select.append(o);}
async function refreshWindows(){const list=await api('windows');$('hwnd').replaceChildren();option($('hwnd'),0,'请选择捕获窗口');for(const w of list)option($('hwnd'),w.hwnd,`${w.title} · ${w.width}×${w.height}`);if(state)$('hwnd').value=String(state.settings.hwnd);}
async function catalog(){const data=await api('catalog');$('maps').replaceChildren();for(const id of data.maps)option($('maps'),id,id);}
const xy=v=>Array.isArray(v)?v.map(x=>Number(x).toFixed(1)).join('，'):'—';
const ms=v=>Number.isFinite(v)?v.toFixed(2)+' ms':'—';
function renderPredictionTest(){
 const enabled=state?.prediction_only===true, supported=typeof state?.prediction_only==='boolean';
 $('predictionTest').classList.toggle('active',enabled);
 $('togglePrediction').disabled=predictionBusy||!supported||state?.demo===true;
 $('togglePrediction').setAttribute('aria-pressed',String(enabled));
 $('togglePrediction').replaceChildren();const key=document.createElement('kbd');key.textContent='F8';$('togglePrediction').append(key,document.createTextNode(enabled?'恢复已勾选算法':'临时屏蔽视觉匹配'));
 const pure=state?.settings?.locate_yellow&&!state?.settings?.locate_name&&!state?.settings?.locate_feature;
 $('testTitle').textContent=enabled?'F8 对照中 · 名牌与特征已屏蔽':pure?'当前仅黄点反推 · 未视觉校正':'按已勾选算法定位';
 $('testHint').textContent=enabled?'观察紫色预计脚底和青色搜索框；再次按 F8 仅恢复上方已勾选的算法。':pure?'名牌与特征已经关闭，不需要再按 F8。可逐项勾选并应用，进行对照。':'F8 临时屏蔽名牌与特征；再次按下恢复已勾选算法，不改变勾选配置。';
 const age=state?.prior?.anchor_age;
 $('testDetails').textContent=!supported?'请重启实验端加载 F8 功能。':state.demo?'演示模式不执行识别对照。':enabled?`视觉锚点：${Number.isFinite(age)?age.toFixed(2)+' 秒前':'尚未建立'} · F8 不会启用未勾选的算法；未勾黄点时也不会反推`:'算法勾选保存到实验配置；F8 临时开关不保存、不重置镜头锚点。';
}
async function togglePrediction(){if(predictionBusy||$('togglePrediction').disabled)return;predictionBusy=true;renderPredictionTest();try{const result=await api('prediction-test',{});state={...state,prediction_only:result.prediction_only};message(result.prediction_only?'已临时屏蔽视觉匹配；按 F8 恢复已勾选算法。':'已恢复上方勾选的算法。');}finally{predictionBusy=false;renderPredictionTest();renderAlgorithms();}}
$('togglePrediction').onclick=action(togglePrediction);
function renderRecording(){
 const r=state?.recording, active=r?.active===true;
 const supported=['light','full'].includes(state?.settings?.recording_mode);
 $('recordingPanel').classList.toggle('active',active);
 $('toggleRecording').disabled=recordingBusy||!r||r.draining||(!active&&(!supported||state?.demo===true||!state?.settings?.hwnd));
 $('openRecordingFolder').disabled=!supported;
 $('toggleRecording').setAttribute('aria-pressed',String(active));
 $('toggleRecording').textContent=active?'F7 停止并保存录制':'F7 开始同步录制';
 const mode=(active||r?.draining?r?.mode||'full':state?.settings?.recording_mode)||'light';
 const counts=`${r?.frames||0} 帧数据 / ${r?.images??r?.frames??0} 张原图`;
 $('recordingTitle').textContent=r?.error?'录制已停止 · 保存异常':r?.draining?'正在保存尾帧，请稍候':active?`正在录制 · ${counts}`:r?.path?`已保存 ${counts}`:'同步录制未开始';
 $('recordingHint').textContent=r?.error||state?.recording_notice||(!supported?'请关闭旧实验端并重新启动，以加载轻量录制；正在录制时仍可按 F7 停止。':mode==='light'?'轻量无损 · PNG 原图最高 5 FPS；定位输出与单帧耗时仍逐帧同步；省略重复滚动统计。':'完整无损 · 每个处理帧都保存 BMP 原图和全部输出；磁盘写入量较大。');
 const gbPerMinute=(state?.width||0)*(state?.height||0)*3*(state?.actual_hz||state?.settings?.player_hz||30)*60/1073741824;
 $('recordingPath').textContent=(r?.path?`保存位置：${r.path}${r.pending_bytes?` · 待写 ${(r.pending_bytes/1048576).toFixed(1)} MiB`:''}`:'保存到实验端 recordings 文件夹')+(mode==='full'&&gbPerMinute?` · 约 ${gbPerMinute.toFixed(1)} GiB/分钟`:r?.image_bytes?` · 原图已写 ${(r.image_bytes/1048576).toFixed(1)} MiB`:'')+(r?.backpressure_samples?` · 写盘繁忙时延后 ${r.backpressure_samples} 次原图采样（数据保留）`:'');
}
async function toggleRecording(){if(recordingBusy||$('toggleRecording').disabled)return;recordingBusy=true;renderRecording();try{const result=await api('recording',{});state={...state,recording:result};message(result.active?'已开始原图与输出同步录制。':'已停止接收新帧，后台正在保存尾帧。');}finally{recordingBusy=false;renderRecording();}}
$('toggleRecording').onclick=action(toggleRecording);
$('openRecordingFolder').onclick=action(async()=>{const result=await api('recording-folder',{});message('已在实验端所在 Windows 会话打开：'+result.path);});
function renderNameDiagnostics(){
 const nd=state.nameplate_diagnostics,element=$('nameDiagnostics');if(!element)return;
 const reasons={name_matching_disabled:'名牌算法未勾选',visual_matching_suppressed:'视觉检测被屏蔽',invalid_glyph_template:'没有有效文字模板',no_glyph_peak:'未找到字形候选',glyph_rejected:'字形证据不足',glyph_identity_rejected:'字形身份校验拒绝',plate_colour_rejected:'底色检查拒绝',plate_colour_soft_bypass:'完整强字形通过，忽略底色变化',partial_identity_rejected:'残片身份不足',part_colour_rejected:'名牌部件底色拒绝',ui_excluded_peak:'候选落入UI屏蔽区',local_spatial_rejected:'局部位置与黄点不符',spatial_guard_rejected:'黄点/镜头位置校验拒绝',duplicate_full_identity:'完整名字重复，暂不选人',awaiting_identity_confirmation:'等待连续身份确认',part_geometry_rejected:'名牌部件几何校验拒绝',separated_glyphs_missing:'未找到同一原点的两端文字',glyph_feature_geometry_rejected:'名牌与特征位置不一致',joint_ui_excluded:'联合候选位于UI区',joint_plate_colour_rejected:'名牌残片底色拒绝',global_search_throttled:'全图搜索限频',background_search_pending:'等待后台救援'};
 const summary=Object.entries(nd?.counts||{}).filter(([k])=>reasons[k]).map(([k,n])=>`${reasons[k]}×${n}`).join('；');
 const candidate=nd?.selected?.evidence||nd?.latest_candidate?.evidence||nd?.events?.find(e=>e.stage==='verification')?.evidence;
 const outcome=nd?.observed?(nd.source?.includes('nametag')?'本帧名牌真实匹配':'本帧特征匹配，名牌未确认'):'未真实匹配（保留 / 估算不计入）';
 const identity=state.feature_identity;
 const identityReasons={waiting_independent_identity:'等待历史或独立黄点运动凭证',secondary_appearance_missing:'第二块身体外观未确认',ambiguous_features:'多个相似候选，禁止抢定位',history_motion_conflict:'与真实历史轨迹冲突',duplicate_capture_frame:'重复采集帧不增加计数',appearance_history_verified:'外观与历史轨迹确认',appearance_yellow_motion_verified:'外观与黄点运动确认',trusted_visual_history:'沿用可信视觉轨迹'};
  identityReasons.appearance_static_parts_verified='独立局部外观与连续静止黄点确认';
  identityReasons.feature_yellow_trajectory_verified='特征轨迹与黄点及独立背景运动连续确认';
  Object.assign(identityReasons,{feature_camera_roi_accepted:'折中：可信镜头内单特征通过',feature_short_sequence_accepted:'折中：单特征短序列通过',waiting_feature_short_sequence:'折中：等待单特征短序列',feature_yellow_motion_conflict:'特征位置与黄点历史运动矛盾',feature_sequence_motion_conflict:'候选连续轨迹不一致'});
  const parts=identity?.candidate?.body_parts;
  const identityText=identity?.candidate?` · ${identity.policy==='balanced'?'特征定位':'特征身份'}：${identity.confirmed?'已通过，可用于距离计算':'待确认，不用于攻击'} · 候选 ${identity.candidate_count??identity.count??0} 帧 / 确认证据 ${identity.count||0} 帧 · ${identityReasons[identity.reason]||identity.reason} · 身体分数 ${identity.candidate.body_score?.toFixed(2)??'—'}${parts?` · 独立身体块 ${parts.parts}，局部分数 ${parts.score>=0?parts.score.toFixed(2):'—'}`:''}`:'';
 element.textContent=nd?`名牌字形诊断：${summary||'本帧无拒绝记录'}${candidate?` · 灰度 ${candidate.gray_score?.toFixed(2)??'—'} / 字形 ${candidate.glyph_score?.toFixed(2)??'—'}`:''} · ${outcome}${identityText}。完整细节在下载诊断 / F7 录制。`:'请重启实验端加载名牌字形诊断。';
}
async function poll(){try{
 state=await api('state');$('connection').textContent=state.demo?'演示 · 不捕获游戏':'实验端已连接';
 renderPredictionTest();
 renderRecording();
 renderAlgorithms();
 window.LabResources?.render(state);
 window.LabCalibration?.render();
 if(!initialized){await Promise.all([refreshWindows(),catalog()]);for(const key of keys)$(key).value=String(state.settings[key]??(key==='capture_hz'?state.settings.player_hz:key==='flow_resize_mode'?'two_stage':key==='recording_mode'?'light':''));for(const key of algorithmKeys)$(key).checked=state.settings[key]===true;$('auto_map').checked=state.settings.auto_map;$('world_screen_scale_auto').checked=state.settings.world_screen_scale_auto===true;lastMapId=state.settings.map_id;initialized=true;}
 const legacy=!algorithmKeys.every(k=>typeof state.settings[k]==='boolean')||!['light','full'].includes(state.settings.recording_mode)||typeof state.settings.world_screen_scale_auto!=='boolean'||!['balanced','strict'].includes(state.settings.feature_identity_policy);
 const legacyMessage='当前连接的是旧实验进程，无法应用新版设置。请先关闭旧实验端，再运行 start.cmd；刷新网页不等于重启服务。';
 if(legacy)message(legacyMessage,true);else if(persistentError===legacyMessage)persistentError='';
 for(const button of $('settings').querySelectorAll('button[type="submit"]'))button.disabled=legacy;
 for(const button of document.querySelectorAll('button[form="settings"]'))button.disabled=legacy;
 if(state.settings.map_id!==lastMapId&&document.activeElement!==$('map_id')){$('map_id').value=state.settings.map_id;lastMapId=state.settings.map_id;}
 const ocr=state.map_ocr||{};
 $('ocrStatus').textContent=`${ocr.status||'等待标题'} · 名称：${ocr.name||'—'} · ID：${ocr.map_id||'—'}${ocr.hits?` · 确认 ${Math.min(2,ocr.hits)}/2`:''}`;
 $('ocrTiming').textContent=`${ocr.backend||'ONEOCR（待启动）'} · 识别 ${ms(ocr.ocr_ms)} · 首次加载 ${ms(ocr.init_ms)} · 含等待 ${ms(ocr.wall_ms)}${ocr.retry_s?` · 重试退避 ${ocr.retry_s}s`:''}（独立于人物定位）`;
 $('mapAssets').textContent=state.map_asset_status||'尚未载入地图';
 $('minimapScaleInfo').textContent=`${state.minimap_status||'等待画面'} · 实际 ${Number(state.minimap_scale||1).toFixed(4)}×${state.minimap_adaptive?'（窗口高度自适应）':''}`;
 $('worldScaleInfo').textContent=Number.isFinite(state.world_screen_scale)?`世界→屏幕：基准 ${Number(state.world_screen_scale_base||1).toFixed(4)} × 修正 ${Number(state.world_screen_scale_correction||1).toFixed(4)} = 实际 ${state.world_screen_scale.toFixed(4)} 倍`:'重启新版实验端后显示实际倍率；关闭自动时输入值为绝对倍率。';
 $('ocrNow').disabled=state.demo||!state.settings.hwnd;
 $('source').textContent=({none:'未定位',name_match:'名牌真实匹配',joint_match:'名牌残片＋特征联合匹配',feature_match:'特征真实匹配',feature_confirmed:'特征身份已确认',feature_pending:'特征待确认 · 不用于攻击',estimated:'镜头反推估算',yellow_only:state.prior?'纯黄点反推 · 未视觉校正':'纯黄点反推 · 等待地图与黄点',prediction_test:'F8 临时屏蔽 · 非真实匹配',demo:'演示画面',error:'配置 / 捕获异常'})[state.source]||state.source;
 $('loaded').textContent=state.demo?'仅检查网页外观':`名牌：${state.name_loaded?'可用':'未加载有效文字标定'} · 特征 ${state.feature_count||0} 个`;
 $('hz').textContent=(state.actual_hz||0).toFixed(1)+' Hz';$('capture').textContent=`捕获 ${(state.capture_fps||0).toFixed(1)} FPS · ${state.capture_backend||'未开始'}`;
 $('ms').textContent=ms(state.timings_ms?.localization_total);$('p95').textContent='最近 240 帧 P95：'+ms(state.timings_summary?.localization_total?.p95_ms);
 $('matchingMs').textContent=ms(state.timings_ms?.player_matching);$('matchingP95').textContent='最近 240 帧 P95：'+ms(state.timings_summary?.player_matching?.p95_ms);
 $('flowFrame').textContent='本帧光流：'+(state.background_flow_executed===true?'执行':state.background_flow_executed===false?'未执行':'—');
 $('flowResizeStatus').textContent='最近实际缩图：'+(({two_stage:'两级面积缩图',area:'单级面积缩图（原方法 / 小图直通）',waiting:'等待有效世界坐标'})[state.flow_resize_method]??'请重启实验端加载新算法');
 $('waitMs').textContent=ms(state.runtime_timings_ms?.rate_wait_actual);$('waitBudget').textContent='计划等待：'+ms(state.runtime_timings_ms?.rate_wait_requested);
 $('drawMs').textContent='预览绘图：'+ms(state.runtime_timings_ms?.preview_draw)+' · 捕获读取：'+ms(state.runtime_timings_ms?.capture_read);
 $('age').textContent=ms(state.frame_age_ms);$('jpeg').textContent='JPEG 编码：'+ms(state.jpeg_ms);
 $('world').textContent=xy(state.world);$('camera').textContent=xy(state.prior?.camera_world);$('feet').textContent=xy(state.feet)+(state.observed?'（真实匹配）':state.source==='yellow_only'?' · 估算请看下方预计脚底':'');
 $('prior').textContent=xy(state.prior?.screen)+' / '+xy(state.prior?.sigma);
 $('markerStatus').textContent='预计脚底：'+(({waiting:'等待有效黄点 / 镜头数据',conflicted:'定位冲突，暂不绘制',invalid:'坐标无效',outside:'预计位置在画面外',anchored:'紫色十字圈已绘制',unverified:'初始先验，尚未视觉校正'})[state.camera_marker_status]||'请重启实验端加载标记');
 $('quality').textContent=(state.prior?.flow_quality?.toFixed(2)||'—')+' / '+(Number.isFinite(state.prior?.anchor_age)?state.prior.anchor_age.toFixed(2)+' s':'未建立');
 $('input').textContent=(state.kalman?['左','静止','右'][state.kalman.direction+1]:'—')+' / '+(state.kalman?.v_max?.toFixed(1)||'—')+' px/s';
 $('rescueStatus').textContent=`全屏名牌救援：${state.rescue?.busy?'后台搜索中':'空闲'} · 最近执行 ${ms(state.rescue?.last_ms)}（异步耗时，不计入本帧定位；候选必须经当前帧再核验）。`;
 renderNameDiagnostics();
 const labels={resolution_adaptation:'分辨率适配',yellow_minimap:'黄点 / 小地图',world_conversion:'世界坐标转换',world_filter_context:'滤波 / 定位上下文',player_detection:'人物检测器（含光流 / 镜头）',player_matching:'人物匹配与定位校验',background_flow:'背景光流合计',background_resize:'↳ 光流缩图 / 灰度',background_corners:'↳ 光流特征点提取',background_track:'↳ 光流跟踪',camera_prior:'镜头先验',nameplate:'↳ 名牌匹配',polygon_feature:'↳ 多边形特征',localization_total:'完整定位流水线'};
 $('timings').replaceChildren();for(const [key,val] of Object.entries(state.timings_summary||{})){const tr=document.createElement('tr');for(const value of [labels[key]||key,val.count,val.mean_ms.toFixed(2),val.p95_ms.toFixed(2)]){const td=document.createElement('td');td.textContent=value;tr.append(td);}$('timings').append(tr);}
 const groups=state.timings_groups||{};
 $('timingWindow').textContent=groups.all?`同一最近 ${groups.all.count} 帧窗口（最多 240 帧）；改变频率并应用后重新采样。`:'等待分组统计；更新代码后请重启实验端。';
 $('timingGroups').replaceChildren();for(const [key,label] of [['all','全部帧'],['with_flow','执行光流'],['without_flow','未执行光流']]){const group=groups[key],metric=group?.metrics?.localization_total;const tr=document.createElement('tr');for(const value of [label,group?`${group.count} / ${(group.share*100).toFixed(1)}%`:'—',metric?metric.mean_ms.toFixed(2):'—',metric?metric.p95_ms.toFixed(2):'—']){const td=document.createElement('td');td.textContent=value;tr.append(td);}$('timingGroups').append(tr);}
 if(!state.width&&!selecting){$('frame').removeAttribute('src');$('empty').hidden=false;$('empty').textContent=state.status||'请选择捕获窗口';}
 if(!selecting&&!persistentError)message(state.status||'等待数据');
 window.LabOnboarding?.render(state);
 }catch(err){$('connection').textContent='实验端未连接';message(err.message,true);}finally{setTimeout(poll,500);}}
async function preview(){if(!selecting&&!previewBusy&&!document.hidden&&!window.LabCalibration?.open){previewBusy=true;try{const r=await fetch('/api/frame');if(r.ok){const next=URL.createObjectURL(await r.blob());await new Promise(resolve=>{const img=new Image();img.onload=()=>{$('frame').src=next;$('empty').hidden=true;if(objectUrl)URL.revokeObjectURL(objectUrl);objectUrl=next;resolve();};img.onerror=()=>{URL.revokeObjectURL(next);resolve();};img.src=next;});}}catch{}finally{previewBusy=false;}}setTimeout(preview,1000/30);}
$('settings').onsubmit=action(async e=>{e.preventDefault();const values={auto_map:$('auto_map').checked,world_screen_scale_auto:$('world_screen_scale_auto').checked};for(const key of algorithmKeys)values[key]=$(key).checked;if(!algorithmKeys.some(k=>values[k]))throw Error('至少勾选一种参与定位的算法');for(const key of keys)values[key]=numeric.includes(key)?Number($(key).value):$(key).value;const result=await api('settings',values);state={...state,settings:result};renderAlgorithms();renderPredictionTest();message('实验设置已保存；正在重新建立定位。');});
$('rate60').onclick=()=>{$('capture_hz').value=60;$('player_hz').value=60;message('捕获与计算已填写 60，请点击“应用实验设置”。');};
$('rate30').onclick=()=>{$('capture_hz').value=30;$('player_hz').value=30;message('捕获与计算已填写 30，请点击“应用实验设置”。');};
$('ocrNow').onclick=action(async()=>{await api('ocr',{});message('已请求标题 OCR，连续两帧确认后更新地图；不发送游戏输入。');});
$('refresh').onclick=action(refreshWindows);
$('reset').onclick=action(async()=>{await api('reset',{});message('已清空实验定位历史，不发送游戏按键。');});
$('auto').onclick=action(async()=>{cancelSelection();await api('settings',{minimap_roi:null});message('已恢复自动框选');});
$('clearExclusions').onclick=action(async()=>{await api('settings',{excluded_rois:[]});message('已清空实验排除区');});
$('report').onclick=action(async()=>{const report=await api('report');const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='player_localization_'+new Date().toISOString().replace(/[:.]/g,'-')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
$('shutdown').onclick=action(async()=>{if(!confirm('只关闭独立实验端？不会关闭主程或游戏。'))return;await api('shutdown',{});message('实验端已安全关闭。');});
function cancelSelection(){selecting=null;start=null;draft=null;$('selection').style.display='none';}
function beginSelection(kind){if(!$('frame').naturalWidth){message('请先取得游戏画面',true);return;}selecting=kind;const img=$('frame'),canvas=$('selection');canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;const r=img.getBoundingClientRect(),p=$('stage').getBoundingClientRect();Object.assign(canvas.style,{display:'block',left:r.left-p.left+'px',top:r.top-p.top+'px',width:r.width+'px',height:r.height+'px'});message(kind==='minimap'?'拖选小地图内部画布（不含标题与边框）；Esc 取消。':'拖选队友列表等人物识别排除区；Esc 取消。');}
$('roi').onclick=()=>beginSelection('minimap');$('exclude').onclick=()=>beginSelection('exclude');
const canvas=$('selection');function point(e){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(canvas.width,(e.clientX-r.left)*canvas.width/r.width)),Math.max(0,Math.min(canvas.height,(e.clientY-r.top)*canvas.height/r.height))];}
canvas.onpointerdown=e=>{start=point(e);canvas.setPointerCapture(e.pointerId);};
canvas.onpointermove=e=>{if(!start)return;const end=point(e);draft=[Math.round(Math.min(start[0],end[0])),Math.round(Math.min(start[1],end[1])),Math.round(Math.abs(end[0]-start[0])),Math.round(Math.abs(end[1]-start[1]))];const ctx=canvas.getContext('2d');ctx.clearRect(0,0,canvas.width,canvas.height);ctx.lineWidth=3;ctx.strokeStyle='#fff000';ctx.strokeRect(...draft);};
canvas.onpointerup=action(async()=>{if(!draft||draft[2]<4||draft[3]<4){cancelSelection();throw Error('框选范围太小');}const values=selecting==='minimap'?{minimap_roi:draft}:{excluded_rois:[...(state.settings.excluded_rois||[]),draft]};cancelSelection();await api('settings',values);message('已保存实验框选范围');});
window.addEventListener('keydown',e=>{if(window.LabCalibration?.open){if(e.key==='F7'||e.key==='F8')e.preventDefault();return;}if(e.key==='Escape')cancelSelection();if((e.key==='F8'||e.key==='F7')&&!e.ctrlKey&&!e.altKey&&!e.shiftKey&&!e.metaKey){e.preventDefault();if(!e.repeat)action(e.key==='F7'?toggleRecording:togglePrediction)(e);}});window.addEventListener('resize',cancelSelection);
poll();preview();
