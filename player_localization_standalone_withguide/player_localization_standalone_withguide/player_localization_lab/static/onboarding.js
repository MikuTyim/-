'use strict';
/* Guided setup observes public state only: no settings requests or game input. */
(()=>{
 const KEY='player-localization-onboarding-v1',get=id=>document.getElementById(id);
 const card=get('setupGuide'),rings=get('guideRings'),resume=get('guideResume');
 let latest=null,index=0,active=false,minimized=false,storageOK=true,scheduled=false,returnFocus=null;
 let actionTarget=null,actionPhase=0,paintedIndex=-1,checklistSignature='';
 let stored=null;
 try{stored=JSON.parse(localStorage.getItem(KEY)||'null');}catch{storageOK=false;}
 if(!stored||!Number.isInteger(stored.step)||!['active','paused','completed'].includes(stored.status))stored=null;
 const pathKey=p=>String(p||'').trim().replace(/\\/g,'/').replace(/\/+$/,'').toLowerCase();
 function uiSnapshot(){
  if(typeof initialized==='undefined'||!initialized)return {};
  return {ready:true,resourcePath:get('resourceRoot')?.value,hwnd:get('hwnd')?.value,
   mapId:get('map_id')?.value,autoMap:get('auto_map')?.checked,
   algorithms:['locate_yellow','locate_name','locate_feature'].map(k=>get(k)?.checked),policy:get('feature_identity_policy')?.value};
 }
 function checks(s,ui={}){
  const settings=s?.settings||{},test=s?.resources?.test||{};
  const real=!s?.demo&&Number(settings.hwnd)>0&&s?.width>0&&s?.height>0;
  return {
   resources:!!(s?.resources?.path&&test.ok&&!test.busy&&test.applied&&pathKey(test.path)===pathKey(s.resources.path)
    &&(!ui.ready||pathKey(ui.resourcePath)===pathKey(s.resources.path))),
   capture:!!(real&&(!ui.ready||Number(ui.hwnd)===Number(settings.hwnd))),
   map:!!(real&&settings.map_id&&(Array.isArray(s?.world)||Object.keys(s?.world_context?.camera_bounds||{}).length)
    &&(!ui.ready||String(ui.mapId)===String(settings.map_id)&&ui.autoMap===settings.auto_map)),
   minimap:!!(real&&s?.minimap_box&&s?.yellow&&Array.isArray(s?.world)),
   algorithms:!!(settings.locate_yellow&&settings.locate_name&&settings.locate_feature&&['balanced','strict'].includes(settings.feature_identity_policy)
    &&(!ui.ready||ui.algorithms?.every(Boolean)&&ui.policy===settings.feature_identity_policy)),
   name:!!(real&&s?.name_loaded),
   feature:!!(real&&s?.feature_count>0),
   verify:!!(real&&s?.observed&&!s?.conflicted&&!s?.feature_identity_blocked&&!s?.prediction_only&&!s?.visual_matching_suppressed&&Array.isArray(s?.feet)&&['name_match','joint_match','feature_match','feature_confirmed'].includes(s?.source))
  };
 }
 function describe(key,s,ui={}){
  const c=checks(s,ui),settings=s?.settings||{},test=s?.resources?.test||{};
  const result=(phase,labels,done,target,label,message)=>({phase,items:labels.map((text,i)=>({text,done:!!done[i]})),target,label,message});
  const applied='.algorithm-panel button[type="submit"]';
  if(key==='resources'){
   const path=ui.ready?ui.resourcePath:test.path||s?.resources?.path,selected=!!String(path||'').trim();
   const matches=test.ok&&pathKey(path)===pathKey(test.path),labels=['选中资源目录','实读检测通过','保存并应用成功'];
   const done=[selected,matches,c.resources];
   if(c.resources)return result(3,labels,done,'#resourceStatus','已保存的资源目录','资源已经保存并应用成功。现在可以点击“下一步”，继续选择游戏窗口。');
   if(test.busy)return result(2,labels,done,'#resourceStatus','检测进度','正在实读资源，请等待检测结束；此时不能保存，也不能进入下一步。检测最多约15秒。');
   if(matches)return result(3,labels,done,'#resourceApply','保存并应用目录','检测已通过，但尚未保存！请点击金框中的【保存并应用目录】。出现“已保存并应用”后，“下一步”才会点亮。');
   if(selected)return result(2,labels,done,'#resourceTest','快速检测',test.message?.startsWith('检测失败')?'资源检测失败：'+test.message+'。请检查目录，再点击【快速检测】。':'目录已填写，但尚未完成本次检测。请点击【快速检测】；检测通过后，还必须点击【保存并应用目录】。');
   return result(1,labels,done,'#resourceBrowse','选择文件夹','先点击【选择文件夹】，选包含 Map、String、Mob 的根目录。选中目录不等于检测通过，也不等于保存。');
  }
  if(key==='capture'){
   const chosen=Number(ui.ready?ui.hwnd:settings.hwnd)>0,saved=chosen&&(!ui.ready||Number(ui.hwnd)===Number(settings.hwnd));
   const labels=['选中游戏窗口','应用窗口设置','取得有效画面'],done=[chosen,saved,c.capture];
   if(c.capture)return result(3,labels,done,'#stage','实时画面','游戏窗口已应用且有画面。请确认画面不是黑屏、没有选错窗口，然后点击“下一步”。');
   if(!chosen)return result(1,labels,done,'#hwnd','捕获窗口','请先点击“刷新”，再在【捕获窗口】中选择游戏。仅打开游戏不会自动选中窗口。');
   if(!saved)return result(2,labels,done,'#applySettings','应用实验设置','窗口已选中，但还没有应用！请点击金框中的【应用实验设置】；这里不是“保存并应用目录”按钮。');
   return result(3,labels,done,'#message','捕获状态','窗口已应用，正在等待有效画面。当前状态：'+(s?.status||'等待首帧')+'。黑屏时请检查窗口和 Windows 会话，不要反复保存资源目录。');
  }
  if(key==='map'){
   const pending=ui.ready&&(String(ui.mapId)!==String(settings.map_id||'')||ui.autoMap!==settings.auto_map);
   const labels=['应用地图识别设置','确认当前地图 ID','载入地图几何'],done=[!pending,!!settings.map_id,c.map];
   if(c.map)return result(3,labels,done,'#mapAssets','地图几何状态','当前地图 ID 与地图几何已载入。请对照游戏确认地图没有识别错，再点击“下一步”。');
   if(pending)return result(1,labels,done,'#applySettings','应用实验设置','地图 ID 或自动识别选项已修改，但尚未应用。请点击【应用实验设置】。');
   if(!settings.map_id)return result(2,labels,done,settings.auto_map?'#ocrNow':'#map_id',settings.auto_map?'立即 OCR':'当前地图 ID',settings.auto_map?'请点击【立即 OCR】，等待地图名称连续两帧确认。若始终失败，可关闭自动识别、填写正确 ID 后应用。':'请填写正确的【当前地图 ID】，然后点击【应用实验设置】；只填写数字不会载入地图。');
   return result(3,labels,done,'#mapAssets','地图几何状态','地图 ID 已确认，但几何尚未就绪。当前状态：'+(s?.map_asset_status||'等待加载')+'。请先解决这里的错误，再检查黄点。');
  }
  if(key==='minimap'){
   const labels=['找到小地图内框','检测到人物黄点','换算出黄点世界坐标'],done=[!!s?.minimap_box,!!s?.yellow,Array.isArray(s?.world)];
   if(c.minimap)return result(3,labels,done,'#stage','小地图与黄点','小地图范围、黄点和世界坐标均可用。请看图确认黄点确实是自己，再点击“下一步”。');
   if(!s?.minimap_box)return result(1,labels,done,'#roi','框选小地图内画布','还没有小地图内框。先等待自动检测；若仍没有，点击【框选小地图内画布】，拖选内部地图后松开保存。');
   if(!s?.yellow)return result(2,labels,done,'#yellow_algorithm','黄点算法','小地图内框已有，但没有检测到人物黄点。请检查框选范围和【黄点算法】；改变算法后须点击“应用实验设置”。');
   return result(3,labels,done,'#mapAssets','地图几何状态','黄点已经检测到，但世界坐标换算未成功。请核对当前地图 ID、地图几何和小地图内框；不需要因此重新标定人物。');
  }
  if(key==='algorithms'){
   const selected=ui.ready?ui.algorithms:[settings.locate_yellow,settings.locate_name,settings.locate_feature];
   const policy=ui.ready?ui.policy:settings.feature_identity_policy,labels=['勾选三种算法','选择定位策略','应用算法设置'];
   const done=[!!selected?.every(Boolean),['balanced','strict'].includes(policy),c.algorithms];
   if(c.algorithms)return result(3,labels,done,applied,'已应用的算法设置','三种算法及定位策略已应用。接下来标定自己的名牌和人物特征。');
   if(!done[0])return result(1,labels,done,'.algorithm-panel','参与定位的算法','请勾选【黄点＋镜头反推】【名牌匹配】【人物特征匹配】三项。勾选后还要点击【应用算法与实验设置】。');
   if(!done[1])return result(2,labels,done,'#feature_identity_policy','特征定位策略','请在【特征定位策略】选择“折中 · 单特征可定位”，然后应用。');
   return result(3,labels,done,applied,'应用算法与实验设置','选项已选好，但服务端仍未应用这些值。请点击金框中的【应用算法与实验设置】；仅勾选不会生效。');
  }
  if(key==='name'||key==='feature'){
   const name=key==='name',label=name?'标定名牌':'人物多边形标定',target=name?'#calibrateName':'#calibrateFeature';
   const labels=['有可标定的原始画面',name?'名牌模板已加载':'人物特征模板已加载'],done=[!!s?.calibration?.can_calibrate,c[key]];
   if(c[key])return result(2,labels,done,target,label,(name?'名牌':'人物特征')+'模板已加载，请确认是自己的当前外观。注意：模板加载成功，不代表本帧一定匹配成功。');
   if(s?.recording?.active||s?.recording?.draining)return result(1,labels,done,'#toggleRecording','停止同步录制','标定前需要停止 F7 录制，并等待录制保存完成；然后再点击【'+label+'】。');
   if(!s?.calibration?.can_calibrate)return result(1,labels,done,'#stage','实时画面','尚无可标定的原始画面。请先确保游戏窗口捕获正常；有画面后【'+label+'】按钮才会启用。');
   return result(2,labels,done,target,label,name?'现在点击【标定名牌】，框住完整名字并保存。仅画好框还不算完成，必须点击标定窗口里的保存按钮。':'现在点击【人物多边形标定】：先选完整身体并确认，再圈选稳定特征、选朝向，最后点击保存。两阶段没有保存完，特征不会加载。');
  }
  if(key==='verify'){
   if(s?.prediction_only||s?.visual_matching_suppressed)return result(1,['恢复视觉匹配','本帧真实定位'],[false,false],'#togglePrediction','恢复已勾选算法','F8 正在屏蔽视觉匹配。请再按一次 F8，或点击【恢复已勾选算法】，再观察真实定位。');
   return result(c.verify?2:1,['观察人物框是否正确','本帧真实定位通过'],[c.verify,c.verify],'#stage','实时画面',c.verify?'本帧真实匹配已通过。请确认框落在自己身上，而不是其他玩家；前面步骤全部通过后即可完成。':'仍未取得无冲突的真实人物匹配。当前状态：'+(s?.source||'等待画面')+'。紫色估算准心和“特征待确认”都不能代替真实匹配；请检查下面列出的未完成步骤。');
  }
  return {phase:0,items:[],target:'header',label:'页面顶部',message:'点击“下一步”开始设置。每步会明确提示当前还缺哪个动作，不会自动替你保存设置。'};
 }
 const steps=[
  {key:'welcome',title:'欢迎：完成第一次人物定位设置',targets:['header'],text:'按顺序完成下面 8 项设置。金色编号框就是本步对应的真实控件，可直接操作，不需要先关闭引导。',
   instructions:['先打开游戏，并让本实验端运行在同一个 Windows 用户会话中。','准备包含 Map、String、Mob 的客户端资源目录；人物模板需要由你自己标定。','本实验端只读画面，不会启动巡逻、攻击或替你移动人物。'],tip:'可以收起或稍后继续。完成后，顶部“首次设置引导 / 使用说明”可随时重新打开。'},
  {key:'resources',title:'选择并验证游戏资源',targets:['.resource-settings'],text:'资源用于地图名称、Canvas 和世界坐标换算，不是人物截图。',
   instructions:['点击“选择文件夹”，选同时包含 Map、String、Mob 的根目录，或直接输入该目录。','点击“快速检测”，等待地图名称与 Canvas 实读检查通过。','点击“保存并应用目录”。仅输入路径或检测通过，还不算保存。'],pending:'等待资源检测通过并保存应用。',tip:'目录在实验端所在电脑上，不在打开网页的另一台电脑上；没有可用资源时先“稍后设置”。'},
  {key:'capture',title:'选择游戏窗口并取得画面',targets:['#hwnd','#applySettings'],text:'从“捕获窗口”选择正在运行的游戏，再应用。',
   instructions:['点击“刷新”，选择标题和分辨率对应的游戏窗口。','点击下方“应用实验设置”，等待实时画面出现。','确认不是黑屏、不是别的窗口，也不是演示画面。'],pending:'等待已应用的游戏窗口输出有效画面。',tip:'如果窗口不在列表或捕获黑屏，先确认游戏未最小化、程序与游戏在同一 Windows 会话。引导不会替你切换游戏焦点。'},
  {key:'map',title:'确认当前地图与地图几何',targets:['#map_id','.map-ocr'],text:'地图 ID 必须与画面中的当前地图一致，才能正确使用黄点反推。',
   instructions:['勾选“自动识别地图名称”并应用，或点击“立即 OCR”。','等待名称连续两帧确认，并看到地图几何已载入。','如果名称无法识别，可关闭自动识别，填写正确地图 ID 后应用。'],pending:'等待当前地图 ID 和地图几何载入；可查看“尚未载入地图”处的原因。',tip:'OCR 首次可能需要加载模型。OneOCR 资源缺失时会尝试 RapidOCR，不必因此重新标定人物。'},
  {key:'minimap',title:'检查小地图框与人物黄点',targets:['.preview .bar','#stage'],text:'在实时画面左上角确认绿色小地图内框、黄色人物点；此步需要黄点能换算成世界坐标。',
   instructions:['优先等待自动框选，观察下方诊断的“黄点世界坐标”。','自动框不准时，点击“框选小地图内画布”，只拖选内部地图，不含标题栏和外边框。','想重新自动检测，点击“恢复自动框选”。手动框选时，引导会暂时让开。'],pending:'等待小地图范围、人物黄点和黄点世界坐标同时可用。',tip:'普通黄色 NPC 图标不一定是人物黄点；请对照自己在小地图上的位置。这里只检查数据可用，仍需你看图确认框选正确。'},
  {key:'algorithms',title:'启用视觉匹配与折中定位',targets:['.algorithm-panel','#feature_identity_policy'],text:'首次建议同时启用黄点反推、名牌匹配、人物特征匹配，采用折中策略。',
   instructions:['勾选顶部三种“参与定位的算法”。','将“特征定位策略”设为“折中 · 单特征可定位”（严格模式也支持）。','点击“应用算法与实验设置”或“应用实验设置”；首次建议先用 30 Hz，其余倍率先保留默认。'],pending:'等待三种算法勾选并真正应用，且定位策略有效。',tip:'只勾“黄点＋镜头反推”时，紫色准心是估算，不代表人物特征或名牌已匹配。引导不会自动勾选选项。'},
  {key:'name',title:'标定自己的完整名牌',targets:['#calibrateName','#calibrationSource'],text:'请找名字清晰、尽量无遮挡的位置，使用无叠框的原始截图标定。',
   instructions:['先停止 F7 录制，再点击“标定名牌”。','框住完整角色名字或名牌条；不包含下方勋章/称号、公会、宠物或人物身体。','名牌框顶边尽量贴合脚底线；检查放大预览后保存，等待“名牌：可用”。'],pending:'等待有效名牌模板加载；若保存失败，请看标定窗口里的具体原因。',tip:'深底浅字与浅底深字均支持。已有名牌模板会显示已完成，但请确认是自己的名字；仅模板已加载不代表本帧已匹配。'},
  {key:'feature',title:'标定身体和稳定人物特征',targets:['#calibrateFeature','#calibrationSource'],text:'这是两段式标定，脚底位置和人物朝向都很重要。',
   instructions:['点击“人物多边形标定”，先框选头顶到脚底的完整身体，框底贴合站立脚底线。','下一步用多个顶点圈住帽子或其他稳定且较独特的部位，避免背景和宠物。','选择截图中的朝向，再保存；等待特征模板加载。'],pending:'等待人物特征模板加载。',tip:'不要只圈一块普通颜色。换外观后应重新标定；新标定会记录客户区分辨率，换分辨率时按原图缩放。'},
  {key:'verify',title:'确认定位成功，完成首次设置',targets:['#stage','.metrics'],text:'先对照画面检查黄色真实匹配框，再尝试自己短距离移动或跳跃。',
   instructions:['确认框跟着你本人，而不是旁边玩家；状态应为名牌/特征真实匹配或已确认。','青色大框是镜头搜索范围；紫色预计脚底只是估算，不能单独证明定位成功。','需要排查时可用 F7 开始/停止同步录制、打开保存文件夹；F8 临时屏蔽/恢复视觉匹配，不是首次设置的必需操作。'],pending:'等待本帧真实匹配且没有定位冲突；请同时检查前面未完成的步骤。',tip:'完成按钮只有在所有设置检查通过时才可用。通过的是数据检查，不保证所有地图和遮挡场景都能正确识别；仍需看图核对人物。'}
 ];
 index=Math.max(0,Math.min(steps.length-1,stored?.step||0));
 function save(status){
  stored={status,step:index};
  try{localStorage.setItem(KEY,JSON.stringify(stored));}catch{storageOK=false;}
  get('guideStorage').textContent=storageOK?'进度保存在当前浏览器；引导不会自动修改配置或控制游戏。':'浏览器不允许保存引导进度；刷新后可能再次出现。引导不会修改识别配置。';
 }
 function targets(){return [...new Set([actionTarget,...steps[index].targets].filter(Boolean))].map(s=>document.querySelector(s)).filter(Boolean);}
 function suspended(){return !!(window.LabCalibration?.open||window.LabResources?.open||typeof selecting!=='undefined'&&selecting);}
 function position(){
  scheduled=false;rings.replaceChildren();
  if(!active||minimized||suspended())return;
  const boxes=targets().map(el=>el.getBoundingClientRect()).filter(r=>r.width&&r.height);
  card.classList.toggle('guide-at-top',!!boxes[0]&&boxes[0].top+boxes[0].height/2>innerHeight/2);
  for(const [i,r] of boxes.entries()){
   const left=Math.max(4,r.left-5),top=Math.max(4,r.top-5),right=Math.min(innerWidth-4,r.right+5),bottom=Math.min(innerHeight-4,r.bottom+5);
   if(right<=left||bottom<=top)continue;
   const ring=document.createElement('div');ring.className='guide-ring'+(i===0?' guide-action-ring':'');Object.assign(ring.style,{left:left+'px',top:top+'px',width:(right-left)+'px',height:(bottom-top)+'px'});
   const badge=document.createElement('span');badge.textContent=String(index+1)+(i===0&&actionPhase?'.'+actionPhase:'');ring.append(badge);rings.append(ring);
  }
 }
 function schedule(){if(!scheduled){scheduled=true;requestAnimationFrame(position);}}
 function locate(){targets()[0]?.scrollIntoView({behavior:'smooth',block:'center'});schedule();}
 function render(s){
  if(s)latest=s;
  const paused=suspended();card.hidden=!active||minimized||paused;resume.hidden=!active||!minimized||paused;
  if(!active){rings.replaceChildren();return;}
  const step=steps[index],ui=uiSnapshot(),ready=checks(latest,ui),done=step.key==='welcome'||ready[step.key],detail=describe(step.key,latest,ui);
  actionTarget=detail.target;actionPhase=detail.phase;
  get('guideProgress').textContent=`第 ${index+1} / ${steps.length} 步`+(detail.phase?` · 操作 ${detail.phase}/${detail.items.length}`:' · 首次设置');
  get('guideTitle').textContent=step.title;get('guideText').textContent=step.text;get('guideTip').textContent=step.tip;
  if(paintedIndex!==index){const instructions=get('guideInstructions');instructions.replaceChildren();for(const text of step.instructions){const li=document.createElement('li');li.textContent=text;instructions.append(li);}get('guideMore').open=false;paintedIndex=index;}
  const missing=steps.filter(x=>x.key!=='welcome'&&!ready[x.key]);
  const final=index===steps.length-1;
  const status=!latest?'等待实验端连接；可先阅读说明。':latest.demo?'当前是演示模式，不能确认真实游戏设置。':detail.message;
  const items=final?steps.filter(x=>x.key!=='welcome').map(x=>({text:x.title,done:!!ready[x.key],key:x.key})):detail.items;
  const signature=JSON.stringify([index,items]);
  if(signature!==checklistSignature){get('guideChecklist').replaceChildren();for(const item of items){const li=document.createElement('li');li.className=item.done?'guide-complete':'guide-incomplete';const text=(item.done?'✓ ':'○ ')+item.text;if(final&&!item.done){const button=document.createElement('button');button.type='button';button.textContent=text+' · 去检查';button.onclick=()=>move(steps.findIndex(x=>x.key===item.key)-index);li.append(button);}else li.textContent=text;get('guideChecklist').append(li);}checklistSignature=signature;}
  if(get('guideStatus').textContent!==status)get('guideStatus').textContent=status;
  get('guideStatus').classList.toggle('guide-ok',!!done&&(!final||!missing.length));
  get('guideNext').textContent=final?'完成首次设置':'下一步';get('guideNext').disabled=final?missing.length>0:!done;
  get('guideNext').title=get('guideNext').disabled?'尚未完成：'+detail.message:'本步已检查通过，可以继续';
  get('guideLocate').textContent=(innerWidth<700?'收起并定位：':'定位：')+detail.label;
  get('guideBack').disabled=index===0;get('guideSkip').hidden=final||step.key==='welcome';
  resume.textContent=`继续首次设置（${index+1}/${steps.length}）`;
  schedule();
 }
 function open(restart=false){
  if(restart)index=0;returnFocus=document.activeElement;active=true;minimized=false;save('active');render();locate();get('guideTitle').focus({preventScroll:true});
 }
 function move(delta){index=Math.max(0,Math.min(steps.length-1,index+delta));save('active');render();locate();get('guideTitle').focus({preventScroll:true});}
 function pause(){active=false;save('paused');render();returnFocus?.focus?.({preventScroll:true});}
 get('openGuide').onclick=()=>open(stored?.status==='completed');
 get('guideNext').onclick=()=>{
  if(get('guideNext').disabled)return;
  if(index===steps.length-1){active=false;stored={status:'completed',step:0};save('completed');render();get('openGuide').focus({preventScroll:true});}
  else move(1);
 };
 get('guideBack').onclick=()=>move(-1);get('guideSkip').onclick=()=>move(1);
 get('guideLocate').onclick=()=>{if(innerWidth<700){minimized=true;render();}locate();};get('guidePause').onclick=pause;
 get('guideMinimize').onclick=()=>{minimized=true;render();resume.focus({preventScroll:true});};resume.onclick=()=>{minimized=false;render();locate();get('guideTitle').focus({preventScroll:true});};
 window.addEventListener('resize',schedule);window.addEventListener('scroll',schedule,{passive:true,capture:true});
 window.addEventListener('keydown',e=>{if(active&&e.key==='Escape'&&!suspended()){pause();}});
 document.addEventListener?.('input',()=>{if(active)render();});document.addEventListener?.('change',()=>{if(active)render();});
 window.LabOnboarding={render,checks,describe,steps:steps.map(s=>({key:s.key,targets:s.targets})),get active(){return active;},get step(){return index;}};
 if(!stored||stored.status==='active')open();
 if(typeof state!=='undefined'&&state)render(state);
})();
