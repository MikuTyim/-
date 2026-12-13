'use strict';
(()=>{
 const dialog=$('calibrationDialog'),canvas=$('calibrationCanvas'),submit=$('calibrationSubmit');
 let session=null,sequence=0,drag=null,busy=false,notice=null;
 const sourceButton=document.createElement('button');sourceButton.id='templateSourceSize';sourceButton.textContent='补录旧模板来源尺寸';
 $('calibrateFeature').after(sourceButton);
 const sourceStatus=document.createElement('p');sourceStatus.className='calibration-source';sourceStatus.id='templateResolutionStatus';
 $('calibrationSource').after(sourceStatus);
 const imageSize=image=>[image.naturalWidth||image.width,image.naturalHeight||image.height];
 function render(){
  const capability=state?.calibration,recording=state?.recording;
  const disabled=!capability?.available||!capability.can_calibrate||recording?.active||recording?.draining||dialog.open;
  $('calibrateName').disabled=disabled;$('calibrateFeature').disabled=disabled;
  sourceButton.disabled=!capability?.available||recording?.active||recording?.draining||dialog.open;
  const resolution=state?.template_resolution;
  sourceStatus.textContent=resolution?`模板匹配客户区：${resolution.client_size?.join('×')||'等待画面'}；`+
   Object.entries(resolution.assets||{}).map(([name,entry])=>`${name.replace('player_','')} ${entry.client_size?.join('×')||'资源'} → ${entry.scale.toFixed(3)}倍`).join('；')+
   (resolution.warnings?.length?'。注意：'+resolution.warnings.join('；'):''):'来源尺寸：等待定位数据';
  $('calibrationSource').textContent=capability?.available?`模板来源：${capability.source==='experiment'?'实验端独立标定':'当前客户端已有模板（首次沿用）'}。保存只影响实验端，不覆盖主程；标定前请停止 F7 录制。${notice?.profile===state?.settings?.profile?' 最近保存：'+notice.text:''}`:'请重启实验端加载标定功能；仅刷新网页不会更新旧服务。';
 }
 function fit(){
  if(!session?.image)return;
  const [w,h]=imageSize(session.image);canvas.width=w;canvas.height=h;
  const available=Math.max(200,(dialog.clientWidth||1000)-60),maxHeight=Math.max(180,window.innerHeight*.52);
  const scale=Math.min(available/w,maxHeight/h,session.phase==='polygon'?5:1);
  canvas.style.width=Math.round(w*scale)+'px';canvas.style.height=Math.round(h*scale)+'px';paint();
 }
 function paint(){
  if(!session?.image)return;
  const ctx=canvas.getContext('2d');ctx.imageSmoothingEnabled=false;
  ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(session.image,0,0);
  const points=session.points,rect=session.rect;
  ctx.strokeStyle='#000';ctx.lineWidth=5;
  function outline(){if(session.phase==='polygon'&&points.length){ctx.beginPath();points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));if(points.length>=3)ctx.closePath();ctx.stroke();}else if(rect)ctx.strokeRect(rect.x,rect.y,rect.w,rect.h);}
  outline();ctx.strokeStyle='#ff70ff';ctx.lineWidth=2;outline();
  if(session.phase==='polygon'&&points.length>=3){ctx.fillStyle='#ff70ff35';ctx.fill();}
  if(session.phase==='polygon'){ctx.fillStyle='#fff000';for(const [x,y] of points)ctx.fillRect(x-2,y-2,4,4);}
  submit.disabled=busy||!session.frozen||(session.phase==='polygon'?points.length<3:!rect||rect.w<(session.kind==='name'?48:16)||rect.h<(session.kind==='name'?8:20));
 }
 function phaseText(){
  const polygon=session.phase==='polygon';
  $('calibrationTitle').textContent=session.kind==='name'?'标定名牌 · 框选完整名字':'人物标定 '+(polygon?'2/2 · 圈选多边形特征':'1/2 · 框选完整身体');
  $('calibrationHelp').textContent=session.kind==='name'?'支持深底浅字、浅底深字。只框完整、清晰的角色名字，不含下方勋章/称号、公会、宠物和人物身体（至少48×8，最高55px）。名牌顶边尽量贴合脚底线。':polygon?'点击多个顶点圈住帽子或其他稳定特征；至少3点，不要交叉，不需重复点击起点。选择截图中人物的朝向，再保存。':'拖选从头顶到脚底的完整身体，框底必须对齐脚底站立线；确认后进入特征圈选。';
  $('calibrationFacingRow').hidden=!polygon;$('calibrationBack').hidden=!polygon;
  submit.textContent=session.kind==='feature'&&!polygon?'下一步：圈选特征':'保存实验模板';
 }
 async function begin(kind){
  if(!state?.calibration?.available)throw Error('请重启实验端加载标定功能');
  if(!state.calibration.can_calibrate)throw Error('请先取得有效游戏画面，并停止录制');
  const ticket=++sequence;session={kind,phase:'rectangle',points:[],rect:null,frozen:null,image:null};busy=false;
  canvas.width=0;canvas.height=0;
  $('calibrationZoom').getContext('2d').clearRect(0,0,220,140);
  $('calibrationCoordinates').textContent='等待原始截图';
  $('calibrationStatus').textContent='正在等待下一帧无叠框原始截图…';submit.disabled=true;
  phaseText();dialog.showModal();render();
  try{
   const frozen=await api('calibration/freeze',{});
   const image=await new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(Error('原始截图加载失败'));img.src=frozen.image;});
   if(ticket!==sequence||!dialog.open)return;
   Object.assign(session,{frozen,image,original:image});
   $('calibrationStatus').textContent=`已冻结客户端 ${frozen.profile} · ${frozen.width}×${frozen.height} 原始像素 · 10分钟有效。`;
   fit();
  }catch(error){if(ticket===sequence){dialog.close();message(error.message,true);}throw error;}
 }
 function point(event){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(canvas.width,(event.clientX-r.left)*canvas.width/r.width)),Math.max(0,Math.min(canvas.height,(event.clientY-r.top)*canvas.height/r.height))];}
 function zoom(position){
  if(!session?.image)return;
  const x=Math.min(canvas.width-1,Math.floor(position[0])),y=Math.min(canvas.height-1,Math.floor(position[1]));
  const ctx=$('calibrationZoom').getContext('2d');ctx.imageSmoothingEnabled=false;ctx.clearRect(0,0,220,140);
  ctx.drawImage(session.image,x-11,y-7,22,14,0,0,220,140);ctx.strokeStyle='#ff70ff';ctx.lineWidth=1;
  ctx.beginPath();ctx.moveTo(110,0);ctx.lineTo(110,140);ctx.moveTo(0,70);ctx.lineTo(220,70);ctx.stroke();
  $('calibrationCoordinates').textContent=`原图 X ${x} / Y ${y} · ${session.phase==='polygon'?session.points.length+'个顶点':session.rect?session.rect.w+'×'+session.rect.h+'px':'拖选矩形'} · 10倍放大`;
 }
 canvas.onpointerdown=event=>{
  if(busy||!session?.image)return;
  const p=point(event);
  if(session.phase==='polygon'){
   if(session.points.length>=64){$('calibrationStatus').textContent='最多64个顶点，请撤回或保存';return;}
   session.points.push([Math.min(canvas.width-1,Math.floor(p[0])),Math.min(canvas.height-1,Math.floor(p[1]))]);paint();
  }else{drag=p;canvas.setPointerCapture(event.pointerId);}
  zoom(p);
 };
 canvas.onpointermove=event=>{
  if(busy||!session?.image)return;
  const p=point(event);
  if(drag&&session.phase!=='polygon'){
   const x=Math.floor(Math.min(drag[0],p[0])),y=Math.floor(Math.min(drag[1],p[1]));
   session.rect={x,y,w:Math.ceil(Math.max(drag[0],p[0]))-x,h:Math.ceil(Math.max(drag[1],p[1]))-y};paint();
  }
  zoom(p);
 };
 canvas.onpointerup=()=>{drag=null;};canvas.onpointercancel=()=>{drag=null;};
 $('calibrationUndo').onclick=()=>{if(busy||!session)return;if(session.phase==='polygon')session.points.pop();else session.rect=null;paint();};
 $('calibrationBack').onclick=()=>{if(busy||!session)return;session.image=session.original;session.phase='rectangle';session.rect=session.whole;session.points=[];phaseText();fit();};
 submit.onclick=async()=>{
  if(submit.disabled||!session)return;
  if(session.kind==='feature'&&session.phase!=='polygon'){
   session.whole={...session.rect};const r=session.whole,crop=document.createElement('canvas');crop.width=r.w;crop.height=r.h;
   crop.getContext('2d').drawImage(session.original,r.x,r.y,r.w,r.h,0,0,r.w,r.h);
   session.image=crop;session.phase='polygon';session.points=[];session.rect=null;phaseText();fit();return;
  }
  busy=true;submit.disabled=true;$('calibrationCancel').disabled=true;
  const payload=session.kind==='name'?{id:session.frozen.id,kind:'name',rect:session.rect}:{id:session.frozen.id,kind:'feature',whole:session.whole,polygon:session.points,facing:$('calibrationFacing').value};
  $('calibrationStatus').textContent='正在保存完整模板版本…';
  try{const saved=await api('calibration/save',payload);notice={profile:session.frozen.profile,text:session.kind==='name'?'名牌模板':'多边形特征模板'};busy=false;dialog.close();message(saved.message+'；如需参与定位，请勾选对应算法并应用。');}
  catch(error){$('calibrationStatus').textContent=error.message;message(error.message,true);}
  finally{busy=false;$('calibrationCancel').disabled=false;if(dialog.open)paint();}
 };
 $('calibrationCancel').onclick=()=>{if(!busy)dialog.close();};
 dialog.addEventListener('cancel',event=>{if(busy)event.preventDefault();});
 dialog.addEventListener('close',()=>{sequence++;session=null;drag=null;render();});
 window.addEventListener('resize',()=>{if(dialog.open)fit();});
 $('calibrateName').onclick=action(()=>begin('name'));
 $('calibrateFeature').onclick=action(()=>begin('feature'));
 sourceButton.onclick=action(async()=>{
  const group=prompt('补录哪组旧模板？输入 name（名牌）或 feature（身体、特征与掩膜整组）。两组可分别补录。','name');
  if(group===null)return;
  if(!['name','feature'].includes(group.trim()))throw Error('请输入 name 或 feature');
  const value=prompt('填写这些原图标定时游戏客户区的像素宽×高，例如 1920x1080。不要填当前分辨率或显示器分辨率；不确定时请重新标定。');
  if(value===null)return;
  const match=value.trim().match(/^(\d{3,5})\s*[xX×,，]\s*(\d{3,5})$/);
  if(!match)throw Error('请填写宽x高，例如 1920x1080');
  if(!confirm('确认该组所有原图均来自 '+match[1]+'×'+match[2]+' 客户区？不会修改图片；错误尺寸会影响识别。'))return;
  const saved=await api('calibration/source',{group:group.trim(),client_size:[Number(match[1]),Number(match[2])]});
  message(saved.message);
 });
 window.LabCalibration={render,get open(){return dialog.open;}};render();
})();
