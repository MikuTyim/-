'use strict';
(()=>{
 let current=null,dirty=false,actionBusy=false,browseBusy=false,folder=null,requested='',lastToken='';
 const input=$('resourceRoot'),dialog=$('resourceDialog');
 function render(s){
  current=s;
  if(!dirty)input.value=s.resources?.path||'';
  const result=s.resources?.test||{},supported=!!s.resources;
  if(result.ok&&result.token!==lastToken&&input.value.trim()===requested){input.value=result.path;lastToken=result.token;}
  const matches=result.ok&&input.value.trim()===result.path;
  $('resourceStatus').textContent=!supported?'请重启新版实验端启用资源目录设置':result.busy?result.message:matches?(result.applied?'已保存并应用 · 资源检测通过':result.message)+(Number.isFinite(result.elapsed_ms)?` · ${(result.elapsed_ms/1000).toFixed(2)} 秒`:''):dirty?'目录尚未验证，请点击快速检测':result.ok?'资源目录已检测':result.message||'尚未检测';
  $('resourceStatus').style.color=result.ok&&matches?'#8ff3d9':dirty&&!result.busy?'#ffd08b':'#b6c8d8';
  $('resourceChecks').replaceChildren();if(matches)for(const text of result.checks||[]){const li=document.createElement('li');li.textContent=text;$('resourceChecks').append(li);}
  if(!result.ok&&!result.busy&&result.path===input.value.trim()&&result.message?.startsWith('检测失败')){$('resourceStatus').textContent=result.message;$('resourceStatus').style.color='#ffa5ac';}
  const format=matches?result.format:s.resources?.format;
  $('resourceFormat').textContent=`${matches?'检测到':'当前资源读取'}格式：${format==='split_wz'?'分卷 WZ':format==='img'?'提取 IMG':'待连接'} · 格式自动识别；选择实验端所在电脑的目录，新目录使用独立档案。`;
  $('resourceBrowse').disabled=!supported||actionBusy||result.busy;
  $('resourceTest').disabled=!supported||actionBusy||result.busy||!input.value.trim();
  $('resourceApply').disabled=!supported||actionBusy||result.busy||!matches||result.applied===true||s.recording?.active||s.recording?.draining;
 }
 input.oninput=()=>{dirty=true;render(current||{});};
 async function test(){
  requested=input.value.trim();actionBusy=true;render(current||{});
  try{const result=await api('resources/test',{path:requested});current={...current,resources:{...current?.resources,test:result}};render(current);}
  finally{actionBusy=false;render(current||{});}
 }
 $('resourceTest').onclick=action(test);
 $('resourceApply').onclick=action(async()=>{
  actionBusy=true;render(current||{});
  try{const result=await api('resources/apply',{path:input.value.trim(),token:current.resources.test.token});current={...current,resources:{...current.resources,path:result.path,test:{...current.resources.test,applied:true}}};dirty=false;initialized=false;message(result.message);}
  finally{actionBusy=false;render(current||{});}
 });
 async function navigate(path){
  if(browseBusy)return;
  browseBusy=true;folder=null;$('resourceSelect').disabled=true;$('resourceBrowseStatus').textContent='正在读取目录…';
  try{
   const data=await api('resources/browse',{path});folder=data;$('resourceNavigation').value=data.path;
   $('resourceParent').disabled=data.parent===null;$('resourceDirectoryList').replaceChildren();
   for(const item of data.directories){const button=document.createElement('button');button.type='button';button.textContent='📁 '+item.name;button.onclick=action(()=>navigate(item.path));$('resourceDirectoryList').append(button);}
   $('resourceBrowseStatus').textContent=data.path||'请选择磁盘';if(data.truncated)$('resourceBrowseStatus').textContent+=' · 仅列出前256个目录，可手动输入完整路径';
   $('resourceSelect').disabled=!data.path;
  }catch(err){$('resourceBrowseStatus').textContent=err.message;throw err;}
  finally{browseBusy=false;}
 }
 $('resourceBrowse').onclick=action(async()=>{dialog.showModal();try{await navigate(input.value.trim()||'');}catch{await navigate('');}});
 $('resourceCancel').onclick=()=>dialog.close();
 $('resourceGo').onclick=action(()=>navigate($('resourceNavigation').value.trim()));
 $('resourceNavigation').onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();action(()=>navigate($('resourceNavigation').value.trim()))();}};
 $('resourceDrives').onclick=action(()=>navigate(''));
 $('resourceParent').onclick=action(()=>navigate(folder?.parent||''));
 $('resourceSelect').onclick=action(async()=>{if(!folder?.path||browseBusy)return;input.value=folder.path;dirty=true;dialog.close();await test();});
 window.LabResources={render,get open(){return dialog.open;}};
})();
