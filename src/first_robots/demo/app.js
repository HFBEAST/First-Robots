'use strict';
const $ = id => document.getElementById(id);
const all = selector => document.querySelectorAll(selector);
const initial = {cupX:355, cupY:0, yaw:30, trayX:355, trayY:-120};
const labels = {cupX:'X', cupY:'Y', yaw:'朝向', trayX:'X', trayY:'Y'};
const statuses = {idle:'等待指令', ready:'等待确认', changed:'场景已变', unobserved:'观测不足',
  no_space:'空间不足', clarify:'需要补充', blocked:'预演受阻', cancelled:'已取消', completed:'搬运完成',
  failed:'验收失败', unsupported:'任务超出范围', invalid:'请重新说明', stale_confirmation:'确认已过期',
  no_plan:'没有可执行计划', expired:'会话已结束', error:'操作中断', holding:'持杯中'};
const phases = {fixture_settle:['初始稳定',-1],pregrasp:['接近杯子',0],descend:['下探',0],close:['夹紧',1],
  lift:['抬升',2],transfer:['移动杯子',3],lower:['放下',4],release:['松爪',4],retreat:['退回',5],final_settle:['检查承重',5]};
// Where a new thing appears: the first one stands between the arm and the mug.
const spots=[{x:235,y:0,h:100},{x:300,y:160,h:60},{x:450,y:120,h:80},{x:200,y:170,h:50}];
let things=[], limits;
let token, holding=false, busy=false, ready=false, closed=false, view='wide', dirty=false, sceneState, lastPrompt;
const ai = () => $('mode').value === 'astra';
const heldCheck = () => $('check').value === 'held';
const show = (id, text) => $(id).textContent=text;
function scene(){
  const s = {missing:$('missing').checked};
  for (const key of Object.keys(initial)) s[key]=$(key).valueAsNumber;
  s.things=things.map(t=>({kind:t.kind,x:t.x,y:t.y,h:t.h}));
  return s;
}
function drawThings(take=[]){
  $('things').replaceChildren();
  things.forEach((t,n)=>{
    const row=document.createElement('div');
    row.className='thing'+(take.includes(n)?' named':'');
    const name=document.createElement('b');
    name.textContent=(n+1)+' '+(t.kind==='box'?'盒子':'圆罐');
    row.append(name);
    for(const [key,label] of [['x','X'],['y','Y'],['h','高']]){
      const wrap=document.createElement('label'),el=document.createElement('input');
      el.type='number';el.step=1;[el.min,el.max]=limits.fields[key];el.value=t[key];
      el.setAttribute('aria-label','第 '+(n+1)+' 件'+label);
      el.oninput=()=>{dirty=true;$('confirm').disabled=true;t[key]=el.valueAsNumber;};
      el.onchange=()=>send('scene');
      wrap.append(label,el);row.append(wrap);
    }
    const drop=document.createElement('button');
    drop.textContent='拿走';drop.setAttribute('aria-label','拿走第 '+(n+1)+' 件');
    drop.onclick=()=>{things.splice(n,1);drawThings();dirty=true;send('scene');};
    row.append(drop);
    $('things').append(row);
  });
  show('thingNote',take.length?'标红的是要拿走的':'');
}
function add(kind){
  if(things.length>=limits.most) return;
  const spot=spots.find(p=>!things.some(t=>Math.hypot(t.x-p.x,t.y-p.y)<60))||spots[0];
  things.push({kind,...spot});drawThings();dirty=true;send('scene');
}
function lock(){
  all('button,select,input,textarea').forEach(el=>el.disabled=busy || closed);
  $('reset').disabled=busy;
  $('mode').disabled=busy || holding;
  $('check').disabled=busy || holding;
  if(holding) all('.edit button,.edit input').forEach(el=>el.disabled=true);
  const draft=ready && Boolean($('text').value.trim());
  $('confirm').disabled=busy || closed || !ready || dirty || draft;
  if(ready) show('confirm',draft?'请先分析修改或清空输入':$('confirm').dataset.label);
  $('cancel').disabled=busy || closed || !token;
  if(limits && things.length>=limits.most) $('addBox').disabled=$('addCan').disabled=true;
  if ($('missing').checked) all('#trayFields input,#flip').forEach(el=>el.disabled=true);
}
function change(key,value){
  $(key).value=value;
  $(key+'Slide').value=value;
  dirty=true;
  $('confirm').disabled=true;
}
function setup(fields){
  for(const [key,value] of Object.entries(initial)){
    const group=key.startsWith('tray')?'tray':'cup';
    const field=document.createElement('div');
    field.className='field';
    const title=(group==='cup'?'杯子':'托盘')+labels[key];
    const name=document.createElement('label');
    name.htmlFor=key;
    name.textContent=labels[key];
    field.append(name);
    for(const type of ['range','number']){
      const el=document.createElement('input');
      el.type=type;
      el.id=key+(type==='range'?'Slide':'');
      [el.min,el.max]=fields[key];
      el.step=key==='yaw'?(type==='range'?1:'0.001'):1;
      el.value=value;
      el.setAttribute('aria-label',title+(type==='range'?'滑块':'数值'));
      el.oninput=()=>{
        dirty=true;
        $('confirm').disabled=true;
        $(type==='range'?key:key+'Slide').value=el.value;
      };
      el.onchange=()=>send('scene');
      field.append(el);
    }
    $(group+'Fields').append(field);
  }
}
function examples(prefill=true){
  const moves=[['左移 2 cm','向左移 2 厘米'],['上移 2 cm','向上移 2 厘米'],['放回原位','放回原位']];
  if(!$('missing').checked) moves.push(['放进托盘','放进托盘']);
  const opts = holding ? moves : ai() ? [['放进托盘','请把桌上的杯子放进托盘里。'],['把手留给我','请把杯子放进托盘，把手留给我，不要碰杯把。'],['改抓杯把','改一下，只能抓杯把。'],['只拿起','把杯子拿起来，先别放下。']] :
    [['搬杯到托盘','把带把手的杯子放到托盘里'],['只拿起','把杯子拿起来'],['重新观察','重新观察']];
  $('examples').replaceChildren();
  for(const [label,text] of opts){
    const btn=document.createElement('button');
    btn.textContent=label;
    btn.title=text;
    btn.onclick=()=>{$('text').value=text;lock();$('text').focus();};
    $('examples').append(btn);
  }
  if(prefill) $('text').value=opts[0][1];
  show('privacy',ai()?'发送文字与仿真状态至 Azure，按量计费':'仅支持示例句，不调用模型');
}
function progress(i){
  all('#timeline span').forEach((el,n)=>el.className=n<i?'past':n===i?'now':'');
}
function notice(title,msg,warn=false){
  show('status',title);show('message',msg);
  $('answer').classList.toggle('warn',warn);
  $('badge').classList.toggle('warn',warn);
}
function observe(obs){
  const xy=v=>v.map(n=>(n*1000).toFixed(1)).join(', ');
  show('cup',obs?xy(obs.center_xy_m):'—');
  show('angle',obs?obs.yaw.toFixed(2)+'°':'—');
  show('tray',obs?.tray?xy(obs.tray.center_xy_m):'—');
  show('others',!obs?'—':obs.things?.length?obs.things.length+' 件':'没有');
  $('others').title=(obs?.things||[]).map(t=>xy(t.center_xy_m)+'，高 '+(t.height_m*100).toFixed(0)+' cm').join(' / ');
  show('views',obs?'两路角差 '+obs.camera_disagreement_deg.toFixed(2)+'° · 坐标 mm':'未取得成对观测');
  $('angle').title=obs?Object.values(obs.cameras).map(v=>v.heading_deg.toFixed(3)+'°').join(' / '):'';
}
function reason(p){
  if(!p) return '未预演';
  if(p.passed) return '✓  物理预演通过';
  const [why,phase]=p.reason.split(':');
  const stage=phases[phase]?.[0]||'';
  if(why==='held_contact_predicted') return stage+'持物预测会碰撞';
  if(why.includes('penetration')) return stage+'会碰撞';
  if(why.startsWith('endpoint_preflight')) return stage+'端点不可达';
  if(why.includes('jaw_contact')) return stage+'夹持不稳';
  if(why.includes('ik_failed')) return stage+'姿态无解';
  if(why==='placement_postcondition_failed') return '落盘验收失败';
  if(why==='object_not_lifted') return '未能提起';
  return '未通过预演';
}
function preview(ps){
  for(const [id,part] of [['body','杯身'],['handle','杯把']]){
    const p=ps[part];
    show(id,reason(p));
    $(id).className=p?(p.passed?'ok':'bad'):'';
    $(id).title=p?.reason||'';
  }
}
function update(event,action,text){
  if(event.image){
    $('frame').src='data:image/jpeg;base64,'+event.image;
    if(event.phase){
      show('sensorTitle','执行前双深度观测');
      const [title,i]=phases[event.phase];
      show('phase',title);progress(i);
      show('clock',event.seconds.toFixed(2)+' s');
      show('height','杯心高度 '+event.height_mm.toFixed(1)+' mm');
      show('badge','仿真执行中');
      notice('正在'+title,'确认复查已通过，画面来自当前仿真步。');
    }
    return;
  }
  if(event.status==='error') throw new Error(event.message);
  token=event.token;ready=event.ready;closed=event.closed;dirty=false;
  show('count','· 剩余 '+event.turns_left+' 轮');
  if(event.status==='view') return;
  if(holding!==event.holding){
    holding=Boolean(event.holding);
    examples(false);
  }
  $('held').hidden=!holding;
  if(holding && event.held_part){
    show('held','正夹住'+event.held_part+' · 杯心高度 '+event.height_mm.toFixed(1)+' mm · 布景已锁定');
    show('sensorTitle','抓取前双深度观测');
    $('text').placeholder=$('missing').checked?'继续移动或放回原位':'继续移动、放回原位或放入托盘';
  }
  const title=statuses[event.status]||event.status;
  const warn=['changed','blocked','failed','unobserved','clarify','no_space','invalid','unsupported','stale_confirmation'].includes(event.status);
  show('badge',title);
  show('phase',action==='confirm' && event.status==='completed'?'已完成':title);
  if(event.observation || ['reset','scene'].includes(action) || event.status==='unobserved') observe(event.observation);
  if(action!=='confirm' || event.status==='changed') preview(event.previews);
  if(action!=='confirm' && !holding) drawThings(event.take);
  show('limit','抓法'+(event.restriction==='不限'?'不限':'仅限'+event.restriction));
  if(event.held_check!==undefined) $('check').value=event.held_check?'held':'frozen';
  const model=event.proposal && !['invalid','expired'].includes(event.status)?'Astra 建议 · '+event.proposal:event.ready?'本地预演 · '+event.part:title;
  const message=event.message.replace('输入“确认执行”','点击下方确认按钮');
  notice(model,message+(closed?' 开始新任务请重置。':''),warn);
  $('confirm').dataset.label=ready?'确认'+(event.goal||'执行')+' · '+event.part+'  #'+event.revision:'确认执行';
  show('confirm',$('confirm').dataset.label);
  if(event.status==='completed') progress(6);
  if(event.error_mm!==undefined) show('metrics','落点偏差 '+event.error_mm.toFixed(2)+' mm　托盘承重 '+event.support_n.toFixed(3)+' N');
  if(action!=='scene' && action!=='reset' || event.status==='changed'){
    const item=document.createElement('li');
    item.textContent=(text||({confirm:'确认执行',cancel:'取消任务',scene:'调整布景'})[action])+'\n'+message+
      (event.model?'\nAstra 原答　'+event.model:'')+
      (event.usage?'\n用量　输入 '+event.usage.prompt_tokens+' / 输出 '+event.usage.completion_tokens+' token':'');
    $('history').prepend(item);
  }
  if(action==='ask'){
    lastPrompt=text;$('text').value='';
    show('last','上次输入　'+text);$('last').hidden=false;
    if(!holding) $('text').placeholder='继续补充、修改要求，或点击下方确认执行';
  }
  if(event.status==='changed' && lastPrompt && !$('text').value.trim()) $('text').value=lastPrompt;
}
async function send(action){
  if(busy) return;
  const text=action==='ask'?$('text').value.trim():'';
  if(action==='ask' && (!text||text==='确认执行')){
    if(text){$('text').value='';lock();}
    notice('请核对指令',text?'请使用当前计划的确认执行按钮。':'请输入任务，或点击示例填入指令。',true);
    return;
  }
  for(const key of Object.keys(initial)){
    if(!Number.isFinite($(key).valueAsNumber)||!$(key).checkValidity()){
      $(key).reportValidity();notice('请检查坐标','输入值不在场景范围内。',true);return;
    }
  }
  const wrong=[...all('#things input')].find(el=>!Number.isFinite(el.valueAsNumber)||!el.checkValidity());
  if(wrong){wrong.reportValidity();notice('请检查坐标','输入值不在场景范围内。',true);return;}
  const pose=scene();
  if(action==='scene' && sceneState===JSON.stringify(pose)){dirty=false;lock();}
  if(action==='confirm' && (!ready||dirty||$('text').value.trim()||sceneState!==JSON.stringify(pose))) return;
  if(action==='confirm') $('stage').scrollIntoView({block:'nearest'});
  if(action==='ask' && dirty){await send('scene');if(dirty||closed)return;}
  busy=true;lock();
  if(action==='reset'||action==='scene'){
    show('clock','00.00 s');show('height','');progress(-1);
    if(action==='reset'||dirty){observe(null);preview({});show('sensorTitle','双深度观测');}
  }
  if(action!=='scene'||dirty){
    show('metrics','');show('badge','处理中');
    const wait=action==='ask'?'双深度观测与抓法预演'+(ai()?' · 等待 Astra':''):action==='confirm'?'执行前重新观察':action==='cancel'?'取消中':'正在更新场景';
    notice(wait,'请稍候…');show('phase',wait);
  }
  try{
    const response=await fetch('/action',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({action,text,token,scene:pose,astra:ai(),held_check:heldCheck(),view,speed:+$('speed').value})});
    if(!response.ok) throw new Error(response.status===409?'另一个页面正在操作仿真。':'本地服务拒绝了请求。');
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buf='',done=false,finished=false;
    while(!done){
      const part=await reader.read();
      done=part.done;buf+=part.value||'';
      const lines=buf.split('\n');buf=lines.pop();
      for(const line of lines){
        const event=JSON.parse(line);
        update(event,action,text);
        if(event.token)finished=true;
      }
    }
    if(!finished) throw new Error('未收到最终结果，请重置后核对。');
    sceneState=JSON.stringify(pose);
    all('[data-yaw]').forEach(btn=>btn.classList.toggle('active',+btn.dataset.yaw===pose.yaw));
  }catch(e){
    closed=true;ready=false;show('phase','已中断');show('badge','请重置');
    notice('未确认完成',e.message,true);
  }finally{busy=false;lock();}
}
function reset(){
  for(const [k,v] of Object.entries(initial))change(k,v);
  $('missing').checked=false;things=[];drawThings();
  $('history').replaceChildren();lastPrompt=null;ready=false;closed=false;holding=false;
  $('last').hidden=true;
  $('text').placeholder='例如，把桌上的杯子放到托盘里。';
  examples();send('reset');
}
async function init(){
  busy=true;lock();
  const config=await (await fetch('/config')).json();
  if(!config.build){notice('服务版本过旧','请重新运行 start-demo.cmd 打开新版操作台。',true);return;}
  setup(config.fields);limits=config.things;
  $('addBox').onclick=()=>add('box');
  $('addCan').onclick=()=>add('can');
  if(!config.astra){$('mode').value='local';$('mode').options[0].disabled=true;}
  $('command').onsubmit=e=>{e.preventDefault();send('ask');};
  $('text').oninput=lock;
  $('text').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();send('ask');}};
  $('mode').onchange=reset;
  $('check').onchange=reset;
  $('reset').onclick=reset;
  $('missing').onchange=()=>{dirty=true;send('scene');};
  $('flip').onclick=()=>{change('trayY',-$('trayY').valueAsNumber);$('missing').checked=false;send('scene');};
  $('confirm').onclick=()=>send('confirm');
  $('cancel').onclick=()=>send('cancel');
  all('[data-yaw]').forEach(btn=>btn.onclick=()=>{change('yaw',btn.dataset.yaw);send('scene');});
  all('[data-view]').forEach(btn=>btn.onclick=()=>{
    view=btn.dataset.view;
    all('[data-view]').forEach(b=>b.setAttribute('aria-pressed',b===btn));
    send('scene');
  });
  busy=false;reset();
}
init().catch(e=>notice('本地服务未就绪',e.message,true));
