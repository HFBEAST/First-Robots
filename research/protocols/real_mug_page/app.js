'use strict';
const $ = id => document.getElementById(id);
const show = (id, text) => $(id).textContent = text;
const phases = {settle:['准备',-1],come:['伸过去',0],shove:['贴着桌面推开它',3],go:['收回来',5],down:['下探',0],meet:['轻轻靠上杯子',0],close:['夹紧',1],yield:['卸掉侧向的劲',1],lift:['抬升',2],weigh:['停一下，掂一掂有多重',2],'back down':['放回桌上',2],carry:['端平搬过去',3],
  draw:['杯底贴着桌面移动',3],haul:['勾着把手，贴着桌面拖近',3],lower:['放下',4],'slowly down':['慢慢放下',4],rest:['等桌面托住',4],loosen:['慢慢松开',4],open:['张开',4],aside:['让开',5],away:['退开',5],look:['检查站稳没有',5]};
const cups = {small:'78 毫米的杯子',steel:'95 毫米的大钢杯'};
let token, busy = false, ready = false, canFollow = false, current;

function lock() {
  document.querySelectorAll('button,select,input').forEach(el => el.disabled = busy);
  $('confirm').disabled = busy || !ready;
  $('follow').hidden = $('followNote').hidden = !canFollow;
}
function mood(id, text, kind = '') {
  show(id, text);
  $(id).className = 'big ' + kind;
}
function picture(id, data) {
  $(id).src = 'data:image/jpeg;base64,' + data;
  $(id + 'Empty').hidden = true;
}
function clear(id) {
  $(id).removeAttribute('src');
  $(id + 'Empty').hidden = false;
}
function progress(i) {
  document.querySelectorAll('#timeline span').forEach((el, n) => el.className = n < i ? 'past' : n === i ? 'now' : '');
}
function list(rows) {
  $('photos').replaceChildren();
  if (!rows.length) show('photos', '还没有照片');
  for (const p of rows) {
    const el = document.createElement('button');
    el.textContent = p.at + '　' + p.name;
    el.setAttribute('aria-pressed', p.name === current);
    el.disabled = busy;
    el.onclick = () => send('look', {photo: p.name});
    $('photos').append(el);
  }
}
function start(action) {
  if (action === 'sign_in') return show('model', '正在看登录还有没有效');
  $('signIn').hidden = true;
  ready = canFollow = false;
  mood('result', '—'); show('facts', ''); show('reason', ''); show('phase', ''); progress(-1);
  if (action === 'confirm') return mood('result', '正在搬');
  mood('verdict', '—'); show('message', '');
  if (action === 'follow' || action === 'say') return;
  clear('photo'); clear('simulation'); show('photoNote', '');
  $('sentBox').hidden = true; $('sent').removeAttribute('src'); show('model', '');
  mood('cup', '—'); for (const id of ['ahead', 'left', 'handle']) show(id, '—');
  show('photoEmpty', action === 'look' ? '正在认杯子，约 8 秒' : '正在拍，请把手拿开');
}
function update(e, action) {
  if (e.status === 'error') throw new Error(e.message.replace(' 会话中断，请重置后重试。', ''));
  if (e.token) token = e.token;
  if (e.photo) picture('photo', e.photo);
  if (e.simulation) picture('simulation', e.simulation);
  if (e.photos) { current = e.photo_name; list(e.photos); show('photoEmpty', '正在认杯子，约 8 秒'); }
  if (e.seen) { mood('cup', cups[e.seen.cup] || '没有认出杯子', e.seen.cup ? 'good' : 'wait'); show('photoNote', '用了 ' + e.seen.seconds + ' 秒'); }
  if (e.ahead_mm !== undefined) {
    show('ahead', (e.ahead_mm / 10).toFixed(1) + ' 厘米');
    show('side', e.left_mm < 0 ? '偏右' : '偏左'); show('left', Math.abs(e.left_mm / 10).toFixed(1) + ' 厘米');
    show('handle', e.handle_deg + '°');
  }
  if (e.sent) { $('sentBox').hidden = false; $('sent').src = 'data:image/jpeg;base64,' + e.sent; show('model', '大模型正在看这张图'); mood('verdict', '大模型正在看'); }
  if (e.model) show('model', e.model);
  if (e.heard !== undefined) show('heard', e.heard);
  if (e.reason) show('reason', e.reason);
  if (e.signed_out !== undefined) $('signIn').hidden = !e.signed_out;
  if (e.signed_in) { $('signIn').hidden = true; show('model', '登录好了。再点一下这张照片，就会用上大模型。'); }
  if (e.step === 'judge') mood('verdict', '正在试各种抓法');
  if (e.step === 'move') {
    const [title, i] = phases[e.phase] || ['', -1];
    show('phase', ({pull:'先拉近：', haul:'先勾着把手拖近：', push:'先推杯身，让把手转过来：', shove:'先把挡路的东西推开：'}[e.part] || '') + title + '　' + e.seconds.toFixed(1) + ' 秒'); progress(i);
  }
  if (e.step === 'again') { mood('result', e.missed ? '夹空了，退开重新看' : e.blocked ? '还没到位就碰到了，轻轻停住，退回去重新看' : e.slipped ? '掂着不对，像是勾住了把手，放回去重新看' : e.askew ? '提起来看了一眼，歪了约 ' + e.askew + '°，放回去重来' : e.behind ? '拖了一点就看，杯子没跟着走，松手重来' : e.heavy ? '太重，这么远端不过去，先放回，准备拖近' : e.shoved ? '推开了，重新看一眼' : e.moved ? '推好了，重新看一眼' : e.hauled ? '拖近了，重新看一眼' : '重新看一眼，再选抓法'); progress(-1); }
  if (e.status === 'refused') { mood('verdict', '不动手', 'wait'); show('message', e.message); }
  if (e.status === 'empty') { mood('verdict', '空桌面可以用', 'good'); show('message', e.message); }
  const can = {take:'能做', pull:'能做，要先拉近', haul:'能做，要先拖近', push:'能做，要先把杯子推转过来', shove:'能做，要先推开挡路的东西'}[e.status];
  if (can) { ready = true; mood('verdict', can, 'good'); show('message', e.message); }
  if (e.status === 'change') { canFollow = e.can_follow; mood('verdict', '要请你帮忙：' + e.why, 'wait'); show('message', e.message); if (action === 'confirm') { mood('result', '停下了，要请你帮忙', 'wait'); show('phase', ''); progress(-1); } }
  if (e.status === 'completed' || e.status === 'failed' || e.status === 'put_back') {
    const good = e.status === 'completed';
    mood('result', good ? '做好了' : e.status === 'put_back' ? '太重，放回去了' : '没有做好', good ? 'good' : 'wait');
    let facts = e.message + ' 开始时杯子故意放偏了 ' + e.put_off_mm + ' 毫米、' + e.put_off_deg + '°。';
    if (e.off_mm !== undefined) facts += '落点差 ' + e.off_mm + ' 毫米，最大磕碰 ' + e.peak_n + ' 牛。' + (e.room_mm ? '水离杯口 ' + e.room_mm + ' 毫米，最多晃高 ' + e.rise_mm + ' 毫米。' : '杯子里其实没有水。') + '杯子最多歪 ' + e.tilt + '°，落地 ' + Math.round(e.touch_mm_s) + ' 毫米/秒，手指' + (e.inside ? '伸进了杯口。' : '没有进杯口。');
    show('facts', facts); show('phase', ''); if (good) progress(6);
  }
}
async function send(action, extra = {}) {
  if (busy) return;
  busy = true; start(action); lock();
  try {
    const response = await fetch('/action', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action, token, speed: +$('speed').value, say: $('say').value, inside: $('inside').value, model: $('useModel').checked, ...extra})});
    if (!response.ok) throw new Error(response.status === 409 ? '另一个页面正在操作。' : '本地服务拒绝了请求。');
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buf = '', done = false;
    while (!done) {
      const part = await reader.read();
      done = part.done; buf += part.value || '';
      const lines = buf.split('\n'); buf = lines.pop();
      for (const line of lines) update(JSON.parse(line), action);
    }
  } catch (error) {
    ready = canFollow = false;
    mood(action === 'confirm' ? 'result' : 'verdict', '出错了', 'wait');
    show(action === 'confirm' ? 'facts' : 'message', error.message);
  } finally {
    busy = false; lock();
  }
}
$('tell').onclick = () => send('say');
$('say').onkeydown = e => { if (e.key === 'Enter' && !e.isComposing) send('say'); };
$('shoot').onclick = () => send('shoot');
$('empty').onclick = () => send('empty');
$('follow').onclick = () => send('follow');
$('signIn').onclick = () => send('sign_in');
$('confirm').onclick = () => send('confirm');
progress(-1); lock();
fetch('/photos').then(r => r.json()).then(list).catch(() => mood('verdict', '本地服务未就绪', 'wait'));
