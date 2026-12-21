'use strict';
const el = id => document.getElementById(id);
const study = window.study;
const number = x => (Math.round(x*100 + 1e-8)/100).toFixed(2);
const signed = x => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x);
const mean = array => array.reduce((a,b) => a+b, 0)/array.length;

function controls(id, update) {
  const buttons = [...el(id).querySelectorAll('button')];
  buttons.forEach((button,i) => button.addEventListener('click', () => {
    buttons.forEach(other => other.setAttribute('aria-pressed', String(other === button)));
    update(i);
  }));
  update(buttons.findIndex(b => b.getAttribute('aria-pressed') === 'true'));
}

for (const [group, key] of [['gold','before'],['green','after']]) {
  document.querySelectorAll('.'+group+' path').forEach(p => p.setAttribute('d',window.poseOutline[key]));
}

for (const id of ['pose','market']) {
  const control = el(id).querySelector('input');
  function update() {
    el(id).style.setProperty('--pos',control.value+'%');
    control.setAttribute('aria-valuetext',control.value+'% baseline, '+(100-control.value)+'% calibrated');
  }
  control.addEventListener('input',update);
  update();
}

controls('view', i => {
  el('cad0').src = 'assets/nominal'+i+'.png';
  el('cad1').src = 'assets/calibrated'+i+'.png';
});

function thickness() {
  const mm = Number(el('scale').value);
  const width = mm*2.2, rear = 157+width;
  el('thickLabel').textContent = mm+' mm';
  el('centerError').textContent = signed((mm-100)/2)+' mm';
  el('rearError').textContent = signed(mm-100)+' mm';
  el('thickness').setAttribute('width',width);
  el('center').setAttribute('cx',157+width/2);
  el('deltaLine').setAttribute('d','M377 207v14m0 -7H'+rear+'m0 -7v14');
  el('deltaLabel').setAttribute('x',(377+rear)/2);
  el('deltaLabel').textContent = signed(mm-100)+' mm';
}
el('scale').addEventListener('input', thickness);
el('reset').addEventListener('click', () => { el('scale').value = 120; thickness(); });
thickness();

const benchmarkNames = [...new Set(study.bop.map(r => r.dataset))];
controls('condition', index => {
  const select = [[0.85,1.15],[0.85],[1],[1.15]][index];
  const pairs = study.bop.filter(r => select.includes(r.q));
  const head = '<div class="row key"><span>Dataset</span><div class="axis">'+
    [0,25,50,75,100].map(n => '<span>'+n+'</span>').join('')+'</div>'+
    '<span class="label before"><i></i>WAPR</span><span class="label after"><i></i>+ Ours</span><span>Δ (pp)</span></div>';
  el('bars').innerHTML = head + [...benchmarkNames,'Mean'].map(name => {
    const all = name === 'Mean';
    const rows = all ? pairs : pairs.filter(r => r.dataset === name);
    const paper = study.means.find(row => row.dataset === name);
    const a = index === 0 ? Number(paper.WAPR) : mean(rows.map(r => r.WAPR));
    const b = index === 0 ? Number(paper.Proposed) : mean(rows.map(r => r.Proposed));
    const diff = Number(number(b)) - Number(number(a));
    const style = '--lo:'+Math.min(a,b)+'%;--diff:'+Math.abs(diff)+'%;--b0:'+a+'%;--b1:'+b+'%';
    return '<div class="row'+(all ? ' avg' : '')+'"><span>'+name+'</span>'+
      '<div class="plot" aria-hidden="true" style="'+style+'"><span class="point before"></span><span class="point after"></span></div>'+
      '<span>'+number(a)+'</span><span>'+number(b)+'</span><span class="'+(diff>0?'gain':'loss')+'">'+
      (diff>0?'+':diff<0?'−':'')+number(Math.abs(diff))+'</span></div>';
  }).join('');
  el('chartNote').textContent = ['The paper reports the mean over 0.85× and 1.15×.',
    'Input dimensions are 15% smaller than the reference.',
    'The input model already has the reference dimensions.',
    'Input dimensions are 15% larger than the reference.'][index]+
    ' All conditions use ground-truth visible masks. Differences use the displayed recall values.';
});

const views = [
  ['Beverages · I','0.2394','0.8298','36.30','4.02'],
  ['Beverages · II','0.2467','0.8278','18.64','3.82'],
  ['Apples & peaches','0.2233','0.8625','15.84','2.24'],
  ['Oranges & avocados','0.2068','0.7473','13.45','2.33']
];
controls('scene', i => {
  const [title,a,b,d,e] = views[i];
  el('sceneBefore').src = 'assets/scene-'+i+'-before.png';
  el('sceneAfter').src = 'assets/scene-'+i+'-after.png';
  el('viewTitle').textContent = title;
  el('sceneVals').innerHTML = '<span>IoU &nbsp;'+a+' → '+b+'</span> <span>Depth residual &nbsp;'+d+' → '+e+' mm</span>';
});

function table(node,head,rows) {
  node.innerHTML = '<thead><tr>'+head.map(s => '<th scope="col">'+s+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(row => '<tr>'+row.map((v,i) => '<td'+(i===row.length-1?' class="best"':'')+'>'+v+'</td>').join('')+'</tr>').join('')+'</tbody>';
}
const names = {sam3d:'SAM 3D',mvsam3d:'MV-SAM3D',recgen_single:'RecGen',recgen_multi:'MV-RecGen'};
const models = [...new Set(study.meshes.map(x => x[0]))];
table(el('meshTable'),['Mesh generator','Input','WAPR AR (%)','+ Ours w/o joint (%)','+ Ours (%)'],models.map(k => {
  const score = method => number(study.meshes.find(row => row[0]===k && row[1]===method)[3]);
  return [names[k.replace(/_rgbd?$/,'')],k.endsWith('d')?'RGB-D':'RGB',score('native'),score('no_joint'),score('ours')];
}));
table(el('tasks'),['Workcell','Scheduled','WAPR','Uniform scale + WAPR','+ Ours'],study.sim.map(r => [r.workcell,r.scheduled_per_method,r.WAPR,r.Scalar_WAPR,r.Ours]));
const pinTable = document.createElement('table');
el('pins').appendChild(pinTable);
const sizes = [...new Set(study.pins.map(r => r.scale_percent))];
table(pinTable,['Size','WAPR','WAPR + Ours'],[...sizes,'Total'].map(size => {
  const scores = ['WAPR','WAPR+Ours'].map(method => {
    const runs = study.pins.filter(row => row.method===method && (size==='Total'||size===row.scale_percent));
    const sum = key => runs.reduce((s,r) => s+Number(r[key]),0);
    return sum('seated')+' / '+sum('trials');
  });
  return [size==='Total'?size:size+'%',...scores];
}));

document.querySelectorAll('[data-at]').forEach(b => b.addEventListener('click', () => {
  const movie = el('film');
  movie.currentTime = Number(b.dataset.at);
  movie.play().catch(() => movie.focus());
}));
el('copy').addEventListener('click',async e => {
  const b = e.currentTarget;
  const code = document.querySelector('.codebox code');
  try {
    await navigator.clipboard.writeText(code.textContent);
    b.textContent='Copied';
  } catch {
    const range=document.createRange();
    range.selectNodeContents(code);
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    b.textContent=document.execCommand('copy')?'Copied':'Select & copy';
  }
  setTimeout(() => b.textContent='Copy',1800);
});
