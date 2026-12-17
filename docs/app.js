'use strict';
(() => {
const $ = id => document.getElementById(id);
const all = query => [...document.querySelectorAll(query)];
const paths = {
  terminal:'M4 5l7 7-7 7m9-1h7',
  menu:'M3 6h18M3 12h18M3 18h18',
  close:'M5 5l14 14M5 19 19 5',
  activity:'M1 12h5l4-9 4 18 4-9h5',
  grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  flow:'M4 8h7l5-5m-4 0h4v4M4 13h16m-3-3 3 3-3 3M4 18h6l4 4m-4 0h4v-4',
  person:'M12 2a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5M3 8l9 2 9-2M12 10v5m-5 7 5-7 5 7',
  settings:'M3 5h5m4 0h9M3 12h11m4 0h3M3 19h3m4 0h11M8 3h4v4H8zM14 10h4v4h-4zM6 17h4v4H6z',
  play:'M6 4l13 8-13 8Z', pause:'M6 4h4v16H6zM14 4h4v16h-4z',
  prev:'M18 5 8 12l10 7zM5 5v14', next:'M6 5l10 7-10 7zM19 5v14',
  download:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
  info:'M12 2a10 10 0 1 1 0 20 10 10 0 0 1 0-20M12 11v6m0-10v.35',
  search:'M10 3a7 7 0 1 1 0 14 7 7 0 1 1 0-14m5 12 6 6',
  book:'M12 6Q8 3 2 4v15q6-1 10 2 4-3 10-2V4q-6-1-10 2v15'
};
function icon(id) {
  const fill = ['play','pause','next','prev'].includes(id)?'currentColor':'none';
  return '<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" fill="'+fill+'" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="'+paths[id]+'"/></svg>';
}
all('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));
function menu(open) {
  $('menu').setAttribute('aria-expanded',String(open));
  $('nav').classList.toggle('open',open);
}
$('menu').onclick=()=>menu(!$('nav').classList.contains('open'));
document.addEventListener('click',e=>{if (!e.target.closest('#menu')) menu(false)});
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)});
const pressed=(id,on)=>$(id).setAttribute('aria-pressed',String(on));
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const square=x=>x*x;
const fmt=n=>n.toFixed(4);
const avg=a=>mean(a.filter(Number.isFinite));
const asset=path=>(window.SL_FILES||{})[path]||path;
const labels={flap:'Hand flapping',rock:'Seated rocking',both:'Flap + rock',wipe:'Counter wiping',walk:'Walking',quiet_stand:'Quiet standing'};
const viewNames={clean:'Clean',sensor:'Sensor noise',moving:'Camera motion',unseen:'Obstruction',compound:'Compound noise'};
const explain={clean:'The simulated camera and silhouette are unchanged.',sensor:'Flicker, sensor noise and JPEG compression affect the image.',moving:'Translation, rotation, zoom and small mask shifts perturb the camera view.',unseen:'Blur and a moving shadow accompany a temporary obstruction.',compound:'Camera motion, mask shifts, blur, shadow, noise and a slanted obstruction occur together.'};
function options(el,titles,keys,value) {
  el.replaceChildren(...keys.map(k=>new Option(titles[k],k)));
  el.value=keys.includes(value)?value:keys[0];
}
function csv(filename,headers,rows) {
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([[headers,...rows].map(row=>row.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
  link.download=filename;document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(link.href),5000);
}
function sheet(source) {
  const im=new Image();im.onload=()=>draw();im.onerror=()=>{$('loading').hidden=false;$('loading').textContent='A replay image could not load. Open the complete site folder or refresh the page.'};
  im.src=asset(source);
  return im;
}
function tile(id,im,n) {
  const c=$(id), ctx=c.getContext('2d');
  ctx.setTransform(c.width/160,0,0,c.height/160,0,0);
  ctx.clearRect(0,0,160,160);
  if(im?.naturalWidth)ctx.drawImage(im,(n%10)*160,Math.floor(n/10)*160,160,160,0,0,160,160);
  return ctx;
}
const colors=['#25293f','#6642f4','#e66c29'];
const series=['Reference','Adaptive','Prepared DIS'];
const state={kind:'intensity',frame:18,task:'both',view:'sensor',running:false,show:[true,true,true]};
let cleanImage,observedImage,trial,activeClip,filtered=[],visible=12;
const isFlow=()=>state.kind==='flow';
const getXY=(e,c)=> Math.max(0,Math.min(59,Math.round((e.clientX-c.getBoundingClientRect().left-48)/(c.clientWidth-65)*60)));
function chart(id,values,frame,visibleSeries=[true,true,true]) {
  const canvas=$(id), w=canvas.clientWidth,h=canvas.clientHeight;
  if(w<90||h<80)return;
  const scale=Math.min(window.devicePixelRatio||1,3);
  if(canvas.width!==Math.round(w*scale)||canvas.height!==Math.round(h*scale)){
    canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
  }
  const g=canvas.getContext('2d');
  g.setTransform(scale,0,0,scale,0,0);g.clearRect(0,0,w,h);
  const left=48,right=w-17,top=11,bottom=h-24;
  const x=i=>left+(right-left)*i/60;
  const high=Math.max(.00001,...values.filter((_,i)=>visibleSeries[i]).flat().filter(Number.isFinite));
  const exp=Math.pow(10,Math.floor(Math.log10(high/4)));
  const step=[1,1.5,2,2.5,3,4,5,6,8,10].map(m=>m*exp).find(z=>z>=high/4-1e-10);
  const y=v=>bottom-v/(step*4)*(bottom-top);
  g.font='12px Inter, sans-serif';g.textAlign='right';g.textBaseline='middle';g.lineWidth=1;
  for(let j=0;j<=4;j++) {
    const v=step*j;
    g.fillStyle='#5c6378';
    g.fillText(String(+v.toPrecision(3)),left-8,y(v),left-9);
    g.strokeStyle='#e6e8f0';
    g.beginPath();g.moveTo(left,y(v));g.lineTo(right,y(v));g.stroke();
  }
  g.textAlign='center';
  for(let i=0;i<=5;i++)g.fillText(i+' s',x(i*12),bottom+16);
  g.lineJoin='round';g.lineCap='round';
  for(const j of [2,0,1]) {
    if(!visibleSeries[j])continue;
    const s=values[j];g.strokeStyle=colors[j];g.lineWidth=j===1?2.6:1.9;
    g.setLineDash(j===0?[5,4]:[]);g.beginPath();let gap=true;
    s.forEach((v,i)=>{if(!Number.isFinite(v)){gap=true;return}
      if(gap)g.moveTo(x(i),y(v));else g.lineTo(x(i),y(v));gap=false;
    });
    g.stroke();
  }
  g.setLineDash([]);g.lineWidth=1.25;g.strokeStyle='#939ab1';
  g.beginPath();g.moveTo(x(frame),top);g.lineTo(x(frame),bottom);g.stroke();
  values.forEach((s,j)=>{
    if(!visibleSeries[j]||!Number.isFinite(s[frame]))return;
    g.beginPath();g.arc(x(frame),y(s[frame]),4,0,Math.PI*2);
    g.fillStyle=colors[j];g.fill();g.strokeStyle='white';g.lineWidth=1.6;g.stroke();
  });
}
function drawMask(ctx,paths) {
  ctx.beginPath();
  for(const path of paths){path.forEach(([x,y],i)=>i?ctx.lineTo(x+.5,y+.5):ctx.moveTo(x+.5,y+.5));ctx.closePath()}
  ctx.fillStyle='rgba(15,245,199,.18)';ctx.strokeStyle='#31ffd2';ctx.lineWidth=1;
  ctx.fill('evenodd');ctx.stroke();
}
function flowCanvas(i,n) {
  const g=tile('flow'+i,observedImage,n);
  if(!observedImage.naturalWidth)return;
  g.fillStyle='#090f28a1';g.fillRect(0,0,160,160);
  const k=2+2*i;const factor=$('gain').checked?4:1;
  g.strokeStyle=['#69ffdb','#ffab65','#d4afff'][i];g.fillStyle=g.strokeStyle;g.lineWidth=.69;
  g.beginPath();
  for(const v of trial.vectors[n]||[]) {
    const x=v[0]+.5,y=v[1]+.5,dx=v[k]*factor,dy=v[k+1]*factor;
    const length=Math.hypot(dx,dy);
    const a=x+dx,b=y+dy;
    if(length<.22){g.fillRect(x-.28,y-.28,.56,.56);continue}
    g.moveTo(x,y);g.lineTo(a,b);
    const size=Math.min(length*.4,2.5),u=size*dx/length,w=size*dy/length;
    if(length>1.2){g.moveTo(a-u+w*.55,b-w-u*.55);g.lineTo(a,b);g.lineTo(a-u-w*.55,b-w+u*.55)}
  }
  g.stroke();
}
function draw() {
  if(!trial)return;
  const n=state.frame;
  if(observedImage?.naturalWidth&&(isFlow()||cleanImage?.naturalWidth))$('loading').hidden=true;
  if(isFlow()) for(let i=0;i<3;i++)flowCanvas(i,n);
  else {
    tile('clean',cleanImage,n);
    const ctx=tile('observed',observedImage,n);
    if($('mask').checked)drawMask(ctx,trial.mask[n]);
    chart('plot',[trial.ref,trial.adaptive,trial.dis],n,state.show);
    const current=[trial.ref[n],trial.adaptive[n],trial.dis[n]];
    all('#legend button').forEach((b,j)=>{
      const s=Number.isFinite(current[j])?fmt(current[j]):'—';
      b.querySelector('span').textContent=s;
      b.title=series[j]+' at '+(n/12).toFixed(2)+' s · '+s;
    });
  }
  $('clock').textContent=(n/12).toFixed(2)+' / 5.00 s';
  $('time').value=n;
  $('time').style.setProperty('--pct',(100*n/59)+'%');
  $('time').setAttribute('aria-valuetext','Frame '+(n+1)+' of 60');
}
function refresh() {
  const {task,view}=state;
  const flow=isFlow();
  $('loading').textContent='Loading the simulated trial…';
  $('loading').hidden=false;
  trial=(flow?SL_DENSE:SL_TRIALS)[task][view];
  observedImage=sheet(trial.img);
  if(!flow)cleanImage=sheet(SL_TRIALS[task].clean.img);
  $('intensityPanel').hidden=flow;$('flowPanel').hidden=!flow;
  $('gainCtl').hidden=!flow;$('maskCtl').hidden=flow;
  pressed('intensityTab',!flow);pressed('flowTab',flow);
  $('save').title=flow?'Download sampled vectors as CSV':'Download intensity traces as CSV';
  if(flow) {
    $('flowScores').innerHTML='<span>Mean endpoint error</span><span>Stock DIS <b class="amber">'+fmt(trial.dis)+' px</b></span><span>Learned blend <b class="violet">'+fmt(trial.blend)+' px</b></span>';
    $('context').innerHTML='<strong>Dense flow.</strong> '+explain[view]+' Arrows sample the visible body every six pixels. Dots indicate little or no displacement.';
    $('extra').textContent='Error uses all eligible body pixels across 59 pairs. The scalar Adaptive estimator is a separate model.';
  } else {
    $('intScores').innerHTML='<span>Mean absolute error</span><span>Adaptive <b class="violet">'+fmt(trial.adaptiveMae)+'</b></span><span>Prepared DIS <b class="amber">'+fmt(trial.disMae)+'</b></span>';
    $('context').innerHTML='<strong>'+viewNames[view]+'.</strong> '+explain[view]+' The clean reference stays fixed.';
    $('extra').textContent=(trial.warn?'Input warning triggered. Adaptive selected the broader model.':'Adaptive selected the standard joint model.')+' Error uses all 59 frame pairs in this simulated clip.';
  }
  draw();
}
const remembered={flow:['flap','clean'],intensity:['both','sensor']};
function tab(kind) {
  const flow=kind==='flow';
  remembered[state.kind]=[state.task,state.view];
  if(kind!==state.kind)[state.task,state.view]=remembered[kind];
  state.kind=kind;
  options($('task'),labels,Object.keys(flow?SL_DENSE:SL_TRIALS),state.task);
  options($('view'),viewNames,flow?['clean','unseen']:Object.keys(viewNames),state.view);
  refresh();
}
series.forEach((s,j)=>{
  const b=document.createElement('button');b.style.setProperty('--line',colors[j]);if(!j)b.className='dashed';
  b.innerHTML=s+' <span></span>';b.setAttribute('aria-pressed','true');
  b.onclick=()=>{
    if(state.show[j]&&state.show.filter(Boolean).length===1)return;
    state.show[j]=!state.show[j];b.setAttribute('aria-pressed',String(state.show[j]));draw();
  };
  $('legend').append(b);
});
let timer=0;
function play(running) {
  clearInterval(timer);
  state.running=running;
  $('play').innerHTML=icon(running?'pause':'play');
  $('play').setAttribute('aria-label',running?'Pause demo':'Play demo');
  if(!running)return;
  $('film').pause();
  timer=setInterval(()=>{state.frame=(state.frame+1)%60;draw()},1000/12/Number($('speed').value));
}
function seek(frame){play(false);state.frame=frame;draw()}
$('run').onclick=()=>{seek(0);play(true)};
$('play').onclick=()=>play(!state.running);
$('speed').onchange=()=>play(state.running);
$('time').oninput=e=>seek(+e.target.value);
$('back').onclick=()=>seek((state.frame+59)%60);
$('forward').onclick=()=>seek((state.frame+1)%60);
$('mask').onchange=$('gain').onchange=draw;
$('plot').onclick=e=>seek(getXY(e,$('plot')));
$('task').onchange=e=>{state.task=e.target.value;refresh()};
$('view').onchange=e=>{state.view=e.target.value;refresh()};
$('flowTab').onclick=()=>tab('flow');
$('intensityTab').onclick=()=>tab('intensity');
$('save').onclick=()=>{
  const name=state.task+'_'+state.view;
  if(isFlow())csv(name+'_sampled_vectors.csv',['pair','time_s','x','y','reference_dx','reference_dy','stock_DIS_dx','stock_DIS_dy','blend_dx','blend_dy'],trial.vectors.flatMap((a,i)=>a.map(v=>[i,i/12,...v])));
  else csv(name+'_intensity.csv',['pair','time_s','reference','prepared_DIS','adaptive','model','warning'],trial.ref.map((v,i)=>[i,i/12,v,trial.dis[i],trial.adaptive[i],trial.model,trial.warn]));
};
$('demo').addEventListener('keydown',e=>{
  if(e.target.closest('input,select,summary,a,button'))return;
  if(e.key===' '){e.preventDefault();play(!state.running)}
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)play(false)});
new IntersectionObserver(entries=>{if(!entries[0].isIntersecting)play(false)}).observe($('demo'));
tab('intensity');

// One source of truth for the gallery, its synchronized region chart and CSV export.
const arranged=['wave','wipe','drink','flap','walk','rock','type','both','clap','squat','brush_teeth','rise_sit'];
const order=[...arranged,...SL_CATALOG.map(r=>r.id).filter(k=>!arranged.includes(k))];
const library=order.map(k=>SL_CATALOG.find(a=>a.id===k));
for(const family of [...new Set(library.map(a=>a.family))].sort())$('family').add(new Option(family,family));
function filter(reset=true) {
  if(reset)visible=12;
  const term=$('find').value.toLowerCase().trim(),family=$('family').value,posture=$('posture').value;
  filtered=library.filter(a=>(!family||a.family===family)&&(!posture||a.posture===posture)
    &&[a.title,a.family,a.description,a.id.replaceAll('_',' ')].join(' ').toLowerCase().includes(term));
  $('count').textContent=filtered.length?Math.min(filtered.length,visible)+' of '+filtered.length+' shown':'No matching activities';
  const tiles=filtered.slice(0,visible).map(a=>{
    const el=document.createElement('button');el.className='tile';
    const im=document.createElement('img');im.src=a.thumbnail;im.alt='';im.loading='lazy';im.width=200;
    const f=document.createElement('div');f.innerHTML='<i>'+icon('play')+'</i>';f.prepend(im);
    const label=document.createElement('strong');label.textContent=a.title;
    const family=document.createElement('span');family.textContent=a.family;
    el.append(f,label,family);el.onclick=()=>openClip(a);return el;
  });
  $('gallery').replaceChildren(...tiles);
  $('more').hidden=visible>=filtered.length;
  $('more').textContent='Show '+Math.min(12,Math.max(0,filtered.length-visible))+' more';
  $('reset').hidden=!(term||family||posture);
}
function clipChart(){
  if(!$('activity').open||!activeClip)return;
  const a=activeClip;
  const n=Math.min(59,Math.floor($('clip').currentTime*12+1e-5));
  chart('regional',[a.whole,a.hands,a.trunk],n);
}
let clipTimer=0;
function followClip(){
  clipChart();
  if(!$('clip').paused&&$('activity').open)clipTimer=requestAnimationFrame(followClip);
}
function openClip(a){
  play(false);$('film').pause();activeClip=a;
  $('clipTitle').textContent=a.title;
  $('clipFamily').textContent=a.family+' · '+({sit:'Seated',stand:'Standing',transfer:'Transfer'})[a.posture];
  $('clipDesc').textContent=a.description;
  $('clipNext').hidden=filtered.length<2;
  $('clipLegend').innerHTML=['Whole','Hands','Trunk'].map((k,j)=>'<span class="leg '+(j===0?'dashed':'')+'" style="--line:'+colors[j]+'">'+k+' '+fmt(avg([a.whole,a.hands,a.trunk][j]))+'</span>').join('');
  $('clipLegend').title='Clip averages over supported pairs';
  $('clipDownload').href=asset(a.video);$('clipDownload').download=a.id+'.mp4';
  if(!$('activity').open)$('activity').showModal();
  $('clip').poster=a.thumbnail;$('clip').src=asset(a.video);$('clip').setAttribute('aria-label',a.title+' simulated activity');
  $('clip').play().catch(()=>{});clipChart();
}
$('clip').onplay=()=>{cancelAnimationFrame(clipTimer);followClip()};
$('clip').onseeked=$('clip').ontimeupdate=clipChart;
$('regional').onclick=e=>{$('clip').pause();$('clip').currentTime=getXY(e,$('regional'))/12;clipChart()};
$('clipNext').onclick=()=>openClip(filtered[(filtered.indexOf(activeClip)+1)%filtered.length]);
$('clipCSV').onclick=()=>{
  const a=activeClip;
  csv(a.id+'_regions.csv',['pair','time_s','whole','hands','trunk'],a.whole.map((v,i)=>[i,i/12,v,a.hands[i],a.trunk[i]]));
};
$('close').onclick=()=>$('activity').close();
$('activity').onclose=()=>{$('clip').pause();cancelAnimationFrame(clipTimer)};
$('activity').onclick=e=>{
  const r=e.target.getBoundingClientRect();
  if(e.target===$('activity')&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom))e.target.close();
};
$('find').oninput=$('family').onchange=$('posture').onchange=()=>filter();
$('more').onclick=()=>{visible+=12;filter(false)};
$('reset').onclick=()=>{$('find').value=$('family').value=$('posture').value='';filter()};
filter();

// Synthetic benchmark comparisons. Every row uses the original full-precision MAEs.
let confirmation=false;
function compare(showConfirm=confirmation){
  confirmation=showConfirm;
  pressed('dailyButton',!confirmation);pressed('confirmButton',confirmation);
  $('panelControl').hidden=confirmation;
  const panel=confirmation?'confirmation':$('panelSel').value;
  const numbers=SL_METRICS[panel];
  const n=panel==='both'?112:(confirmation?72:56);
  $('benchIntro').textContent=confirmation?
    'The original confirmation study replayed 72 simulated movements across five views. Each task involved flapping, rocking or both.':
    (panel==='both'?'Two configurations of 56 everyday activities give 112 trials.':(panel==='A'?'Configuration A uses seed 42, right lead and a −28° view.':'Configuration B uses seed 71, left lead and a +35° view.'))+' The four reference patterns are excluded.';
  const largest=Math.max(...Object.values(numbers).flat());
  $('bars').innerHTML='<div class="barRow" role="row"><div role="columnheader">Condition</div><div role="columnheader">Prepared DIS</div><div role="columnheader">Adaptive</div></div>';
  for(const name of [...Object.keys(viewNames),'pooled']){
    const d=numbers[name];
    const row=document.createElement('div');row.className='barRow';row.setAttribute('role','row');
    row.innerHTML='<div role="rowheader">'+(viewNames[name]||'Average')+'</div>'+d.map((x,j)=>'<div role="cell" class="'+(j?'purple':'')+'"><i style="width:'+100*x/largest+'%"></i>'+(x<d[1-j]?'<strong>'+fmt(x)+'</strong>':fmt(x))+'</div>').join('');
    $('bars').append(row);
  }
  const [base,adapt]=numbers.pooled;
  $('benchFocus').textContent=(100*(base-adapt)/base).toFixed(1)+'% lower average error';
  const body={
    both:'Obstruction accounts for much of the reduction. Prepared DIS has lower average error on clean and moving-camera views.',
    A:'Adaptive helps most during obstruction. The average errors are very close under camera motion.',
    B:'The compound condition is a failure case. Adaptive has lower error on just 4 of 56 compound clips. Several settings change together between A and B.',
    confirmation:'Adaptive reduces mean error in all five conditions here. This study uses separate movements from the everyday evaluation.'
  };
  $('benchCopy').textContent='Adaptive versus prepared DIS across '+5*n+' paired observations. '+body[panel];
  $('tableDown').href=asset('assets/data/'+(confirmation?'confirm_summary':'by_view')+'.csv');
  $('tableDown').download=confirmation?'confirm_summary.csv':'by_view.csv';
}
$('panelSel').onchange=()=>compare();
$('dailyButton').onclick=()=>compare(false);$('confirmButton').onclick=()=>compare(true);compare();
options($('mathTask'),labels,Object.keys(labels),'both');
function partition(){
  const views=Object.values(SL_TRIALS[$('mathTask').value]),y=views[0].ref;
  const f=views.map(v=>v[$('mathModel').value]);
  const m=y.map((_,i)=>mean(f.map(line=>line[i])));
  const a=mean(m),b=mean(y),variance=mean(y.map(z=>square(z-b)));
  const g=variance?mean(y.map((z,i)=>(m[i]-a)*(z-b)))/variance:1;
  const values=[square(a-b),square(g-1)*variance,mean(m.map((z,i)=>square(z-a-g*(y[i]-b)))),mean(f.flatMap(line=>line.map((z,i)=>square(z-m[i]))))];
  const mse=mean(f.flatMap(line=>line.map((z,i)=>square(z-y[i]))));
  const names=['Offset','Gain error','Shared distortion','View disagreement'];
  $('partition').innerHTML=values.map((v,j)=>'<div class="part"><span>'+names[j]+'</span><b>'+(v*100/mse).toFixed(1)+'%</b><div><i style="width:'+v*100/mse+'%"></i></div></div>').join('')+'<span class="caption">Total mean squared error · '+mse.toPrecision(4)+' (body heights/s)²</span>';
}
$('mathTask').onchange=$('mathModel').onchange=partition;partition();
const films=[
  ['Everyday movement','Everyday_Movement',40,'Eight rendered activities, including drinking, typing and brushing teeth. The camera and lighting differ from the measurement images.'],
  ['Matched movements','Matched_Movements',20,'Counter wiping and flapping can have similar whole-body intensity. Watch both sets of hands at half speed.'],
  ['Mixed activities','Mixed_Activities',40,'Two continuous simulations with synchronized 3D wrist speeds. The cut at 17 seconds separates the standing and seated sessions.'],
  ['Noise test','Noise_Test',20,'Compare the clean reference, Adaptive and prepared DIS when the view is obstructed.'],
  ['Joint views','Joint_Views',30,'Watch front and side projections of the same simulated joints in real time and at half speed.'],
  ['Reference patterns','In_Motion',15,'Hand flapping, seated rocking and both together, each for five seconds.']
];
function chooseFilm(i,autoplay=true){
  const [name,path,,desc]=films[i];
  const source=asset('assets/videos/Skeleton_Lab_'+path+'.mp4');
  $('film').src=source;$('film').preload='metadata';
  $('film').setAttribute('aria-label',name);
  $('filmFile').href=source;$('filmFile').download='Skeleton_Lab_'+path+'.mp4';
  $('filmDesc').textContent=desc;all('#playlist button').forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
  if(autoplay)$('film').play().catch(()=>{});
}
films.forEach(([name,,seconds],i)=>{
  const button=document.createElement('button');button.innerHTML=icon('play')+name+'<span>'+seconds+' s</span>';button.onclick=()=>chooseFilm(i);$('playlist').append(button);
});
$('matchedLink').onclick=()=>chooseFilm(1);
$('film').onplay=()=>play(false);
chooseFilm(0,false);
all('pre').forEach(pre=>{
  const button=document.createElement('button');button.className='copy';button.textContent='Copy';pre.append(button);
  button.onclick=async()=>{
    try{await navigator.clipboard.writeText(pre.querySelector('code').innerText);button.textContent='Copied'}
    catch{
      const range=document.createRange();range.selectNodeContents(pre.querySelector('code'));
      const selection=window.getSelection();selection.removeAllRanges();selection.addRange(range);
      button.textContent='Selected';
    }
    setTimeout(()=>button.textContent='Copy',1800);
  };
});
// Surface the upstream repository on standard project.github.io pages without assuming an owner.
if(location.hostname.endsWith('.github.io')){
  const owner=location.hostname.split('.')[0];
  const repo=location.pathname.split('/').filter(Boolean)[0]||location.hostname;
  if(/^[a-zA-Z0-9_.-]+$/.test(repo)){
    $('gitLink').href='https://github.com/'+owner+'/'+(repo==='index.html'?location.hostname:repo);
    $('gitLink').hidden=false;
  }
}
const resize=()=>{draw();clipChart()};
window.addEventListener('resize',resize);document.fonts.ready.then(resize);
new ResizeObserver(resize).observe($('plot'));
if(location.hash==='#flow'){tab('flow');$('demo').scrollIntoView()}
})();
