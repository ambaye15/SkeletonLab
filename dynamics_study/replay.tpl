<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Skeleton Lab · Motion replay</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f1;color:#112f3a;font-family:system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}header{background:#0f303c;color:white}main,.head{width:min(1150px,95%);margin:auto}.head{display:flex;align-items:center;justify-content:space-between;padding:19px 0}.brand{font-size:20px;letter-spacing:-.6px;font-weight:660;display:flex;align-items:center;gap:9px}.tag,label,.cap{font-size:11px;letter-spacing:1.35px;font-weight:700;text-transform:uppercase}.tag{color:#86ebce}h1{font-weight:640;letter-spacing:-1.3px;font-size:clamp(27px,3.25vw,40px);line-height:1.09;margin:28px 0 9px}p{margin:7px 0;line-height:1.55;color:#4c6266;font-size:14px}.controls,.body,.pair,.stats,.tools,.keys,.track{display:grid;gap:14px}.controls{grid-template-columns:1fr 1.25fr 1fr;margin:22px 0 15px}label,.cap{color:#45716f}.body{grid-template-columns:45fr 55fr}.pair{grid-template-columns:1fr 1fr;gap:9px}.stats{grid-template-columns:repeat(4,1fr);gap:8px;margin-top:8px}.panel{background:white;border:1px solid #d7e2df;border-radius:14px;padding:16px;min-width:0}.tools,.keys,.track{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap}select,button{background:white;border:1px solid #bccdca;color:#112f3a;border-radius:8px;font:550 14px system-ui;padding:10px 12px;cursor:pointer}select{width:100%;margin-top:7px}button:hover{border-color:#008373}button:focus-visible,select:focus-visible{outline:3px solid #ffab6d}canvas{width:100%;display:block;border-radius:7px;margin-top:8px}canvas:not(#plot){aspect-ratio:1/1}#plot{height:222px;cursor:crosshair}#play{background:#067667;color:white;border:0;min-width:72px}#slide{flex:1;min-width:50px;accent-color:#067667}input{accent-color:#067667}#clock{font-size:13px}.track{margin:14px 0}.tools label,.keys,.legend{font-size:12px;text-transform:none;letter-spacing:0;color:#435e67}.keys{gap:5px}.keys b:before{content:'';display:inline-block;width:16px;height:3px;background:currentColor;vertical-align:middle;margin-right:6px}.stats>div{border-top:1px solid #d9e6e1;padding:9px 0 2px;color:#516672;font-size:11px}.stats strong{display:block;color:#122e3a;font-size:clamp(15px,1.75vw,22px);font-weight:650;margin-top:4px}.message{margin:15px 0;background:#def1e9;border-left:4px solid #087b6b;padding:13px 17px;font-size:14px;line-height:1.5}.warn{background:#ffeedb;border-color:#ba5528}.bar{display:flex;align-items:center;justify-content:space-between;gap:12px}h2{font-size:18px;letter-spacing:-.4px;margin:0}table{border-collapse:collapse;width:100%;font-size:13px;text-align:right}td,th{padding:11px 7px;border-bottom:1px solid #e2e9e7;white-space:nowrap}tr>*:first-child{text-align:left}th{font-size:11px;color:#546d71}.picked{background:#e6f7f0;color:#006959;font-weight:650}.scroll{overflow-x:auto;margin-top:8px}details{padding:14px 4px;margin:6px 0 24px;font-size:14px}summary{font-weight:650;cursor:pointer}#settings{margin-top:13px;font-size:12px}.stamp{color:#497466;font-size:12px}#desc{max-width:875px}.number{font:600 13px monospace}#trial,#condition,#model{font-weight:550}
@media(max-width:850px){.body{grid-template-columns:1fr}.pair canvas{max-height:290px;object-fit:contain}.controls{gap:8px}.head{padding:12px 0}#plot{height:210px}.stats strong{font-size:19px}}
@media(max-width:570px){.tag{font-size:9px}.brand{font-size:17px}.controls{grid-template-columns:1fr 1fr;margin-top:15px}.controls label:nth-child(2){grid-row:2;grid-column:1/3}.head,main{width:93%}.panel{padding:12px}select{font-size:13px;padding:9px 5px}.tools{gap:5px}.stats strong{font-size:16px}h1{margin-top:18px}.keys b{font-size:11px}p,.message{font-size:13px}.bar button{font-size:12px;padding:8px}.stats>div{font-size:10px}.track{gap:8px}.cap{font-size:10px}h2{font-size:16px}}
</style><body>
<header><div class="head"><div class="brand"><svg width="30" height="29" viewBox="0 0 30 29"><path d="M1 16H6L10 4L16 25L20 9L24 16H29" fill="none" stroke="#76edc2" stroke-width="2.6" stroke-linejoin="round"/></svg>Skeleton Lab</div><div class="tag">Measurement study &nbsp; / &nbsp; 02</div></div></header>
<main><h1>How much motion survives the camera?</h1>
<p id="desc">Replay one fixed simulation through five recording conditions. Compare the estimated speed with the motion of visible surfaces in the clean view. All clips and measurements are stored locally.</p>
<section class="controls">
<label>Movement<select id="trial"></select></label>
<label>Recording condition<select id="condition"><option value="clean">Clean reference</option><option value="sensor">Sensor noise + compression</option><option value="moving" selected>Camera motion + mask error</option><option value="unseen">Blur + shadow + occlusion</option><option value="compound">Combined stress</option></select></label>
<label>Estimator<select id="model"><option value="switch">Adaptive selection</option><option value="joint">Joint objective</option><option value="broad">Expanded training</option><option value="accuracy">Accuracy only</option><option value="no_loop">Joint without H₁</option><option value="raw">Prepared DIS</option></select></label>
</section>
<div class="body"><section class="panel"><div class="pair"><div><div class="cap">Clean simulation</div><canvas id="left" width="480" height="480" aria-label="Simulation and reference flow"></canvas></div><div><div class="cap">Observed video</div><canvas id="right" width="480" height="480" aria-label="Perturbed video and observed mask"></canvas></div></div>
<div class="track"><button id="play">Play</button><input id="slide" type="range" aria-label="Frame pair" min="0" max="58" value="21"><span id="clock" class="number"></span></div>
<div class="tools"><label><input type="checkbox" id="arrows" checked> Reference flow × 3</label><label><input type="checkbox" id="contour" checked> Mask outline</label><button id="step">Step →</button></div>
<p id="settings"></p></section>
<section class="panel"><div class="bar"><h2>Intensity over time</h2><span class="stamp">visible heights / s</span></div><canvas id="plot" aria-label="Reference intensity versus two estimates"></canvas><div class="keys"><b id="truth" style="color:#112f3a">Reference</b><b id="dis" style="color:#b76830">DIS</b><b id="est" style="color:#00836b">Selected</b></div>
<div class="stats"><div>Mean abs. error<strong id="err"></strong></div><div>Trace correlation<strong id="cor"></strong></div><div>Signal gain<strong id="gain"></strong></div><div>H₁ error<strong id="loop"></strong></div></div></section></div>
<div class="message" id="status" role="status"></div>
<section class="panel"><div class="bar"><h2 id="group">All 72 confirmation motions</h2><button id="export">Save trace CSV</button></div>
<p>Each row averages all 72 movements under the selected condition. The replay menu contains the first nine motions, three per task.</p>
<div class="scroll"><table><thead><tr><th>Estimator</th><th>Mean abs. error ↓</th><th>SD error ↓</th><th>Correlation ↑</th><th>Signal gain ≈ 1</th><th>H₁ error ↓</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<details><summary>Reading the experiment</summary>
<p>Each 5-second clip has 60 images at 12 Hz and 59 displacement intervals. The graph shows the 75th percentile of visible speed divided by source mask height. Arrows show the actual displacement of sampled surfaces in the clean view, magnified three times. The outline is the mask supplied to the estimator.</p>
<p>Signal gain is the least-squares slope of the estimated trace against the reference with a free intercept. A low gain signals attenuation. A gain near one can coexist with substantial error. SD error is the absolute difference in temporal standard deviation. H₁ error compares the longest persistent loop in six-sample delay windows of the speed trace.</p>
<p>The adaptive rule selects expanded training when the fraction of unusually large standardized inputs exceeds the original validation maximum. These are offline measurements of simulated projections. The rule cannot certify human movement, anatomical speed or recovered motion behind an occluder. For real recordings keep the original trace and verify timing against a separate instrument.</p></details></main>
<script>
const clips=DATA_HERE,stats=STATS_HERE, $=id=>document.getElementById(id), names={flap:'Flapping',rock:'Rocking',both:'Combined'};
let at=21,ref,obs,met,images=[],playing=false,timer,epoch=0;
clips.forEach((d,i)=>$('trial').add(new Option(names[d.task]+' · '+d.id,i)));
function refresh(){
 const id=++epoch;ref=clips[+$('trial').value];const q=$('condition').value,k=$('model').value;obs=ref.views[q];met=obs.models[k];
 const warn=obs.warn;
 $('settings').textContent='Seed '+(5000+ref.id)+'   ·   '+ref.style+'   ·   view '+ref.yaw+'°   ·   12 Hz';
 $('status').className='message'+(warn?' warn':'');
 $('status').textContent=(warn?'Outside the initial training range. ':'Within the initial validation threshold. ')+obs.share.toFixed(2)+'% of feature values exceed five training standard deviations. '+(k==='switch'?'Adaptive selection uses '+(warn?'expanded training.':'the joint model.'):'')+(obs.missing?' Interpolated intervals with too little mask support — '+obs.missing+'.':'');
 $('err').textContent=met.mae.toFixed(4);$('cor').textContent=met.correlation.toFixed(3);$('gain').textContent=met.gain.toFixed(3);$('loop').textContent=met.h1_error.toFixed(4);
 $('rows').innerHTML=[...$('model').options].map(o=>{let r=stats.find(s=>s.views===q&&s.method===o.value);return '<tr class="'+(o.value===k?'picked':'')+'"><td>'+o.text+'</td>'+['mae','sd_error','correlation','gain','h1_error'].map(m=>'<td>'+r[m].toFixed(4)+'</td>').join('')+'</tr>'}).join('');
 images=[ref.views.clean,obs].map(d=>{const img=new Image;img.onload=()=>{if(id===epoch)paint()};img.src='data:image/webp;base64,'+d.img;return img});paint()
}
function frame(node,n){
 let c=$(node),ctx=c.getContext('2d'),img=images[n];ctx.setTransform(3,0,0,3,0,0);ctx.clearRect(0,0,160,160);
 if(!img.complete||!img.naturalWidth)return;ctx.drawImage(img,(at%10)*160,Math.floor(at/10)*160,160,160,0,0,160,160);
 if(n===1&&$('contour').checked){ctx.strokeStyle='#94ffdd';ctx.lineWidth=.65;for(let path of obs.mask[at]){ctx.beginPath();path.forEach(([x,y])=>ctx.lineTo(x+.5,y+.5));ctx.closePath();ctx.stroke()}}
 if(n===0&&$('arrows').checked){ctx.strokeStyle='#7dffce';ctx.lineWidth=.7;ctx.fillStyle='#ffffff';for(let [x,y,u,v] of ref.vectors[at]){let a=.03*u,b=.03*v,t=Math.atan2(b,a);if(Math.hypot(a,b)<.5)continue;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+a,y+b);if(Math.hypot(a,b)>2){for(let s of [-.52,.52]){ctx.moveTo(x+a,y+b);ctx.lineTo(x+a-1.9*Math.cos(t+s),y+b-1.9*Math.sin(t+s))}}ctx.stroke();ctx.fillRect(x-.4,y-.4,.8,.8)}}
}
function paint(){
 if(!ref)return;frame('left',0);frame('right',1);$('slide').value=at;$('clock').textContent=(at/12).toFixed(2)+' s';
 const c=$('plot'),ctx=c.getContext('2d'),w=c.clientWidth,h=c.clientHeight;c.width=2*w;c.height=2*h;ctx.scale(2,2);
 const data=[ref.ref,obs.models.raw.line,met.line],colors=['#112f3a','#b76830','#00836b'];let peak=Math.max(...data.flat());let top=Math.ceil(peak*20)/20;
 const X=i=>39+(w-51)*i/58,Y=y=>h-26-(h-42)*y/top;
 ctx.font='11px system-ui';ctx.fillStyle='#607881';ctx.textAlign='right';
 for(let j=0;j<=4;j++){let y=Y(j*top/4);ctx.fillText((j*top/4).toFixed(2),33,y+4);ctx.strokeStyle='#e4eae7';ctx.beginPath();ctx.moveTo(39,y);ctx.lineTo(w-12,y);ctx.stroke()}
 ctx.textAlign='center';for(let j=0;j<=4;j++)ctx.fillText(j+' s',X(12*j),h-5);
 ctx.strokeStyle='#829598';ctx.beginPath();ctx.moveTo(X(at),10);ctx.lineTo(X(at),Y(0));ctx.stroke();
 for(let i of [1,0,2]){let s=data[i];ctx.beginPath();ctx.lineJoin='round';ctx.strokeStyle=colors[i];ctx.lineWidth=i===1?1.5:2.1;ctx.setLineDash(i===1?[4,3]:[]);s.forEach((v,j)=>ctx.lineTo(X(j),Y(v)));ctx.stroke();ctx.setLineDash([]);ctx.fillStyle=colors[i];ctx.beginPath();ctx.arc(X(at),Y(s[at]),3.5,0,7);ctx.fill();$(['truth','dis','est'][i]).textContent=['Reference','DIS','Selected'][i]+' '+s[at].toFixed(3)}
}
for(const k of ['model','condition','trial'])$(k).onchange=refresh;
for(const k of ['arrows','contour'])$(k).onchange=paint;
$('slide').oninput=e=>{at=+e.target.value;paint()};$('step').onclick=()=>{at=(at+1)%59;paint()};
$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'Pause':'Play';if(playing)timer=setInterval($('step').onclick,1000/12);else clearInterval(timer)};
$('plot').onclick=e=>{at=Math.min(58,Math.max(0,Math.round((e.offsetX-39)*58/($('plot').clientWidth-51))));paint()};
$('export').onclick=()=>{let keys=Object.keys(obs.models),csv=['seconds,reference,'+keys.join(','),...ref.ref.map((z,i)=>[(i/12).toFixed(6),z,...keys.map(k=>obs.models[k].line[i])].join(','))].join('\n');
let link=document.createElement('a');link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));link.download='motion_'+ref.id+'_'+$('condition').value+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),5000)};
window.onresize=paint;refresh()
</script></body></html>
