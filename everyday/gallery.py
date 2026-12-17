"""Build one self-contained, offline HTML gallery from everyday movement trials.

Run  python -m everyday.gallery TRIAL_ROOT output.html  from the repository root.
Each passed trial needs metadata.json and an adjacent constant-frame-rate preview.mp4.
Failed trials without a preview are counted in the footer. Only viewer fields,
thumbnails and preview videos are embedded.
"""

import argparse
import base64
import json
from pathlib import Path

import cv2 as cv

_FIELDS = {
    "task": str,
    "title": str,
    "family": str,
    "description": str,
    "posture": str,
    "seed": int,
    "passed": bool,
    "side": str,
}


def _inspect(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    for name, kind in _FIELDS.items():
        if type(raw.get(name)) is not kind:
            raise ValueError(f"{path} needs {name!r} of type {kind.__name__}")
    if raw["posture"] not in ("sit", "stand", "transfer") or raw["side"] not in (
        "l",
        "r",
    ):
        raise ValueError(f"{path} needs posture sit/stand/transfer and side l/r")
    entry = {k: raw[k] for k in _FIELDS}
    video = path.with_name("preview.mp4")
    if not video.is_file():
        if not raw["passed"]:
            return None
        raise FileNotFoundError(video)
    cap = cv.VideoCapture(str(video))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not (0 < fps < 1000 and count > 0):
            raise ValueError(f"Cannot identify the frame rate or length of {video}")
        cap.set(cv.CAP_PROP_POS_FRAMES, min(count - 1, round(2.1 * fps)))
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot decode a thumbnail from {video}")
    finally:
        cap.release()
    h, w = frame.shape[:2]
    scale = min(1, 224 / max(h, w))
    small = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    ok, encoded = cv.imencode(".jpg", small, [cv.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError(f"Cannot encode the thumbnail for {video}")
    entry.update(fps=fps, count=count, thumb=base64.b64encode(encoded).decode("ascii"))
    return entry, video


def build(root, target):
    """Embed every trial, maintaining lexical folder order for curated sequences."""
    root, target = Path(root), Path(target)
    if target.suffix.lower() not in (".html", ".htm"):
        raise ValueError("Choose an HTML file for the gallery")
    paths = sorted(root.rglob("metadata.json"))
    if not paths:
        raise ValueError(f"No metadata.json files found below {root}")
    records = [entry for path in paths if (entry := _inspect(path)) is not None]
    if not records:
        raise ValueError(f"No playable trials below {root}")
    skipped = len(paths) - len(records)
    note = ""
    if skipped:
        noun = "trial" if skipped == 1 else "trials"
        note = f"Excluded {skipped} failed {noun} without video."
        print(note)
    data = json.dumps([r for r, _ in records], ensure_ascii=True, separators=(",", ":"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as html:
        html.write(_PAGE.replace("<!--omitted-->", note))
        html.write('<script type="application/json" id="trials">')
        html.write(data.replace("<", r"\u003c"))
        html.write("</script>\n")
        # Keep media out of the JSON. The browser decodes only the active video.
        for i, (_, video) in enumerate(records):
            html.write(f'<script type="application/octet-stream" id="video-{i}">')
            with video.open("rb") as stream:
                while chunk := stream.read(3 * 1024 * 256):
                    html.write(base64.b64encode(chunk).decode("ascii"))
            html.write("</script>\n")
        html.write(_PLAYER)
    return len(records)


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="dark">
<title>Everyday movement · Skeleton Lab</title>
<style>
:root{--bg:#081722;--panel:#102630;--line:#28424e;--mute:#b1c6ce;--ink:#f7faf7;--mint:#5be2c1;--gold:#ffb77a}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;background:radial-gradient(ellipse at 8% 0%,#153e46,transparent 48%),
 linear-gradient(145deg,#0c1c2a,#07131e 70%);color:var(--ink);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
main{width:min(1220px,94%);margin:auto;padding:24px 0 20px}
h1,h2,p{margin:0}
header,.row,.transport,.tagline,.meta,.spec,.nav,.count,.tools,.scrub,.activity,.name{display:flex;align-items:center}
header,.row,.transport,.count{justify-content:space-between;gap:12px}
header{margin:0 3px 22px}
.name{gap:11px;font-size:19px;font-weight:750;letter-spacing:-.045em}
h1{color:var(--mute);font-size:17px;font-weight:450;letter-spacing:-.02em;border-left:1px solid #44707b;padding-left:18px;margin-left:8px}
.tagline,.meta,.spec,.nav,.tools,.scrub{gap:10px}
.tagline,.micro,.family{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.105em;color:var(--mint)}
.tagline:before{content:"";width:7px;height:7px;background:currentColor;border-radius:50%;box-shadow:0 0 14px #5be2c177}
.layout{display:grid;grid-template-columns:minmax(0,1.85fr) minmax(325px,1fr);gap:18px}
.panel{min-width:0;border:1px solid var(--line);background:linear-gradient(120deg,#112b36,#0d202d);border-radius:20px;overflow:hidden;box-shadow:0 12px 32px #0002}
.player{scroll-margin-top:10px}
.head{padding:17px 22px 16px}
h2{font-size:clamp(21px,2vw,28px);font-weight:650;letter-spacing:-.04em;line-height:1.22;overflow-wrap:anywhere}
.family{margin-bottom:4px}
.nav{gap:6px;flex-shrink:0}
button,input,select,.save{font:inherit;color:inherit;background:#193642;border:1px solid #345361;padding:0 10px;height:38px;border-radius:10px;min-width:0}
button,select,input[type=range],input[type=checkbox],label,.save{cursor:pointer}
button,.save{display:inline-flex;justify-content:center;align-items:center}
button:disabled{opacity:.35;cursor:default}
button:hover:not(:disabled),select:hover,.save:hover{background:#235061}
:focus-visible{outline:3px solid var(--gold);outline-offset:2px}
svg{width:19px;height:19px;display:block;stroke:currentColor;fill:none;stroke-linecap:round;stroke-linejoin:round;stroke-width:1.8}
.logo{width:38px;height:38px;color:var(--mint);fill:none;stroke-width:2.2}
.stage{position:relative;display:grid;place-items:center;background:radial-gradient(ellipse,#162e38,#06111b);overflow:hidden}
video{display:block;width:100%;height:clamp(304px,52vh,620px);object-fit:contain;cursor:pointer}
.stage .save{position:absolute;right:10px;bottom:10px;background:#071922de;border-color:#ffffff42}
.stage .save:hover{background:var(--panel)}
#notice{position:absolute;max-width:min(88%,360px);background:#071922ed;border:1px solid var(--line);padding:18px;border-radius:14px;color:var(--ink)}
#notice a{color:var(--mint)}
.controls{padding:14px 22px 15px}
.scrub{color:var(--mute);font-size:12px;letter-spacing:.015em;font-variant-numeric:tabular-nums}
#time{color:var(--ink);min-width:4em}
#frame{white-space:nowrap;text-align:right}
input[type=range]{width:100%;height:20px;border:0;margin:0;background:transparent;accent-color:var(--mint);padding:0}
.transport{margin-top:8px}
.tools{gap:6px}
.tools button{width:37px;padding:0}
#play{width:45px;background:var(--mint);border-color:transparent;color:#092231}
#play:hover{background:#91f6db}
#play svg{fill:currentColor;stroke-width:1}
select{font-size:13px}
#speed{margin-left:5px}
.auto{display:flex;align-items:center;gap:8px;color:var(--mute);font-size:13px}
.auto input{appearance:none;width:34px;height:20px;border-radius:20px;padding:2px;margin:0;background:#36535f;display:flex;align-items:center}
.auto input:before{content:"";width:14px;height:14px;background:var(--ink);border-radius:50%}
.auto input:checked{background:var(--mint)}
.auto input:checked:before{background:var(--bg);margin-left:auto}
.info{padding:15px 22px 18px;border-top:1px solid var(--line)}
#description{font-size:15px;overflow-wrap:anywhere}
.meta{gap:5px 14px;flex-wrap:wrap;font-size:12px;color:var(--mute);margin-top:10px}
#support{color:var(--mint)}
#support.fail{color:var(--gold)}
.catalog{display:flex;flex-direction:column;padding:18px 14px 4px}
.count{padding:1px 4px 12px}
.count h2{font-size:20px;letter-spacing:-.025em}
#total{font-size:13px;color:var(--mute);font-variant-numeric:tabular-nums}
.search{display:flex;position:relative;align-items:center}
.search svg{position:absolute;left:11px;color:var(--mute);pointer-events:none}
input[type=search]{background:#091c27;width:100%;padding:0 8px 0 37px;font-size:16px}
input::placeholder{color:#9bb2bc;font-size:14px}
.filters{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:7px;margin:8px 0 12px}
.filters select{width:100%;padding:0 5px}
#list{height:0;min-height:310px;flex:1;overflow-y:auto;scrollbar-width:thin;scrollbar-color:#416679 transparent;overscroll-behavior:contain;
 margin:0 -8px 4px;padding:4px 7px}
.activity{width:100%;justify-content:flex-start;border:1px solid transparent;gap:12px;background:transparent;padding:8px;height:auto;text-align:left;margin-bottom:4px;border-radius:13px}
.activity[aria-current=true]{background:#173f44;border-color:#42887f}
.activity[aria-current=true] b{color:var(--mint)}
.activity[aria-current=true]:after{content:"";width:6px;height:6px;border-radius:50%;background:var(--mint);margin-left:auto;flex-shrink:0}
.activity img{width:72px;height:64px;object-fit:contain;background:#071721;border-radius:7px}
.activity span{display:block;line-height:1.35;overflow-wrap:anywhere}
.activity b{font-size:14px;font-weight:600}
.activity small{font-size:12px;display:block;margin-top:4px;color:var(--mute)}
#empty{font-size:14px;color:var(--mute);padding:17px 8px}
#clear{margin-top:14px}
footer{padding:16px 3px 0;color:var(--mute);font-size:13px;line-height:1.55}
footer strong{color:var(--gold);font-weight:600}
.help{margin-top:5px;font-size:12px;color:#96aeb9}
[hidden]{display:none!important}
@media(min-width:821px){.catalog{contain:size}}
@media(max-width:820px){
 main{width:min(96%,660px);padding-top:15px}header{margin:0 5px 14px}.layout{grid-template-columns:minmax(0,1fr);gap:12px}
 video{height:clamp(260px,min(55svh,94vw),540px)}
 .catalog{padding:14px}.activity img{height:64px;width:76px}#list{height:auto;min-height:0;max-height:58svh;flex:none}
 .help{display:none}.tagline{font-size:10px;letter-spacing:.06em}.name{font-size:17px;gap:8px}
 h1{font-size:15px;padding-left:10px;margin-left:3px}
}
@media(max-width:540px){
 main{width:96%}.panel{border-radius:15px}.head,.info,.controls{padding:12px 13px}
 .name{display:grid;grid-template-columns:34px 1fr;gap:0 9px;line-height:1.24}.logo{grid-row:span 2;width:34px;height:34px}
 h1{border:none;margin:0;padding:0;font-size:13px}.family{font-size:10px;letter-spacing:.075em}
 .nav button{width:35px;height:36px;padding:0}.meta{gap:5px 11px;font-size:11px}#description{font-size:14px}
 .auto{gap:5px;font-size:12px}.transport{gap:5px;flex-wrap:wrap}.tools{gap:4px}#speed{margin-left:0;padding:0 3px}
 .scrub{font-size:11px;gap:7px}.tools button{width:33px}#play{width:39px}.catalog{padding:13px}
 footer{padding:14px 9px}
}
@media(max-width:355px){.auto{width:100%;margin-top:6px}.tagline{font-size:9px}}
</style>
</head>
<body>
<main>
<header>
 <div class="name">
  <svg class="logo" viewBox="0 0 40 40" aria-hidden="true">
   <path d="M4 26L13 13 23 28 35 8M13 13L24 10M23 28L34 32" />
   <g fill="#112c36"><circle cx="4" cy="26" r="2.6"/><circle cx="13" cy="13" r="3.6"/><circle cx="23" cy="28" r="3.6"/><circle cx="35" cy="8" r="2.6" stroke="#ffb77a"/></g>
  </svg>
  Skeleton Lab<h1>Everyday movement</h1>
 </div>
 <div class="tagline">Offline gallery</div>
</header>
<noscript>Open this local HTML file in a browser with JavaScript enabled to play the simulations.</noscript>
<div class="layout">
 <section class="panel player" id="player" aria-labelledby="title">
  <div class="row head">
   <div aria-live="polite"><div id="family" class="family"></div><h2 id="title">Loading movement…</h2></div>
   <div class="nav">
    <button id="prev" title="Previous activity (Shift + Left)" aria-label="Previous activity"><svg viewBox="0 0 24 24"><path d="m15 5-7 7 7 7"/></svg></button>
    <button id="next" title="Next activity (Shift + Right)" aria-label="Next activity"><svg viewBox="0 0 24 24"><path d="m9 5 7 7-7 7"/></svg></button>
   </div>
  </div>
  <div class="stage">
   <video id="film" muted playsinline preload="auto" aria-labelledby="title" aria-describedby="description"></video>
   <div id="notice" hidden role="alert">This browser could not play the clip. Try another browser or <a id="fallback">save the MP4</a>.</div>
   <a id="save" class="save" aria-label="Save this MP4" title="Save this MP4"><svg viewBox="0 0 24 24"><path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/></svg></a>
  </div>
  <div class="controls">
   <div class="scrub"><span id="time"></span><input type="range" min="0" max="1" step="1" value="0" id="seek" aria-label="Video frame"><span id="frame"></span></div>
   <div class="transport">
    <div class="tools">
     <button id="stepBack" title="Previous frame (Left)" aria-label="Previous frame"><svg viewBox="0 0 24 24"><path d="M5 5v14m14-14-10 7 10 7Z"/></svg></button>
     <button id="play" title="Play or pause (Space)" aria-label="Play">
      <svg id="playIcon" viewBox="0 0 24 24"><path d="M6 4v16l14-8Z"/></svg>
      <svg id="pauseIcon" hidden viewBox="0 0 24 24"><path d="M5 4h5v16H5zm9 0h5v16h-5z"/></svg>
     </button>
     <button id="stepForward" title="Next frame (Right)" aria-label="Next frame"><svg viewBox="0 0 24 24"><path d="M19 5v14M5 5l10 7-10 7Z"/></svg></button>
     <select id="speed" aria-label="Playback speed"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option><option value="2">2×</option></select>
    </div>
    <label class="auto"><input type="checkbox" id="auto">Auto-next</label>
   </div>
  </div>
  <div class="info">
   <p id="description"></p>
   <div class="meta"><span id="support"></span><span id="side"></span><span id="seed"></span><span id="rate"></span></div>
  </div>
 </section>
 <section class="panel catalog" aria-labelledby="catalogTitle">
  <div class="count"><h2 id="catalogTitle">Activities</h2><span id="total" role="status"></span></div>
  <div class="search">
   <svg viewBox="0 0 24 24"><circle cx="10" cy="10" r="7"/><path d="M15 15l6 6"/></svg>
   <input id="query" type="search" placeholder="Search movements" aria-label="Search movements">
  </div>
  <div class="filters">
   <select id="group" aria-label="Activity family"><option value="">All families</option></select>
   <select id="posture" aria-label="Body posture"><option value="">All postures</option><option value="sit">Seated</option><option value="stand">Standing</option><option value="transfer">Chair transfers</option></select>
  </div>
  <div id="list"></div>
  <div id="empty" hidden><p>No matches. Try a different movement or posture.</p><button id="clear">Clear filters</button></div>
 </section>
</div>
<footer>
 <strong>Simulated examples.</strong> Interactions with props are scripted. Support checks do not establish human realism. These activity names carry no clinical labels. <!--omitted-->
 <p class="help">Space plays or pauses. Left and right step one frame. Shift with either arrow changes activity. Auto-next cycles through filtered results.</p>
</footer>
</main>
"""

_PLAYER = r"""<script>
"use strict";
const $ = id => document.getElementById(id);
const trials = JSON.parse($("trials").textContent);
const film = $("film"), seek = $("seek"), list = $("list"), speed = $("speed");
const auto = $("auto"), query = $("query"), group = $("group"), posture = $("posture");
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const narrow = window.matchMedia("(max-width:820px)");
const label = s => s.replace(/_/g," ").replace(/^./,c=>c.toUpperCase());
const pose = r => ({sit:"Seated",stand:"Standing",transfer:"Seated ↔ standing"})[r.posture];
const thumbnail = r => "data:image/jpeg;base64," + r.thumb;
let selected = -1, visible = [], activeUrl = null, animation = 0;

for (const family of [...new Set(trials.map(t=>t.family))].sort()) {
  group.add(new Option(label(family),family));
}

const buttons = trials.map((r,i)=>{
  const row = document.createElement("button");
  row.className = "activity";
  const img = document.createElement("img");
  img.alt = ""; img.src = thumbnail(r); img.loading = "lazy";
  const copy = document.createElement("span");
  const title = document.createElement("b"), details = document.createElement("small");
  title.textContent = r.title;
  details.textContent = label(r.family) + " · " + pose(r);
  copy.append(title,details);
  row.append(img,copy);
  row.onclick = ()=>{
    selectTrial(i,true);
    if (narrow.matches) $("player").scrollIntoView({block:"start", behavior:reduced?"instant":"smooth"});
  };
  list.append(row);
  return row;
});

function showSelection(){
  // Scroll only the catalog. Playback must not move the page under the viewer.
  if (selected<0 || buttons[selected].hidden) return;
  const item=buttons[selected].getBoundingClientRect(), parent=list.getBoundingClientRect();
  if (item.top<parent.top) list.scrollTop+=item.top-parent.top-4;
  if (item.bottom>parent.bottom) list.scrollTop+=item.bottom-parent.bottom+4;
}
function filter(){
  const terms = query.value.trim().toLowerCase().split(/\s+/);
  visible = [];
  trials.forEach((r,i)=>{
    const text = [r.title,r.task,label(r.task),label(r.family),r.posture,pose(r),
                  r.posture==="transfer"?"chair transfers":"",r.description].join(" ").toLowerCase();
    const pass = (!group.value || group.value===r.family) && (!posture.value || posture.value===r.posture) &&
                 terms.every(t=>text.includes(t));
    buttons[i].hidden = !pass;
    if (pass) visible.push(i);
  });
  $("total").textContent = visible.length+" of "+trials.length;
  $("empty").hidden = visible.length!==0;
  list.hidden = visible.length===0;
  $("prev").disabled = $("next").disabled = auto.disabled = visible.length<2;
  film.loop = !auto.checked || visible.length<2;
  if (visible.length && !visible.includes(selected)) {
    selectTrial(visible[0],selected<0 ? !reduced : !film.paused);
  } else showSelection();
}
query.oninput = group.onchange = posture.onchange = filter;
$("clear").onclick = ()=>{ query.value=group.value=posture.value=""; filter(); query.focus(); };

function displayFrame(n){
  const r=trials[selected];
  if (!r) return;
  n=Math.max(0,Math.min(r.count-1,n));
  if (seek.value!==String(n)) seek.value=n;
  $("time").textContent=(n/r.fps).toFixed(2)+" s";
  const number = (n+1)+" / "+r.count;
  $("frame").textContent=number;
  seek.setAttribute("aria-valuetext","Frame "+number);
}
function refresh(){
  cancelAnimationFrame(animation);
  if (selected<0) return;
  if (!film.seeking) {
    const n = Math.floor(film.currentTime * trials[selected].fps + 1e-5);
    if (Number(seek.value)!==n) displayFrame(n);
  }
  if (!film.paused) animation=requestAnimationFrame(refresh);
}
function moveTo(n){
  if (selected<0 || film.readyState<1) return;
  const r = trials[selected];
  film.pause();
  n=Math.min(Math.max(n,0),r.count-1);
  // Seek inside the frame, away from codec timestamp rounding boundaries.
  film.currentTime = (n+0.5)/r.fps;
  displayFrame(n);
}
seek.oninput = ()=>moveTo(Number(seek.value));
$("stepBack").onclick = ()=>moveTo(Number(seek.value)-1);
$("stepForward").onclick = ()=>moveTo(Number(seek.value)+1);
speed.onchange = ()=>{ film.defaultPlaybackRate = film.playbackRate = Number(speed.value); };
auto.onchange = ()=>{ film.loop=!auto.checked || visible.length<2; };
function updatePlay(){
  $("playIcon").toggleAttribute("hidden",!film.paused);
  $("pauseIcon").toggleAttribute("hidden",film.paused);
  $("play").setAttribute("aria-label",film.paused?"Play":"Pause");
  refresh();
}
function play(){
  film.play().catch(()=>updatePlay()); // A browser may require an explicit click.
}
film.onplay = film.onpause = updatePlay;
film.onseeked = refresh;
film.onerror = ()=>{ $("notice").hidden=false; };
film.onclick = $("play").onclick = ()=>{if (film.paused) play(); else film.pause();};
function selectTrial(i,start){
  if (i<0 || i>=trials.length) return;
  if (i===selected) { if (start) play(); return; }
  if (selected>=0) buttons[selected].removeAttribute("aria-current");
  film.pause();
  selected=i;
  const r=trials[i];
  buttons[i].setAttribute("aria-current","true");
  $("title").textContent = r.title;
  $("family").textContent = label(r.family)+" · "+pose(r);
  $("description").textContent = r.description;
  $("support").textContent = r.passed ? "Support check passed" : "Support check failed";
  $("support").classList.toggle("fail",!r.passed);
  $("side").textContent = r.side==="l" ? "Side setting L" : "Side setting R";
  $("seed").textContent = "Seed "+r.seed;
  $("rate").textContent = Number(r.fps.toFixed(2))+" fps · "+Number((r.count/r.fps).toFixed(2))+" s";
  $("notice").hidden = true;
  seek.max=r.count-1;
  displayFrame(0);
  const binary = atob($("video-"+i).textContent);
  const bytes = new Uint8Array(binary.length);
  for (let j=0;j<binary.length;j++) bytes[j]=binary.charCodeAt(j);
  const old = activeUrl;
  activeUrl = URL.createObjectURL(new Blob([bytes],{type:"video/mp4"}));
  for (const link of [$("save"),$("fallback")]){
    link.href=activeUrl;
    link.download=r.task.replace(/[^a-z0-9_-]/gi,"_")+"-"+r.seed+".mp4";
  }
  film.poster=thumbnail(r);
  film.defaultPlaybackRate=Number(speed.value);
  film.src=activeUrl;
  film.playbackRate=Number(speed.value);
  if (old) URL.revokeObjectURL(old);
  showSelection();
  if (start) play();
}
function change(step){
  if (visible.length<2) return;
  selectTrial(visible[(visible.indexOf(selected)+step+visible.length)%visible.length],true);
}
$("prev").onclick = ()=>change(-1);
$("next").onclick = ()=>change(1);
film.onended = ()=>{ if (auto.checked) change(1); else updatePlay(); };
document.addEventListener("keydown",event=>{
  if (event.ctrlKey||event.metaKey||event.altKey||event.target.closest("input,select,a,textarea")) return;
  if (event.key==="ArrowLeft" || event.key==="ArrowRight"){
    event.preventDefault();
    const sign=event.key==="ArrowLeft"?-1:1;
    if (event.shiftKey) change(sign);
    else moveTo(Number(seek.value)+sign);
  } else if (event.code==="Space" && !event.target.closest("button")){
    event.preventDefault();
    if (!event.repeat) $("play").click();
  }
});
window.addEventListener("resize",showSelection);
filter();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    n = build(args.root, args.target)
    print(
        f"Embedded {n} trials in {args.target} ({args.target.stat().st_size / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
