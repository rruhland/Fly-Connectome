"""Local, dependency-free motion report. Inputs are limited to numeric readouts."""
DOCUMENT=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>SO-101 · Joint motion</title>
<style>
:root{color-scheme:light;--ink:#182e3a;--sea:#00716b;--gray:#526775;--fixed:#a95512;--line:#cad6d8}
*{box-sizing:border-box}
body{margin:0;background:#f4f5f1;color:var(--ink);font:15px/1.52 system-ui,-apple-system,sans-serif}
main{max-width:1080px;margin:auto;padding:27px clamp(14px,4vw,48px) 36px}
header,.title,.key,.switch,.axis,#tier{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header{border-bottom:1px solid var(--line);padding:0 0 13px;justify-content:space-between}
section{margin-top:26px}
strong,.metric b,.reading{font-variant-numeric:tabular-nums}
small,.source,.axis span{color:var(--gray);font-size:13px}
h1,h2,p{margin:0}
h1{font-size:clamp(25px,4.1vw,40px);line-height:1.2;letter-spacing:-.04em;font-weight:670;max-width:820px}
h2{font-size:19px;letter-spacing:-.02em}
p{max-width:820px;color:var(--gray)}
h1+p{margin:9px 0 18px}
.metric{border-top:2px solid var(--line);padding:10px 0 0}
.metric span{display:block;font-size:13px;font-weight:550}
.metric b{font-size:clamp(20px,3vw,30px);font-weight:620;letter-spacing:-.03em}
[data-ink=learned],.metric[data-ink=learned]{color:var(--sea);border-color:var(--sea)}
[data-ink=fixed]{color:var(--fixed);border-color:var(--fixed)}
[data-ink=delay]{color:var(--gray)}
.metrics{display:grid;gap:14px;grid-template-columns:repeat(4,minmax(0,1fr))}
.paper{border:1px solid var(--line);background:white;border-radius:14px;padding:20px}
.title{justify-content:space-between}
button,select{color:inherit;background:#fff;border:1px solid #becbce;border-radius:6px;padding:8px 12px;font:inherit;cursor:pointer}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #1476be;outline-offset:2px}
button[aria-pressed=true]{background:#e5f5f1;color:#005951;border-color:var(--sea);font-weight:600}
button:disabled{opacity:.5;cursor:default}
#tier{margin-top:4px;justify-content:space-between}
.axis{gap:4px}
.key{font-size:13px}
.key i{display:inline-block;background:currentColor;width:17px;height:3.5px;vertical-align:middle;margin-right:5px}
.key .dash{background:repeating-linear-gradient(90deg,currentColor 0 6px,transparent 6px 9px)}
#trace{margin:15px 0 6px;display:block;width:100%;height:294px;overflow:visible;touch-action:pan-y}
#scrub{margin:2px 0 12px;width:100%;accent-color:var(--sea)}
#chart-top{margin-top:14px;padding-top:15px;border-top:1px solid #e1e8e9;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
#at{display:flex;flex-wrap:wrap;gap:4px 20px;padding:10px 0;color:var(--ink);font-variant-numeric:tabular-nums}
#gap{font-weight:600}
.item{display:grid;align-items:center;grid-template-columns:6em 1fr 5em;gap:10px;min-width:0;font-size:14px;margin-top:8px}
.bar{height:9px;margin:2px 0;border-radius:2px;background:currentColor}
#series{display:flex;flex-wrap:wrap;gap:5px;margin-top:13px}
#series button{width:42px;position:relative;padding:6px 7px 9px;font-size:13px}
#series button:after{content:"";height:3px;position:absolute;left:7px;right:7px;bottom:5px;border-radius:5px;background:var(--state)}
details{margin-top:17px}summary{cursor:pointer;font-weight:620}details p{margin-top:10px}
footer{margin-top:26px;padding:12px 0;border-top:1px solid var(--line);color:var(--gray);font-size:13px}
#state{padding:8px 0}
@media(max-width:640px){.metrics{grid-template-columns:1fr 1fr;gap:9px 14px}.paper{padding:14px}.axis button{font-size:13px;padding:7px}#trace{height:240px}header{gap:2px}.switch{gap:6px}#at{font-size:14px}#tier{gap:5px}}
</style></head><body><main>
<header><strong>SO-101 &nbsp; / &nbsp; Joint motion</strong><span class="source" id="source"></span></header>
<section><h1 id="headline">How closely did the virtual arm follow the real one?</h1>
<p id="intro">The two simulations receive the same issued targets. Only one learns from previous attempts. Smaller errors mean the predictions followed the joint readings more closely.</p>
<div class="metrics" id="metrics"></div></section>
<section class="paper">
<div class="title"><h2 id="heading">Motion by drop</h2><div class="switch">
<button id="prev" aria-label="Previous drop">←</button>
<select id="drop" aria-label="Drop number"></select>
<button id="next" aria-label="Next drop">→</button></div></div>
<div id="tier"><small id="status"></small><div class="axis" role="group" aria-label="Select joint"></div></div>
<div id="chart-top"><div class="key"><span><i></i>Measured</span><span data-ink="learned"><i></i>Learned</span><span data-ink="fixed"><i class="dash"></i>Fixed</span></div><small>Position change in encoder counts</small></div>
<svg id="trace" role="img" aria-label="Measured and predicted displacement since activation over time"></svg>
<input id="scrub" type="range" aria-label="Time within drop" step="1" min="0" max="1" value="0">
<div id="at"></div>
<p id="gap"></p>
<div id="bars"></div>
<details><summary>How to read this comparison</summary>
<p>The black line shows changes in the recorded joint reading after activation. Both colored lines use only acknowledged targets and timing during this drop. They share the starting position. The learned line uses a step response fitted after earlier drops. The fixed line uses the original table-tennis practice. The delay control follows a time-shifted target with an offset learned per joint.</p>
<p>Each prediction targets the next nominal 30 Hz read and appears at the corresponding actual read time. Real intervals can vary. The summary averages absolute errors across measured intervals and the three pitch joints. One nominal count is about 0.088°. These are joint readings. The report cannot measure paddle deflection or a ball strike.</p>
</details></section>
<section><h2>Across attempts</h2><div id="series"></div><p id="state"></p>
<small>Each underline compares the three joints. <span data-ink="learned">Green marks a smaller learned error</span>, <span data-ink="fixed">orange a smaller fixed error</span> and gray a tie or no data.</small>
</section>
<footer id="notice"></footer>
</main>
<script id="report" type="application/json">__SO101_DATA__</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById("report").textContent);
const el=id=>document.getElementById(id),trials=D.trials,S=D.summary;
const axes=["Shoulder","Elbow","Wrist"],labels={measured:"Measured",learned:"Learned",fixed:"Fixed",delay:"Delay"};
const val=x=>x==null?"—":x.toFixed(2),note=(id,msg)=>el(id).textContent=msg;
const node=(tag,s,p)=>{let b=document.createElement(tag);b.textContent=s;p.appendChild(b);return b};
note("source",D.source);note("notice",D.notice+" Keep recordings and reports private.");
let selected=0,joint=0,idx=0,points=[];
if(S.n){
 const diff=100*(S.fixed.mae-S.learned.mae)/S.fixed.mae;
 if(Number.isFinite(diff)&&Math.abs(diff)>.5)note("headline","Learning from earlier drops "+(diff>0?"reduced":"increased")+" joint error by "+Math.abs(diff).toFixed(0)+"%.");
}
for(const [title,value,key] of [["Fixed error",val(S.fixed?.mae),"fixed"],["Learned error",val(S.learned?.mae),"learned"],["Delay error",val(S.delay?.mae),"delay"],["Reads scored",S.n,""]]){
 const d=node("div","",el("metrics")); d.className="metric";d.dataset.ink=key;
 node("span",title,d);node("b",value,d);
}
let better=0,worse=0;
trials.forEach((d,i)=>{
 node("option","Drop "+(i+1),el("drop")).value=i;
 const b=node("button",String(i+1),el("series"));b.addEventListener("click",()=>show(i));
 b.setAttribute("aria-label","Drop "+(i+1));
 let color="#a7b7ba";
 if(d.summary.n){
 const diff=d.summary.fixed.mae-d.summary.learned.mae;
 if(diff>1e-8){color="var(--sea)";better++}else if(diff< -1e-8){color="var(--fixed)";worse++}
 b.title="Learned "+val(d.summary.learned.mae)+" counts, fixed "+val(d.summary.fixed.mae);
 }
 b.style.setProperty("--state",color);
});
note("state","Learning helped on "+better+" of "+trials.length+" drops, worsened the prediction on "+worse+" and left "+(trials.length-better-worse)+" tied or without measurements.");
axes.forEach((s,i)=>{node("button",s,document.querySelector(".axis")).onclick=()=>{joint=i;show(selected,false)}});
const svg=el("trace");
const obj=(tag,attr,caption="")=>{
 const v=document.createElementNS("http://www.w3.org/2000/svg",tag);
 for(const [k,a] of Object.entries(attr))v.setAttribute(k,a);
 v.textContent=caption;svg.appendChild(v);return v;
};
const color={measured:"#182e3a",learned:"#00716b",fixed:"#a95512"};
function chart(){
 const W=svg.clientWidth,H=svg.clientHeight,left=39,m=W-14-left,h=H-42;
 svg.replaceChildren();points=[];
 if(!trials[selected].summary.n||m<1){
 obj("text",{x:10,y:80,fill:"#526775","font-size":14},"No eligible intervals in this drop.");return}
 const data=trials[selected].rows;
 const data0=[{ms:0,measured:[0,0,0],fixed:[0,0,0],learned:[0,0,0]},...data];
 let max=1,min=-1;
 for(const d of data0)for(const k of Object.keys(color)){max=Math.max(max,d[k][joint]);min=Math.min(min,d[k][joint])}
 const step=Math.max(1,Math.ceil((max-min)/5));min=Math.floor(min/step)*step;max=Math.ceil(max/step)*step;
 const Y=v=>11+(max-v)/(max-min)*h,X=v=>left+v/data[data.length-1].ms*m;
 for(let y=min;y<=max;y+=step){
 obj("line",{x1:left,y1:Y(y),x2:left+m,y2:Y(y),stroke:y?"#e3eaeb":"#a0b0b4"});
 obj("text",{x:left-8,y:Y(y)+4,"text-anchor":"end",fill:"#526775","font-size":12},y);
 }
 for(let j=0;j<=4;j++){
 const ms=data[data.length-1].ms*j/4;
 obj("text",{x:X(ms),y:H-7,fill:"#526775","font-size":12,"text-anchor":j===4?"end":j?"middle":"start"},Math.round(ms)+(j===4?" ms":""));
 }
 for(const k of ["fixed","measured","learned"]){
 obj("polyline",{points:data0.map(r=>X(r.ms)+","+Y(r[k][joint])).join(" "),fill:"none",stroke:color[k],"stroke-linecap":"round","stroke-linejoin":"round","stroke-width":k==="measured"?3.4:2.4,"stroke-dasharray":k==="fixed"?"6 5":"none"});
 }
 points=data.map(r=>({x:X(r.ms),r,Y}));
 marker();
}
function marker(){
 const p=points[idx];el("at").replaceChildren();
 if(!p)return;
 svg.querySelectorAll(".cursor").forEach(n=>n.remove());
 obj("line",{x1:p.x,x2:p.x,y1:5,y2:svg.clientHeight-28,stroke:"#7a8b92","stroke-dasharray":"4 3",class:"cursor"});
 node("strong",Math.round(p.r.ms)+" ms",el("at"));
 for(const key of Object.keys(color)){
 obj("circle",{cx:p.x,cy:p.Y(p.r[key][joint]),r:4,fill:color[key],stroke:"white","stroke-width":1.5,class:"cursor"});
 const z=node("span",labels[key]+" "+val(p.r[key][joint]),el("at"));z.dataset.ink=key;
 }
 el("scrub").value=idx;
}
function show(i,reset=true){
 if(i<0||i>=trials.length)return;
 selected=i;const d=trials[i],s=d.summary;
 el("drop").value=i;el("prev").disabled=i===0;el("next").disabled=i+1===trials.length;
 const press=(id,k)=>document.querySelectorAll(id+" button").forEach((b,j)=>b.setAttribute("aria-pressed",String(k===j)));
 press(".axis",joint);press("#series",i);
 note("heading","Drop "+(i+1)+" of "+trials.length);
 note("status",d.prior_attempts+" earlier updates · "+s.n+" scored reads · "+(d.learned_for_next?"Learned for next drop":"Memory held · "+d.status)+(d.late?" · "+d.late+" late":""));
 el("scrub").disabled=!s.n;el("scrub").max=Math.max(0,s.n-1);
 if(reset)idx=Math.max(0,Math.floor((s.n-1)*.5));
 note("gap",s.n?axes[joint]+" · Mean absolute error in counts":"No position comparison is available.");
 el("bars").replaceChildren();el("at").replaceChildren();
 if(s.n){
 const keys=["learned","fixed","delay"],wide=Math.max(.01,...keys.map(k=>s[k].axis[joint]));
 for(const k of keys){
 let z=node("div","",el("bars"));z.className="item"; z.dataset.ink=k;
 node("span",labels[k],z);
 let bar=node("div","",z);bar.className="bar";bar.style.width=(100*s[k].axis[joint]/wide)+"%";
 node("strong",val(s[k].axis[joint]),z);
 }}
 chart();
}
el("drop").onchange=e=>show(Number(e.target.value));
el("prev").onclick=()=>show(selected-1);el("next").onclick=()=>show(selected+1);
el("scrub").oninput=e=>{idx=Number(e.target.value);marker()};
function trace(e){
 if(!points.length)return;
 const x=e.clientX-svg.getBoundingClientRect().left;
 idx=points.reduce((j,p,k)=>Math.abs(p.x-x)<Math.abs(points[j].x-x)?k:j,0);marker();
}
svg.addEventListener("pointermove",trace);svg.addEventListener("pointerdown",trace);
window.addEventListener("resize",chart);
show(trials.length-1);
</script>
</body></html>
"""
