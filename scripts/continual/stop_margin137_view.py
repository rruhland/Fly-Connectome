"""Standalone inspection of interrupted trajectory branches. No control outputs."""
import gzip
import json
from hashlib import sha256
from pathlib import Path

LABELS = {"ordinary":"Ordinary", "higher":"Higher", "delayed":"Ordinary +9 ms",
          "change":"Changing response", "novel":"New setups", "blink":"New setups with image loss"}
ROOT = Path("artifacts/cl2137_stop_margin")
ROLES = ("carry","old","step")


def payload():
    data = {}
    for k,title in LABELS.items():
        stats = json.loads((ROOT/f"{k}.json").read_bytes())
        path = ROOT/f"{k}-holds.json.gz"
        assert sha256(path.read_bytes()).hexdigest()==stats["pins"][str(path)]
        holds = json.load(gzip.open(path))
        assert holds["labels"][3:6]==["tracking_gap","first","later"]
        panels = []
        for role in ROLES:
            x = holds["branches"][role]
            counts = stats["stats"][role]["sequence"]
            assert len(x)==len(counts)
            assert sum(bool(t) for t in x)==stats["stats"][role]["active"]
            assert sum(len(t) for t in x)==stats["stress"][role]["receipts"]
            series = [[[round(a[0]*1000), *[round(a[j],2) for j in (3,4,5,1)]] for a in t] for t in x]
            panels.append(list(zip(counts,series,strict=True)))
        data[title] = [list(t) for t in zip(*panels,strict=True)]
    return data


TEMPLATE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>If the updates stop • CL2137</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f3ef;color:#1c303b;font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1040px;margin:auto;padding:30px 4%}h1{margin:.2em 0;font-size:clamp(1.7rem,4vw,2.35rem)}
h2{margin:0;font-size:1.06rem}p{margin:.4em 0 .9em}header{font:bold .85rem monospace;letter-spacing:.1em;color:#265649}
.controls,.legend,.sub{display:flex;flex-wrap:wrap;align-items:center;gap:12px}label,.legend,.sub,.small{font-size:.85rem}
select{display:block;color:inherit;font:inherit;background:white;border:1px solid #bfc7c6;border-radius:6px;padding:.5em .6em}
#detail{margin-left:auto;align-self:end}#legend{margin:16px 0 8px}input{accent-color:#036d62;width:100%;cursor:pointer}
article,.readings{background:#fff;border:1px solid #dbdfdd;border-radius:10px;padding:14px;margin:10px 0}
svg{display:block;width:100%;height:155px;touch-action:pan-y}.small,.sub{color:#425a64}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.readings{margin:0;border-top:4px solid}
.readings div{font-size:.9rem}.readings b{font-size:1.35rem}.readings h2{margin-bottom:.25em}
#status{font-size:.9rem;font-weight:700}#note{margin:.5rem 0}
@media(max-width:650px){main{padding:18px 12px}.controls,.legend{gap:9px}#detail{margin-left:0}.cards{grid-template-columns:1fr;gap:6px}.readings{padding:9px 13px}.readings h2{display:inline;font-size:.95rem}.readings b{font-size:1rem}.readings div{display:inline;margin-left:5px;font-size:.83rem}article{padding:9px}svg{height:142px}}
</style>
<main><header>CL2137 &nbsp; / &nbsp; OFFLINE SIMULATION</header>
<h1>If the updates stop</h1>
<p>At each acknowledgment a separate simulation held that target for one second. Pick a read to compare how far the blade would still travel. The powered returns were scored on the original, uninterrupted movement up to its own expiry.</p>
<div class="controls">
<label>Simulation<select id="panel"></select></label><label>Setup<select id="room"></select></label>
<label>Offer<select id="offer"></select></label><label id="detail">Second graph<select id="metric">
<option value="1">Target gap · counts</option><option value="4">Target step · counts</option><option value="3">Travel at 500–1,000 ms · mm</option></select></label>
</div>
<div id="legend" class="legend"></div>
<span id="status"></span>
<input id="index" type="range" value="0" min="0" max="1" aria-label="Acknowledged update number">
<div id="cards" class="cards"></div>
<article><h2>Blade path in the next 500 ms · mm</h2><svg id="path" role="img" aria-label="Travel in the next half second"></svg></article>
<article><h2 id="second"></h2><svg id="diagnostic" role="img" aria-label="Additional comparison"></svg></article>
<p class="small" id="note">Horizontal axis shows accepted update number. The cards give elapsed milliseconds from the simulated release. Each player sees its own feedback and may expire at a different time. A gap is the distance in counts between the accepted target and latest sampled pitch joints. A step compares consecutive targets. Paths sum three-dimensional increments of the blade center. No hardware was driven.</p>
</main>
<script>
const archive=__DATA__, id=k=>document.getElementById(k);
const players=["Gap cost","Earlier player","Step cost"], color=["#007466","#b34c20","#6450a5"];
const styles=["","6 3","2 3"];
const title=i=>players[i];
id("legend").innerHTML=players.map((p,i)=>`<strong style="color:${color[i]}">${["━","╌","┈"][i]} ${p}</strong>`).join("");
for(const x of Object.keys(archive))id("panel").add(new Option(x));
const cases=()=>archive[id("panel").value];
const view=()=>cases()[id("room").selectedIndex*8+id("offer").selectedIndex];
const size=()=>Math.max(0,...view().map(p=>p[1].length));
function graph(el,col){
 const w=el.clientWidth,h=el.clientHeight,n=size(),i=+id("index").value;
 const ymax=Math.max(5,Math.ceil(Math.max(0,...view().flatMap(r=>r[1].map(q=>q[col])))/5)*5);
 const X=k=>32+(w-49)*k/Math.max(n-1,1),Y=z=>h-21-(h-34)*z/ymax;
 const line=(a,b,c,d)=>`<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="#c6d0ce"/>`;
 const text=(x,y,s)=>`<text x="${x}" y="${y}" fill="#425a64" font-size="11" text-anchor="middle">${s}</text>`;
 el.innerHTML=[0,.5,1].map(t=>line(X(0),Y(t*ymax),w-15,Y(t*ymax))+text(14,Y(t*ymax)+4,t*ymax)).join("")+
   (n?Array.from(new Set([0,Math.floor((n-1)/2),n-1])).map(k=>text(X(k),h-5,k+1)).join("")+line(X(i),10,X(i),h-21):text(w/2,h/2,"No activation"))+
   view().map((r,p)=>`<polyline points="${r[1].map((q,k)=>X(k)+","+Y(q[col])).join(" ")}" fill="none" stroke="${color[p]}" stroke-width="2.2" stroke-dasharray="${styles[p]}"/>`+
      (i<r[1].length?`<circle cx="${X(i)}" cy="${Y(r[1][i][col])}" r="3.6" fill="${color[p]}"/>`:"")).join("");
 el.onpointerdown=e=>{id("index").value=Math.round((e.clientX-el.getBoundingClientRect().left-32)*(n-1)/(w-49));draw()};
}
function draw(){
 const i=+id("index").value,n=size(),metric=+id("metric").value;
 id("status").textContent=n?"Update "+(i+1)+" of "+n:"Waiting throughout";
 id("cards").innerHTML=view().map(([count,r],k)=>{
    const point=r[i], value=point?`<b>${point[2].toFixed(1)} mm</b> at ${point[0]} ms`:r.length?"Already ended":"No activation";
    return `<div class="readings" style="border-color:${color[k]}"><h2>${title(k)}</h2><div>${value}</div><div class="small">${count} powered return${count===1?"":"s"}${r.length?" · worst "+Math.max(...r.map(q=>q[2])).toFixed(1)+" mm":""}</div></div>`;
 }).join("");
 id("second").textContent=id("metric").selectedOptions[0].text;
 graph(id("path"),2);graph(id("diagnostic"),metric);
}
function reset(){
 const n=size(), x=id("index");x.disabled=!n;x.max=Math.max(0,n-1);
 x.value=Math.max(0,Math.floor(n/3));draw();
}
function rebuild(){
 const opts=id("room");
 opts.replaceChildren();
 for(let i=0;i<cases().length/8;i++)opts.add(new Option(i+1));
 reset();
}
for(let i=0;i<8;i++)id("offer").add(new Option(i+1));
id("panel").onchange=rebuild;id("room").onchange=reset;id("offer").onchange=reset;
id("metric").onchange=draw;id("index").oninput=draw;window.onresize=draw;
rebuild();
</script></html>
"""


if __name__ == "__main__":
    path = ROOT/"interruptions.html"
    html = TEMPLATE.replace("__DATA__",json.dumps(payload(),allow_nan=False,separators=(",",":")))
    if path.exists():
        assert path.read_text()==html
    else:
        path.write_text(html)
