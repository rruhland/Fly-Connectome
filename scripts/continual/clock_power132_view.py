"""Standalone synchronized traces for a few fixed, simulated first-room examples."""
import gzip
import json
import numpy as np

from . import clock_power132 as clock, clock_power132_panel as panel

EXAMPLES = [("ordinary", 0, "Ordinary • offer 1"), ("higher", 0, "Higher • offer 1"),
            ("delayed", 0, "Ordinary +9 ms • offer 1"), ("ordinary", 4, "Ordinary • offer 5")]
OPTIONS = [("carry", "CL2130 · 16/8"), ("trained_middle", "CL2130 · 12/6"),
           ("trained_old", "CL2130 · 8/4"), ("original", "CL2123 · 8/4"),
           ("original_plus", "CL2123 · 16/8"), ("reset", "CL2130 reset · 16/8")]


def sample(p, cfg, row):
    doc = row["record"]
    end = row["until"]
    w = clock.physics.Field(p, tool=cfg["tool"], law=cfg["law"])
    sends = [[0.]*4]
    for x in doc["exchanges"]:
        w.read(max(0., x["sampled"]))
        if x["wrote"] or x.get("retained"):
            u = clock.active.base.counts(x["issued"][:5], doc["home"])[1:4]
            w.receive(x["ack"], u)
            sends.append([x["ack"], *u])
    assert row["active"]
    assert all(row[k] == y for k, y in clock.grade(w, doc, end).items())
    full = w.samples[:w.count+1]
    send = np.array(sends)
    t = end+np.arange(-60, 121)/120.
    indices = full[:, 0].searchsorted(t+1.e-10, side="right")-1
    assert min(indices) >= 0
    q = full[indices, 2:5]
    movement = np.r_[0., np.linalg.norm(np.diff(full[:, clock.C.FACE], axis=0), axis=1).cumsum()]*1000.
    path = np.maximum(0., movement[indices]-movement[indices[60]])
    assert abs(path[120]-row["hold"]["face_mm"]) < 1.e-6
    assert abs(path[-1]-path[120]-row["later"]["face_mm"]) < 1.e-6
    return dict(reason=row["end"], expiry=round(end*1000), score=row["power"],
                q=q.round(2).tolist(), u=send[send[:, 0].searchsorted(t, side="right")-1, 1:].astype(int).tolist(),
                path=path.round(2).tolist())


def content():
    rows = {}
    for name, j, key in EXAMPLES:
        p, _, cfg = panel.room(name, 0)
        data = json.load(gzip.open(panel.path(name, 0)))
        assert data["pins"] == panel.materials()[-1]
        offer = data["trials"][j]
        rows[key] = {label: sample(p[j], cfg[j], offer["paths"][offer["roles"][k]["index"]])
                     for k, label in OPTIONS}
    return TEMPLATE.replace("__ROWS__", json.dumps(rows, separators=(",", ":"), allow_nan=False))


TEMPLATE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>After the last target • CL2132</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f3ee;color:#152936;font:16px/1.4 system-ui,sans-serif}
main{margin:auto;padding:28px 4%;max-width:1060px}header,b,.digits{font-variant-numeric:tabular-nums}
header{letter-spacing:.09em;color:#156258;font:bold .82rem monospace}h1{font-size:clamp(1.65rem,4vw,2.4rem);margin:.22em 0}
p{margin:.45em 0 .95em}.controls,section,.legend{display:flex;gap:15px;flex-wrap:wrap;align-items:center}
label{font-size:.86rem}select{font:inherit;color:inherit;padding:.5em .6em;border:1px solid #b9c2c1;border-radius:5px;background:white;display:block}
#readout{margin-left:auto;color:#005c56;font-weight:700}input{width:100%;accent-color:#08746e;cursor:pointer}
article{background:white;border:1px solid #deded8;border-radius:10px;padding:11px 16px;margin:.6rem 0}
.row{display:flex;align-items:baseline;justify-content:space-between;gap:14px;flex-wrap:wrap}
.row b{font-size:1.08rem}svg{display:block;width:100%;height:117px}.sub,section,.legend{color:#445663;font-size:.85rem}.legend{margin-top:14px}
.em{color:#a24916}.actual{color:#006660}.series{margin-top:12px}
@media(max-width:570px){main{padding:16px 11px}.row{gap:4px;font-size:.87rem}select{max-width:100%}article{padding:10px}.legend{gap:9px}section{gap:7px}#readout{margin-left:0}svg{height:135px}}
</style>
<main><header>CL2132 &nbsp; / &nbsp; OFFLINE SIMULATION</header>
<h1>After the last target</h1>
<p>Each drive sees its own feedback on the same timed offer. Compare the final half-second with the first and second half-seconds of holding the reference fixed. No hardware was driven.</p>
<div class="controls"><label>Example<select id="case"></select></label>
<label>Joint<select id="axis"><option>Shoulder</option><option selected>Elbow</option><option>Wrist pitch</option></select></label>
<label>Third comparison<select id="role"></select></label><span class="digits" id="readout"></span></div>
<div class="legend"><strong class="actual">━ Simulated joint</strong><strong class="em">━ Target</strong>
<span>┄ ±34 target limits</span><span>Shaded bands show the hold</span></div>
<input type="range" aria-label="Time relative to expiry" id="cursor" value="60" min="0" max="180">
<div id="items"></div>
<p class="sub">Traces use counts from home, sampled at 120 Hz. Blade travel sums the three-dimensional path of its center at simulation resolution. A short displacement can hide a long path. A return requires 45 mm of powered rise and clearance, starting at contact two. All examples use the first historical setup. These are simulated responses at extrapolated rates.</p></main>
<script>
const data=__ROWS__, id=k=>document.getElementById(k);
for(const name of Object.keys(data))id("case").add(new Option(name));
const profiles=Object.keys(Object.values(data)[0]);
for(const v of profiles.slice(2))id("role").add(new Option(v));
id("role").selectedIndex=1;
function draw(){
 const trial=data[id("case").value], i=+id("cursor").value, axis=id("axis").selectedIndex;
 const time=(i-60)*1000/120;
 id("readout").textContent=(time>0?"+":"")+Math.round(time)+" ms from expiry";
 id("items").innerHTML="";
 for(const name of [profiles[0],profiles[1],id("role").value]){
  const v=trial[name], div=document.createElement("article"), number=x=>x.toFixed(1);
  div.innerHTML=`<div class="row"><b>${name}</b><span>${v.score} powered return${v.score===1?"":"s"} · ${v.reason} at ${v.expiry} ms</span></div>
    <svg role="img" aria-label="Joint position and acknowledged target in counts"></svg>
    <div class="row digits"><section><strong class="actual">Joint ${number(v.q[i][axis])}</strong><strong class="em">Target ${v.u[i][axis]}</strong><span>Travel ${number(v.path[i])} mm</span></section>
    <span class="sub">Blade path in each hold band &nbsp;<b>${number(v.path[120])} / ${number(v.path[180]-v.path[120])} mm</b></span></div>`;
  id("items").appendChild(div);
  const plot=div.querySelector("svg"), h=plot.clientHeight,w=plot.clientWidth;
  const X=n=>30+(w-52)*n/180,Y=v=>(h-22)*(.5-v/180);
  const bar=n=>`<rect x="${X(n)}" y="0" width="${X(60)-X(0)}" height="${h-22}" fill="${n===60?"#e5f3ed":"#f4f6f3"}"/>`;
  const line=(p,a,q,b,color,d="")=>`<line x1="${p}" y1="${a}" x2="${q}" y2="${b}" stroke="${color}" stroke-dasharray="${d}"/>`;
  const text=(x,y,s)=>`<text x="${x}" y="${y}" fill="#465760" font-size="11" text-anchor="middle">${s}</text>`;
  const series=(s,step,color)=>`<polyline fill="none" stroke-width="1.8" stroke="${color}" points="${s.map((q,n)=>(step&&n?X(n)+","+Y(s[n-1][axis])+" ":"")+X(n)+","+Y(q[axis])).join(" ")}"/>`;
  plot.innerHTML=bar(60)+bar(120)+[-34,0,34].map(q=>line(X(0),Y(q),X(180),Y(q),"#abbdbf",q?"4 3":"")+text(13,Y(q)+4,q)).join("")+
    [0,60,120,180].map(n=>text(X(n),h-5,n===60?"Expiry":(n-60)*1000/120)).join("")+
    series(v.u,true,"#b55a1e")+series(v.q,false,"#00756d")+line(X(i),0,X(i),h-22,"#152936")+
    `<circle cx="${X(i)}" cy="${Y(v.q[i][axis])}" r="3" fill="#005653"/>`;
 }
}
for(const k of ["case","role","axis"])id(k).onchange=draw;
id("cursor").oninput=draw;
window.onresize=draw;
draw();
</script></html>
"""


if __name__ == "__main__":
    html = content()
    dest = panel.ROOT/"response.html"
    if dest.exists():
        assert dest.read_text() == html
    else:
        dest.write_text(html)
