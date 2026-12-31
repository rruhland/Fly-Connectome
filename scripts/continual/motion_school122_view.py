"""Self-contained public movement viewer and historical practice replay. No network."""
import csv
from statistics import median
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import motion_school122_panel as panel
from .motion_school122_panel import ROOT, sim, fit
from . import motion_school122_review as offline


def traces():
    def rows(name):
        return list(csv.DictReader(sim.blob(sim.SOURCE+name+".csv").decode().splitlines()))
    cases = rows("attempts")
    readings = rows("readings")
    mirror, fixed = fit.start("table"), fit.start("table")
    result = []
    choice = 0
    for case, tape in zip(cases, fit.records(), strict=True):
        # This independent recording review excludes *all three* interrupted
        # movements from practice, even in the earlier monitoring period.
        act = int(case["id"])
        docs = [r for r in readings if int(r["id"]) == act]
        assert len(docs) == len(tape.sampled)
        learn = case["end"] == "Optical stream expired"
        frozen = fixed.measure(tape, learn=False)
        estimated = mirror.measure(tape, learn=learn)
        clocks = np.array(tape.sampled)*1000.
        dt = np.array(tape.acknowledged)*1000.-clocks[:-1]
        planned = np.maximum(clocks[:-1]+1000./30., 1000.*np.array(tape.acknowledged))
        assert np.all(planned > clocks[:-1])
        def error(pred):
            return abs(np.asarray(tape.positions[1:])-np.asarray(pred)).mean(axis=0).tolist()
        scores = panel.rehearse(mirror) if learn else None
        next_choice = int(np.argmax(scores)) if scores else choice
        result.append(dict(id=act, build=int(case["build"]), status=case["end"],
            sampled=clocks.tolist(), ack=(np.array(tape.acknowledged)*1000.).tolist(),
            horizon=planned.tolist(), q=tape.positions, target=tape.issued, frozen=frozen, estimate=estimated,
            forecast_error=error(estimated), baseline_error=error(frozen), median_ack=median(dt),
            wrote=[int(d["wrote"]) for d in docs[:-1]], before=choice, after=next_choice, scores=scores))
        choice = next_choice
    assert len(result) == 18
    return result


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SO-101 · Measured movement and practice</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f8f7f3;color:#162d38;font:16px/1.5 system-ui,sans-serif}
main{max-width:1110px;padding:34px 30px 26px;margin:auto}h1{font-size:clamp(25px,4vw,40px);letter-spacing:-.045em;margin:5px 0}
.eyebrow{font-size:12px;font-weight:750;letter-spacing:.14em;color:#096f64}p{margin:3px 0 15px}
nav,header,.legend,.info,.numerics{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center}
nav{margin:25px 0 16px;padding:16px 0;border-top:1px solid #ccd5d1;border-bottom:1px solid #ccd5d1}
select,button{font:inherit;color:inherit;background:white;border:1px solid #bac9c6;border-radius:5px;padding:6px 11px}
button{cursor:pointer}button:disabled{opacity:.35;cursor:default}label{font-size:14px;font-weight:600}
nav span{margin-left:auto;font-size:14px}#plot{background:white;width:100%;display:block;touch-action:pan-y}
b,output,svg,select{font-variant-numeric:tabular-nums}.metric{font-size:13px;min-width:170px}.metric b{display:block;font-size:26px;letter-spacing:-.03em}
.legend{font-size:13px;gap:8px 19px;margin:22px 0 9px}.key{display:inline-block;width:21px;border-bottom:3px solid;margin-right:6px;vertical-align:middle}
#cursor{width:100%;accent-color:#086e64;margin:10px 0}.numerics{font:14px/1.6 ui-monospace,monospace;background:#e6efeb;padding:12px 15px;gap:7px 20px}
article{border-top:1px solid #cad3d0;padding-top:16px;margin-top:20px;display:grid;grid-template-columns:1fr 1fr;gap:30px}
h2{font-size:20px;margin:0 0 9px}article p,footer{font-size:14px;color:#3d555a}
.bar{display:grid;grid-template-columns:126px 1fr 45px;align-items:center;gap:9px;font-size:13px;margin:4px 0}
.bar i{height:9px;background:#b6c8c7}.best i{background:#047b68}.best{font-weight:700}footer{margin-top:18px}
a{color:#05645c}#info{font-size:14px}.scroller{overflow-x:auto}
@media(max-width:650px){main{padding:18px 15px}.metric{min-width:125px}.metric b{font-size:22px}nav span{margin-left:0}article{grid-template-columns:1fr}nav{gap:10px 14px}}
</style>
<main>
<div class="eyebrow">SO-101 &nbsp; / &nbsp; DESK 65 &nbsp; / &nbsp; OFFLINE REPLAY</div>
<h1>How closely did the simulator follow the arm?</h1>
<p>Compare the movement recorded on the arm with forecasts made from earlier commands.</p>
<nav>
<label>Recording &nbsp;<select id="case"></select></label>
<div><button id="prev" aria-label="Previous recording">←</button> <button id="next" aria-label="Next recording">→</button></div>
<label>Joint &nbsp;<select id="axis"><option>Shoulder</option><option>Elbow</option><option>Wrist pitch</option></select></label>
<span id="status"></span></nav>
<header>
<div class="metric">Mean forecast error<b id="err"></b></div>
<div class="metric">Frozen table error<b id="base"></b></div>
<div class="metric">Median time to receipt<b id="delay"></b></div>
<div class="metric">Measured intervals<b id="samples"></b></div>
</header>
<div class="legend"><span><i class="key" style="color:#132f5a"></i>Measured</span>
<span><i class="key" style="color:#008675"></i>Learned from earlier motion</span>
<span><i class="key" style="color:#bc583a;border-bottom-style:dashed"></i>Frozen at table</span>
<span><i class="key" style="color:#747d8b"></i>Acknowledged target</span></div>
<div class="scroller"><svg id="plot" viewBox="0 0 1000 305" role="img" aria-label="Relative joint displacement by elapsed time"></svg></div>
<input id="cursor" type="range" aria-label="Measured interval" min="0" value="4">
<div id="readout" class="numerics" aria-live="polite"></div>
<p id="info"></p>
<article><div><h2>Practice after this recording</h2><p id="choice"></p>
<p>Each completed movement updates a model of how the arm responds. Seven sets of feedback weights then play 96 separate virtual drops each. Higher scores favor repeated powered returns and lower movement cost.</p>
<p>The practice choice had no effect on these recorded movements. An interrupted attempt contributes no update in this review.</p></div>
<div><h2>Virtual practice scores</h2><div id="rank"></div></div></article>
<footer>All positions are relative to the first reading, in nominal encoder counts. Each forecast uses acknowledged targets through the preceding interval and a 33.33 ms prediction horizon. The comparison uses the next measured reading, which can occur slightly earlier or later. Lines connect samples for readability. The last issued target has no measured endpoint and is omitted. These traces cannot establish ball contact, a safe stop or readiness for physical use.
<p style="margin-top:9px"><a href="https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65">Public Desk 65 records</a> · <a href="README.md">CL2122 study</a></p></footer>
</main>
<script>
const rows=__DATA__,names=['Original','Table','Earlier desk','Slower response','Faster response','Coupled','Later receipt'];
const by=id=>document.getElementById(id), num=n=>n.toFixed(2), ms=n=>n.toFixed(1)+' ms';
const c=by('case'),a=by('axis'),r=by('cursor'),svg=by('plot');
rows.forEach((d,i)=>c.add(new Option('#'+d.id,i)));c.value='11';
let xscale=1, width=1000;
function draw(){
 const i=+c.value,d=rows[i],j=a.selectedIndex;
 width=Math.max(270,Math.min(1000,svg.parentElement.clientWidth));
 svg.setAttribute('viewBox','0 0 '+width+' 305');
 by('prev').disabled=i===0; by('next').disabled=i===rows.length-1;
 by('status').textContent='Reactive '+d.build+' · '+d.status;
 by('err').textContent=num(d.forecast_error[j])+' counts';
 by('base').textContent=num(d.baseline_error[j])+' counts';
 by('delay').textContent=num(d.median_ack)+' ms';
 by('samples').textContent=d.ack.length;
 r.max=d.ack.length-1;
 const span=Math.max(d.sampled.at(-1),d.horizon.at(-1)),all=[...d.q,...d.target,...d.frozen,...d.estimate].map(y=>y[j]);
 const high=5*Math.ceil((Math.max(...all)+2)/5),low=5*Math.floor((Math.min(...all)-2)/5);
 const x=t=>42+t*(width-82)/span,y=v=>22+242*(high-v)/(high-low);
 xscale=span/(width-82);
 const line=(u,v,z,w,color,width=1)=>'<line x1="'+u+'" x2="'+z+'" y1="'+v+'" y2="'+w+'" stroke="'+color+'" stroke-width="'+width+'"/>';
 const label=(u,v,s)=>'<text x="'+u+'" y="'+v+'" fill="#486269" text-anchor="middle" font-size="13">'+s+'</text>';
 let plot='';
 for(let n=low;n<=high;n+=high-low>45?10:5)plot+=line(42,y(n),width-40,y(n),n?'#e4ebe8':'#a6b7b6')+label(20,y(n)+4,n);
 for(let tick=0;tick<=span;tick+=width<480?200:100)plot+=label(x(tick),286,tick);
 plot+=label(width-15,286,'ms');
 let path='M42 '+y(0);
 d.ack.forEach((t,k)=>path+=' H'+x(t)+' V'+y(d.target[k][j]));
 plot+='<path d="'+path+' H'+x(d.sampled.at(-1))+'" fill="none" stroke="#747d8b" stroke-width="1.8"/>';
 function trace(t,v,color,dash){
 let pts=t.map((s,k)=>[x(s),y(v[k][j])]);
 return '<polyline fill="none" stroke="'+color+'" stroke-width="2.4" stroke-dasharray="'+dash+'" points="'+pts.join(' ')+'"/>'+pts.map(([u,w])=>'<circle cx="'+u+'" cy="'+w+'" fill="'+color+'" r="2.9"/>').join('');
 }
 plot+=trace(d.horizon,d.frozen,'#bc583a','5 5')+trace(d.horizon,d.estimate,'#008675','none')+trace(d.sampled,d.q,'#132f5a','none');
 const z=+r.value;
 plot+=line(x(d.sampled[z+1]),13,x(d.sampled[z+1]),265,'#133747',1.1);
 plot+='<circle cx="'+x(d.sampled[z+1])+'" cy="'+y(d.q[z+1][j])+'" r="5.5" fill="#132f5a" stroke="white" stroke-width="2"/>';
 svg.innerHTML=plot;
 by('readout').innerHTML=['Read '+ms(d.sampled[z+1]),'Measured '+d.q[z+1][j],'Forecast '+num(d.estimate[z][j]),'Frozen '+num(d.frozen[z][j]),'Target '+d.target[z][j]].map(v=>'<span>'+v+'</span>').join('');
 by('info').textContent='After the read at '+ms(d.sampled[z])+', the target was '+(d.wrote[z]?'written':'retained')+' at '+ms(d.ack[z])+'. The forecast was for '+ms(d.horizon[z])+'.';
 by('choice').textContent=d.scores?'The best practice score went to “'+names[d.after]+'”. '+(d.before===d.after?'The choice stayed the same.':'The previous choice was “'+names[d.before]+'”.'):'The timing interruption ended practice. The previous choice remained “'+names[d.before]+'”.';
 by('rank').innerHTML=d.scores?d.scores.map((s,k)=>'<div class="bar '+(k===d.after?'best':'')+'"><span>'+names[k]+'</span><i style="width:'+Math.max(0,100*s/Math.max(...d.scores))+'%"></i><output>'+num(s)+'</output></div>').join(''):'No virtual trials for this recording.';
}
by('prev').onclick=()=>{c.selectedIndex--;draw()};by('next').onclick=()=>{c.selectedIndex++;draw()};
c.onchange=a.onchange=r.oninput=draw;window.addEventListener('resize',draw);
svg.onpointermove=e=>{
 const d=rows[+c.value],b=svg.getBoundingClientRect(),t=((e.clientX-b.left)*width/b.width-42)*xscale;
 let ix=0;
 for(let i=1;i<d.sampled.length-1;i++)if(Math.abs(t-d.sampled[i+1])<Math.abs(t-d.sampled[ix+1]))ix=i;
 if(+r.value!==ix){r.value=ix;draw()}
};
draw();
</script></html>
"""


def main():
    timer = process_time()
    trace = traces()
    encoded = json.dumps(trace, allow_nan=False, separators=(",", ":"))
    if "<" in encoded:
        raise ValueError("unexpected markup")
    content = PAGE.replace("__DATA__", encoded).encode()
    path = ROOT/"recordings.html"
    if not path.exists():
        path.write_bytes(content)
    assert path.read_bytes() == content
    example = Path("artifacts/cl1952_field_receipts/example")
    copies = [example/f"{i:03d}.json" for i in range(1, 4)]
    data = dict(original=offline.demo(),
                examples=offline.report(offline.copies(example, [p.name for p in copies])))
    sources = {Path(__file__), Path(offline.__file__), *copies, panel.prior.ROOT/"proxy-0.json.gz", path}
    fit.write(ROOT/"review.json", dict(**data, cpu=process_time()-timer, files=fit.pin(sources),
                                       pins=panel.pins()))


if __name__ == "__main__":
    main()
