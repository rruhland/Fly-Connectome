"""Standalone inspection of permission, public onset, receipts and first contact."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import gzip
import json

ROOT = Path("artifacts/cl2142_first_rise")
ROLES = ("carry","at","after50","after100","after150","after200","descent","turn","old","old_turn")


def item(row,cue):
    impact = row["impacts"]
    assert impact and cue
    t,v,h = impact[0]
    moves = row["record"]["exchanges"]
    ack = next((z["ack"] for z in moves if any(z["request"])),None)
    q = next((z["sampled"] for z in moves if z["q"][:5]!=row["record"]["home"]),None)
    second = impact[1][0] if len(impact)>1 else None
    def ms(x):
        return round(1000.*x,2) if x is not None else None
    return [cue[1],ms(row["start"]),ms(ack),ms(q),ms(t),ms(second),
            ms(row["until"]),ms(v),ms(h),row["power"],row["end"]]


def payload():
    data,details = {},{}
    for label in ("ordinary","higher"):
        stats = json.loads((ROOT/f"{label}.json").read_bytes())
        records = {k:[] for k in ROLES}
        for i in range(8):
            path = ROOT/f"{label}-{i}.json.gz"
            assert stats["pins"][str(path)]==sha256(path.read_bytes()).hexdigest()
            for trial in json.load(gzip.open(path))["trials"]:
                for k in ROLES:
                    entry = trial["roles"][k]
                    row = trial["paths"][entry["index"]]
                    records[k].append(item(row,entry["cue"]))
        evidence = {}
        for k,rows in records.items():
            assert [r[9] for r in rows]==stats["stats"][k]["sequence"]
            split = {}
            for cue in set(r[0] for r in rows):
                subset = [r for r in rows if r[0]==cue]
                absent = [r for r in subset if r[5] is None]
                split[cue] = dict(n=len(subset),missing=len(absent),
                                  reasons=Counter(r[10] for r in absent),
                                  early=sum(r[6]<500. for r in absent),
                                  outcomes=[sum(r[9]>=n for r in subset) for n in (1,2,3)])
            evidence[k] = split
        data[label] = records
        details[label] = evidence
    return data,details


HTML = r"""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The first two contacts · CL2142</title>
<style>
*{box-sizing:border-box}body{font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums;color:#102f37;background:#f3f3ee;margin:0}
main{max-width:1010px;margin:auto;padding:32px 4%}header{color:#086860;letter-spacing:.07em;font:600 13px monospace}
h1{margin:6px 0;font-size:clamp(1.7rem,4vw,2.4rem)}p{margin:0 0 1em}h2{font-size:1.1rem;margin:0}
small,.sub{font-size:.84rem;color:#47616a}.controls{display:flex;align-items:end;gap:12px;flex-wrap:wrap}
select{font:inherit;border:1px solid #afbfbe;padding:7px 22px 7px 9px;border-radius:5px;background:white;color:inherit;margin-top:3px;display:block}
label{font-size:.87rem}article{background:white;border:1px solid #dbe0dd;border-radius:10px;padding:16px;margin:12px 0}
#map{display:grid;grid-template-columns:repeat(16,1fr);gap:5px;margin-top:10px}
button{background:#e8efed;color:#385055;font-size:14px;border:0;border-radius:4px;cursor:pointer;min-height:31px}
button[data-n="1"]{background:#aedcce;color:#08443b}button[data-n="2"]{background:#037268;color:white}
button[data-n="3"]{background:#19475d;color:white}
button[aria-pressed=true]{outline:3px solid #be521d;outline-offset:1px}
#outcome{font-weight:650;margin-left:auto}#attempt{font-size:1.1rem}
svg{display:block;width:100%;height:137px}.row{border-bottom:1px solid #e4e8e7;margin-bottom:12px;padding-bottom:12px}
.row:last-child{margin:0;border:0;padding:0}#detail{padding:4px 0 0}
.mark{color:#007466;font-weight:700}.key{margin:8px 0 12px;display:flex;flex-wrap:wrap;gap:5px 15px;font-size:.85rem}
@media(max-width:665px){main{padding:18px 11px}article{padding:12px}#map{grid-template-columns:repeat(8,1fr)}
.controls{gap:9px}#outcome{margin-left:0}.row{font-size:14px}.key{font-size:.78rem;gap:4px 10px}}
</style>
<main><header>CL2142 &nbsp; / &nbsp; OFFLINE SIMULATION &nbsp; / &nbsp; 8·4</header>
<h1>The first two contacts</h1>
<p>Compare the same drop with a different start. Only the first row uses the selected permission window. The others assume prior permission. A camera signal cannot establish clearance.</p>
<div class="controls">
<label>Drop height<select id="height"><option value="ordinary">Ordinary</option><option value="higher">Higher</option></select></label>
<label>Permission to start<select id="gate"><option value="carry">Already granted</option><option value="at">At release</option><option value="after50">After 50 ms</option><option value="after100">After 100 ms</option><option value="after150">After 150 ms</option><option value="after200">After 200 ms</option></select></label>
<label>Compare with<select id="compare"><option value="old_turn">Previous · upturn</option><option value="old">Previous · linked</option><option value="turn">Learned · upturn</option></select></label>
</div>
<article><div class="controls"><h2>Consecutive powered returns</h2><div id="outcome"></div></div>
<div class="sub">Each cell selects one drop for the linked player. Groups of eight share an installation. The score begins at contact two.</div><div id="map"></div></article>
<article><div class="controls"><h2 id="attempt"></h2><div class="sub">Milliseconds from modeled release</div></div>
<div class="key"><span class="mark">● Accepted cue</span><span style="color:#834ba3">◆ First changed target acknowledged</span><span style="color:#3771aa">▲ Encoder change</span><span style="color:#ae4612">┃ Contact</span><span>▮ End</span></div>
<div id="detail"></div></article>
<p class="sub">Each line runs through 800 ms. The shaded interval shows active control. Contact marks only appear for observed simulation outcomes through expiry, and only for the first two contacts. The reported speed and rise refer to the first impact. A return needs an upward local speed over 50 mm/s with at least 45 mm of simultaneous rise and clearance.</p>
<p class="sub">The linked estimate can use a prior wrist observation when the side camera lacks an earlier position. Paired descent needs side velocity and a recent wrist motion. Both fall back to an upturn. All snapshots are simulated. No live controls.</p></main>
<script>
const scenes=__SCENES__, el=s=>document.getElementById(s), value=s=>el(s).value;
let chosen=0;
function chart(row,name) {
 const [cue,t,ack,q,h1,h2,end,v,h,total,stop]=row;
 const width=Math.max(210,el('detail').clientWidth), x=t=>13+t*(width-28)/800;
 const time=t=>t==null?'—':Math.round(t)+' ms';
 const relative=t=>t==null?'unavailable':Math.round(Math.abs(t-h1))+' ms '+(t<h1?'before':'after');
 let s='<svg role="img" aria-label="Event times for '+name+'" viewBox="0 0 '+width+' 137">';
 for(let k=0;k<=800;k+=width<450?200:100) s+='<path stroke="#e2e6e6" d="M'+x(k)+' 9 V108"/><text font-size="12" fill="#587179" x="'+x(k)+'" y="128" text-anchor="middle">'+k+'</text>';
 s+='<rect x="'+x(t)+'" y="18" height="83" width="'+(x(Math.min(800,end))-x(t))+'" fill="#e5f2ed" opacity=".77"/>';
 for(const [i,a,color] of [[0,h1,'#ae4612'],[1,h2,'#ae4612'],[2,end,'#334b53']]) if(a!==null&&a<=800)
 s+='<line x1="'+x(a)+'" y1="17" x2="'+x(a)+'" y2="104" stroke="'+color+'" stroke-width="'+(i===2?4:2)+'"/><text fill="'+color+'" x="'+x(a)+'" y="13" font-size="11" text-anchor="middle">'+(i<2?i+1:'')+'</text>';
 const flip=u=>x(u)>width-46||[h1,h2,end].some(t=>t!==null&&x(t)>x(u)&&x(t)-x(u)<34);
 for(const [u,y,col,symbol] of [[t,33,'#007466','●'],[ack,62,'#834ba3','◆'],[q,91,'#3771aa','▲']]) if(u!==null&&u<=800)
 s+='<text x="'+x(u)+'" y="'+(y+5)+'" font-size="16" fill="'+col+'" text-anchor="middle">'+symbol+'</text><text x="'+(x(u)+(flip(u)?-10:10))+'" y="'+(y+4)+'" text-anchor="'+(flip(u)?'end':'start')+'" font-size="12" paint-order="stroke" stroke="#fff" stroke-width="2" fill="'+col+'">'+Math.round(u)+'</text>';
 s+='</svg>';
 return '<div class="row"><strong>'+name+' · '+total+(total===1?' powered return':' powered returns')+'</strong> <span class="sub">· '+cue+' cue</span>'+s+
 '<div>First impact at <b>'+time(h1)+'</b> · '+Math.round(v)+' mm/s · '+Math.round(h)+' mm rise and clearance</div><div class="sub">First acknowledgment '+relative(ack)+' contact one. '+stop+' at '+time(end)+'.</div></div>';
}
function draw(){
 const cases=scenes[value('height')], first=cases[value('gate')];
 const n=k=>first.filter(r=>r[9]>=k).length;
 el('outcome').textContent=n(1)+' openings · '+n(2)+' pairs · '+n(3)+(n(3)===1?' triple':' triples');
 if(!el('map').children.length) first.forEach((row,index)=>{
   let b=document.createElement('button');b.addEventListener('click',()=>{chosen=index;draw()});el('map').appendChild(b);
 });
 [...el('map').children].forEach((b,i)=>{
  b.dataset.n=b.textContent=first[i][9];b.title='Installation '+(1+Math.floor(i/8))+' · offer '+(i%8+1);
  b.setAttribute('aria-label',b.title+' · '+b.textContent+' powered');b.setAttribute('aria-pressed',String(i===chosen));
 });
 el('attempt').textContent=el('map').children[chosen].title;
 el('detail').innerHTML=chart(first[chosen],'Learned · linked')+chart(cases.descent[chosen],'Learned · paired')+
 chart(cases[value('compare')][chosen],el('compare').selectedOptions[0].textContent);
}
document.querySelectorAll('select').forEach(s=>s.onchange=draw);window.addEventListener('resize',draw);draw();
</script></html>
"""


def write():
    data,details = payload()
    text = HTML.replace("__SCENES__",json.dumps(data,separators=(",",":"),allow_nan=False))
    (ROOT/"timing.html").write_text(text)
    print(json.dumps({k:details[k]["carry"] for k in details},indent=2))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    write()
