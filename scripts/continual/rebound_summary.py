"""Generate a setup-by-setup paired comparison of the locked steady histories."""
from html import escape

import numpy as np

from . import rebound_error_report as report

ROOT = report.s.ROOT
LABELS = ("Desk, weak","Desk, elastic","Desk, extra delay","Desk, damped",
          "Historical, soft","Historical, ordinary","Blended response","Quick")


def changes(data):
    groups = report.s.panel.GROUPS
    labels = [w["group"] for w in data["worlds"]]
    assert tuple(labels)==groups*13
    assert all(w["shifted"][0]==(i//8 in (2,5,8,11)) for i,w in enumerate(data["worlds"]))
    x,y = [report.tally(data["games"][k]) for k in ("carry","reset")]
    assert (x[:,0]==y[:,0]).all()
    count = lambda a:a.sum(axis=1).reshape(-1,8).T
    triples = count((x>=3).astype(int))-count((y>=3).astype(int))
    return count(x-y),triples


def color(v):
    source = np.array([241,244,246])
    target = np.array([10,95,128] if v>0 else [173,67,31])
    t = min(abs(v)/6.,1.)**.72
    return "#%02x%02x%02x" % tuple(np.rint(source+t*(target-source)).astype(int))


def render(data):
    powers,triples = changes(data)
    ink = "#152b3b"
    weak = "#526a76"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1070" height="564" viewBox="0 0 1070 564" role="img" aria-labelledby="title alt">',
           '<title id="title">Learning versus resetting on every release</title>',
           '<desc id="alt">One square per setup shows the difference in powered returns over six drops. Blue means more, orange means fewer. The last columns give the sum and change in triples by response family.</desc>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']
    def text(x,y,value,size=14,fill=ink,align="start",bold=False):
        k = "bold" if bold else "normal"
        out.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" text-anchor="{align}" font-weight="{k}">{escape(str(value))}</text>')
    def rect(x,y,w,h,fill):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}"/>')
    def signed(v):
        return f"+{v}" if v>0 else f"−{-v}" if v<0 else "0"
    text(28,37,"Updating the motor between drops",25,bold=True)
    text(28,65,"Each square shows the change in powered returns on six releases from rest, compared with resetting every time.",15,weak)
    text(28,95,"104 simulated setups",14,weak,bold=True)
    for x,v,label in ((264,5,"More"),(356,0,"Same"),(454,-5,"Fewer")):
        rect(x,80,18,18,color(v))
        text(x+25,95,label,14,weak)
    text(1028,95,"*  Changed camera rig",14,weak,align="end")
    text(28,134,"Arm and contact",14,bold=True)
    for i in range(13):
        label = str(i+1)+("*" if i in (2,5,8,11) else "")
        text(245+46*i,134,label,13,weak,"middle",True)
    text(894,134,"Returns",14,align="middle",bold=True)
    text(989,134,"Triples",14,align="middle",bold=True)
    for j,(a,b) in enumerate(zip(powers,triples,strict=True)):
        y = 146+42*j+(12 if j>=4 else 0)
        text(28,y+24,LABELS[j],15)
        for i,v in enumerate(a):
            x = 245+46*i
            rect(x-21,y,42,38,color(v))
            text(x,y+24,signed(v),14,"#ffffff" if abs(v)>=4 else ink,"middle",bool(v))
        for x,value in ((894,a.sum()),(989,b.sum())):
            text(x,y+24,signed(value),16,"#0a5f80" if value>0 else "#ad431f" if value<0 else weak,"middle",True)
    text(28,521,"Columns 1–13 are different setups within each row. Color intensity stops increasing at six returns gained or lost.",14,weak)
    text(28,545,"Triples count releases with at least three consecutive powered returns after the initial collision.",14,weak)
    return "\n".join([*out,'</g></svg>',''])


if __name__=="__main__":
    image = render(report.read(ROOT/"steady.json.gz"))
    with (ROOT/"histories.svg").open("x") as stream:
        stream.write(image)
