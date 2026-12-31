"""Produce a read-only, self-contained timeline from the CL2129 simulations."""
import json
from pathlib import Path
import sys
from time import process_time

from .field_proof129_score import (ROOT, ROOMS, active, pilot, reader, verify)


def packets(r):
    data=r["record"]
    activation=r["start"]
    home=data["home"]
    reads=[]
    steps=reader.parse(data).steps
    for j, step in enumerate(steps):
        o=step.observation
        t=o.time+data["exchanges"][0]["sampled"]
        if t < -.05:
            continue
        positions=active.base.counts(o.q,home)
        target=active.base.counts(step.receipt.issued if step.receipt else o.ref,home)
        assert positions[0]==positions[-1]==target[0]==target[-1]==0
        ack=round(data["exchanges"][j]["ack"]*1000.,2) if step.receipt else None
        visible=[]
        for f in o.frames:
            if f.ball and f.face:
                visible.append(round((f.face[1]-f.ball[1])*76./o.blade[2]-26.,1))
        reads.append([round(1000*t,2),ack,*positions[1:4],*target[1:4],*visible])
    hits=[[round(1000*h[3],2),round(1000*h[0],1),round(1000*v[1],2),
           int(h[0]>.05 and v[1]>=.045)] for h,v in zip(r["hits"],r["heights"],strict=True)]
    return dict(reads=reads,hits=hits,ev=next((label for (label,_,_),a in
        zip(r["timings"],data["exchanges"]) if a["sampled"]==activation),None),
        cue=None if activation is None else round(1000*activation,2),after=r["after"]["count"],
        before=r["before"]["count"],stop=round(r["until"]*1000.,2),reason=r["end"],
        coast=round(r["held"],1),power=r["power"])


def build(rooms=ROOMS):
    recordings=[]
    for i,(_,idx,_) in enumerate(rooms):
        params=pilot.source.play.practice.prepare("mjpg-same",idx)[0]
        groups=pilot.load(f"play-{i}")["groups"]
        result={}
        for k,rows in groups.items():
            for p,r in zip(params,rows,strict=True):
                verify.restore(p,r)
            result[k]=[packets(r) for r in rows]
        recordings.append(result)
    text=Path(__file__).with_suffix(".html").read_text()
    packed=json.dumps(recordings,allow_nan=False,sort_keys=True,separators=(",",":"))
    assert "</" not in packed and text.count("/* DATA */")==1
    return text.replace("/* DATA */",packed).encode()


if __name__=="__main__":
    if not __debug__:
        raise ValueError("Assertions required")
    start=process_time()
    doc=build()
    target=ROOT/"timing.html"
    if sys.argv[1:]==["--record"]:
        with target.open("xb") as f:
            f.write(doc)
    assert target.read_bytes()==doc
    print(round(process_time()-start,2))
