"""Post hoc, physical loss analysis from reissued movements."""
from collections import Counter
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import sustain75_live as session
from .sustain75_live import ROOT,delivery,sample


def classify(r,body,earned):
    if not r["active"]:
        return "waiting"
    if r["combined"]>earned:
        return "win"
    at=earned+1
    if len(r["clearance"])>at:
        if r["hits"][at][0]<=.05:
            return "speed"
        return "height"
    if len(r["hits"])>at:
        return "after_expiry"
    lost=np.flatnonzero(body[:,19]==0.)
    if not len(lost):
        return "horizon"
    row=body[lost[0]]
    before="early" if row[0]<=r["end"]/30 else "late"
    rel=row[12:15]-row[6:9]
    normal=row[9:12]
    off=rel-normal*np.dot(rel,normal)
    if np.linalg.norm(off)<=.076:
        return before+"_other"
    axis="y+" if off[1]>.076 else "y-" if off[1]<-.076 else "other"
    return before+"_edge_"+axis


def run():
    t=process_time()
    files={ROOT/"LOSS.md",Path(__file__),Path(session.__file__)}
    groups={}
    for panel in session.PANELS:
        src=ROOT/(panel+".json.gz")
        files.add(src)
        rows=delivery.read(src)["groups"]
        for i in range(session.PANELS[panel]):
            sub="desk" if panel=="proxy-same" else "mixed" if i<16 else "favorable"
            report=groups.setdefault(sub,{})
            p,_,kernel=session.prepare(panel,i)
            for key in ("carry","frozen","independent","older","older_frozen"):
                stats=report.setdefault(key,[Counter(),Counter(),Counter()])
                records=[r for r in rows[key] if r["i"]==i]
                court=delivery.sim.Court(p,kernel)
                dense=court.advance(np.array([r["command"] for r in records],float),dense=True)
                for r,b in zip(records,dense,strict=True):
                    assert sample.dev.c.contacts(b).tolist()==r["hits"]
                    for n in range(min(3,r["combined"]+1)):
                        stats[n][classify(r,b.reshape(-1,26),n)]+=1
    for sub,report in groups.items():
        print(sub,{k:list(map(dict,v[:2])) for k,v in report.items()},flush=True)
    with (ROOT/"loss.json").open("x") as f:
        json.dump(dict(groups=groups,pins=delivery.pins(files),cpu=process_time()-t),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
