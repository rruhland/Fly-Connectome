"""Counterfactual longer falls. No assistance or changes to the deployed motor."""
from pathlib import Path
from time import process_time
import numpy as np

from . import impact_window99 as teacher
from .impact_window99 import trial,play,delivery,c,previous

ROOT=Path("artifacts/cl2104_release_energy")
PLAN=ROOT/"PROTOCOL.md"
ORIGINAL=previous.ROOT/"shared-0.json.gz"
H=(0,80,160,240)
ROLES=("carry","frozen")


def adjust(records,height):
    out=np.array(records,copy=True)
    if height not in H or not np.isfinite(out).all() or np.any(out[:,120]!=0.):
        raise ValueError("Expected a still vertical release and a registered height")
    out[:,117]+=height*.001
    return out


def source(i,height):
    p,k,view,model=previous.source("shared",i)
    return adjust(p,height),k,view,model


def player(key):
    return play.live.prior.player("curve")


def learn(a,key,signal):
    if key=="carry":
        a.update(signal)
    elif key!="frozen":
        raise ValueError(key)


def perform(i,p,k,view,model,weights):
    agents={key:player(key) for key in ROLES}
    with trial.exchange(model["delay"]):
        for j,x in enumerate(p):
            records={}
            for key,a in agents.items():
                before=a.save()
                motor=play.player(a,weights,np.zeros(3))
                row,received=trial.play_one(x,k,view(j),np.zeros(3),model,motor)
                learn(a,key,received)
                records[key]=dict(row,i=i,j=j,before=before,after=a.save())
            if not j:
                assert records["carry"]["command"]==records["frozen"]["command"]
            yield records


def save(src,h):
    t=process_time()
    weights=previous.app.weights()[1]
    groups={k:[] for k in ROLES}
    heights=[]
    for i in range(8):
        p,k,view,model=source(i,h)
        for j,r in enumerate(perform(i,p,k,view,model,weights)):
            opening=teacher.origin(p[j],k,model,0).start[0]
            gap=opening[14]-opening[8]-.026
            assert abs(gap-p[j,117]+.026)<.004
            heights.append(gap)
            if h==0:
                q=src["groups"]["neutral"][8*i+j]
                assert r["carry"]["command"]==q["command"]
                assert r["carry"]["combined"]==q["combined"]
            for key in ROLES:
                groups[key].append(r[key])
        print(h,i,[(key,sum(v["active"] for v in rows),
              [sum(v["combined"]>=j for v in rows) for j in (1,2,3,4)]) for key,rows in groups.items()],
              round(process_time()-t,2),flush=True)
    files={Path(__file__),PLAN,ORIGINAL,Path(previous.__file__),Path(teacher.__file__),
                  Path(trial.__file__),*map(Path,src["pins"])}
    delivery.store(ROOT/f"height-{h}.json.gz",dict(groups=groups,height=h,gaps=heights,
                                cpu=process_time()-t,pins=delivery.pins(files)))


def main():
    src=delivery.read(ORIGINAL)
    assert delivery.pins(map(Path,src["pins"]))==src["pins"]
    for h in H:
        save(src,h)


if __name__=="__main__":
    main()
