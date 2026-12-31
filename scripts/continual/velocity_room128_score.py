"""Motion, original expiry and stability of the simulated timing opportunity."""
from collections import defaultdict
from pathlib import Path
from time import process_time
import csv
import json

import numpy as np

from . import grip_cycle115_score as prior,velocity_room128 as app,ready_clock92_stream as archive
from .velocity_room128 import ROOT,HEIGHTS,MODES,lab,c,delivery,play,source,HORIZON

OUT=ROOT/"summary.json"
DETAIL=ROOT/"rows.json.gz"


def recorded():
    name=archive.SOURCE+"readings.csv"
    groups=defaultdict(list)
    for row in csv.DictReader(archive.blob(name).decode().splitlines()):
        if 51<=int(row["id"])<=58:
            groups[int(row["id"])].append(row)
    assert sum(map(len,groups.values()))==205
    result={}
    for mode in ("cmd","enc"):
        openings=[]
        later=[]
        for rows in groups.values():
            v=np.array([[float(r[mode+"_"+k+"_deg"]) for k in ("shoulder","elbow","wrist")]
                for r in rows])*4096./360.
            if mode=="cmd":
                openings.append(abs(v[0]))
            else:
                openings.append(abs(v[1]-v[0]))
            later.append(abs(np.diff(v,axis=0)))
        x,y=np.stack(openings),np.concatenate(later)
        def pack(a):
            return dict(quantiles=np.percentile(a,[50,90,100],axis=0).tolist(),
                    more_than_eight=int((a.max(axis=1)>8.1).sum()),
                    more_than_twelve=int((a.max(axis=1)>12.1).sum()),n=len(a))
        result[mode]=dict(opening=pack(x),all_differences=pack(y))
    return result,archive.reader.PIN+":"+name


def grade(a):
    hits=c.contacts(a)
    clearance=play.lift.common_heights(a,c)
    return [play.lift.streak(hits,clearance,h) for h in (.045,.050,.025)]


def inspect(p,k,model,row,u,claim):
    # Hold throughout each comparison after the last nonzero increment.
    v=np.vstack([u,np.repeat(u[-1:],15,axis=0)])
    t=int(np.flatnonzero(np.diff(u,axis=0).any(axis=1)).max(initial=row["start"]-1)+2)
    end=row["end"]
    assert 1<=t<=HORIZON
    dense=lab.run(p,k,model,"desk_pitch",v)
    np.testing.assert_array_equal(dense,prior.evaluate(p,k,model,"desk_pitch",v))
    full=grade(dense[:,:HORIZON])
    assert full[0]>=claim
    if not row["active"]:
        assert not u.any() and full[0]==0
    speed=prior.detail(dense,u,t)
    delay=dict(model,delay=model["delay"]+.005)
    lagged=lab.run(p,k,delay,"desk_pitch",u)
    # A purely diagnostic clipping of the original window, before any new
    # observations are considered. No use of the caps to move a real joint.
    h=dense[:,:HORIZON]
    return dict(**speed,stop=t,expiry=end,full=full,original=grade(dense[:,:end]),
       sixty=grade(dense[:,:60]),lag=grade(lagged),lag_original=grade(lagged[:,:end]),
       lag_sixty=grade(lagged[:,:60]),stopped=grade(h[:,:t]),
       time=c.contacts(h)[:,3].tolist(),speed=c.contacts(h)[:,0].tolist(),
       brake=int((np.diff(u,axis=0)!=0.).any(axis=1).sum()))


def summary(rows,old):
    def part(records):
        def counts(key,j=0):
            z=np.array([r[key][j] for r in records])
            return [int(sum(z>=h)) for h in (1,2,3,4,8)]
        return dict(**{key:counts(key) for key in ("full","lag","original","sixty","stopped",
                    "lag_original","lag_sixty")},strong=counts("full",1),lower=counts("full",2))
    measures={}
    for k in ("issued","measured","held_axes","peak_joint","peak_tilt","held_travel",
              "held_excess","held_peak","brake","stop"):
        vals=np.array([r[k] for r in rows])
        measures[k]=dict(mean=vals.mean(axis=0).tolist(),max=vals.max(axis=0).tolist(),
                   median=np.median(vals,axis=0).tolist())
    contrasts={}
    for key in ("full","lag","original"):
        a=np.array([r[key][0] for r in rows])
        b=np.array([r[key][0] for r in old])
        contrasts[key]=[dict(gain=int(sum((a>=k)&(b<k))),lost=int(sum((b>=k)&(a<k))))
                       for k in (1,2,3,4,8)]
    return dict(all=part(rows),fixed=part(rows[:32]),variable=part(rows[32:]),
                motion=measures,changes=contrasts)


def main():
    t=process_time()
    with np.load(app.OUT,allow_pickle=False) as data:
        pins=json.loads(str(data["pins"]))
        assert delivery.pins(map(Path,pins))==pins
        actions,labels,cost=data["u"],data["y"],float(data["cpu"])
    files=set(map(Path,pins))|{app.OUT,Path(__file__),Path(prior.__file__),
                Path(prior.motion.__file__),Path(archive.__file__),Path(archive.reader.__file__)}
    experiments={}
    all_rows={}
    for a,h in enumerate(HEIGHTS):
        rows=app.get(h,files)
        out={str(mode):[] for mode in MODES}
        for i in range(8):
            p,k,_,model=source.source(i,h)
            for j,x in enumerate(p):
                b=8*i+j
                for m,opt in enumerate(MODES):
                    u=app.check(actions[a,m,b].astype(float),rows[b]["start"],*opt)
                    out[str(opt)].append(inspect(x,k,model,rows[b],u,int(labels[a,m,b])))
        experiments[h]={key:summary(v,out[str(MODES[0])]) for key,v in out.items()}
        for key,q in experiments[h].items():
            print(h,key,q["all"],round(q["motion"]["measured"]["mean"][2]),
                     round(q["motion"]["peak_joint"]["max"],3),flush=True)
        all_rows[h]=out
    physical,path=recorded()
    delivery.store(DETAIL,all_rows)
    files.add(DETAIL)
    with OUT.open("x") as f:
        json.dump(dict(experiments=experiments,records=physical,cpu=cost+process_time()-t,
                    pins=delivery.pins(files),git={path:archive.sha256(archive.blob(
                      archive.SOURCE+"readings.csv")).hexdigest()}),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
