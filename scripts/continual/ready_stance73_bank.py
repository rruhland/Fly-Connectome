"""Paired posture sensitivity in the original frame with the original actuator."""
from pathlib import Path
from time import process_time
import json

import numpy as np
from . import ready_stance73 as stance, pitch_field as lift, return_cycle65_live as practice
from .ready_stance73 import ROOT,PLAN,c,sim
from .return_cycle65_live import delivery

DATA=practice.ROOT/"proxy-same.json.gz"
REPORT=ROOT/"mechanical.json"
TAPE=ROOT/"mechanical.npz"


def records(files):
    data=delivery.read(DATA)
    assert delivery.pins(map(Path,data["pins"]))==data["pins"]
    files.update({DATA,Path(practice.__file__),Path(practice.older.__file__),
                  Path(practice.sample.__file__),*practice.bank.prior.sources()})
    p,_,k=zip(*(practice.prepare("proxy-same",i) for i in range(8)))
    return np.concatenate(p),np.repeat(k,8,axis=0),data["groups"]["older"]


def sources():
    return {Path(module.__file__) for module in (stance,stance.rates,c,sim,sim.replay,lift,delivery)} | {
        PLAN,Path(__file__),sim.replay.SOURCE,c.CPP,c.CPP.with_name("fast_impact.cpp"),
        c.CPP.with_name("sliding_impact.inc")}


def trial(p,k,rows,setting):
    commanded=np.array([r["command"] for r in rows])
    until=np.array([r["end"] if r["active"] else 0 for r in rows])
    move=stance.follow(commanded,setting,until)
    world=stance.Court(p,k,setting)
    samples=world.advance(move,dense=True)
    out=np.zeros((len(rows),13))
    for j,(r,state,end) in enumerate(zip(rows,samples,until,strict=True)):
        if not end:
            continue
        h=state[:end].reshape(-1,26)
        hits=c.contacts(h)
        sep=lift.common_heights(h,c)
        score=lift.streak(hits,sep,.045)
        if not np.any(setting[j]):
            np.testing.assert_array_equal(commanded[j,:end],move[j,:end])
            np.testing.assert_allclose(state[-1,-1,c.Q][[0,4]],0.,atol=1.e-10,rtol=0.)
            assert score==r["combined"]
            np.testing.assert_allclose(hits[:,:1],np.array(r["hits"])[:len(hits),:1],rtol=0.,atol=1.e-9)
        out[j,:4]=[score,len(hits),int(len(hits)>=3 and score>0),
                    (move[j,:end]!=commanded[j,:end]).any()]
        for a,m in enumerate(hits[:3]):
            out[j,4+3*a:7+3*a]=[m[0],m[2],sep[a][1]]
    return out


def summarize(results,candidates):
    count=results[:,:,0]
    reach=results[:,:,2].astype(int)
    vals=np.stack([count>=1,count>=2,count>=3,count>=4,count,reach],axis=-1).astype(int)
    room=vals.reshape(len(candidates),8,8,6).sum(2)
    total=room.sum(1)
    best=total.argmax(0)
    fixed=total.max(0)
    upper=room.max(0).sum(0)
    choices=room.argmax(0)
    def compact(i):
        z=results[i]
        h=[]
        for j in range(3):
            x=z[z[:,1]>j,4+3*j:7+3*j]
            h.append(dict(n=len(x),median=np.median(x,0).tolist() if len(x) else None))
        return dict(offset=candidates[i].tolist(),totals=total[i].tolist(),
                    different=int(z[:,3].sum()),hits=h,
                    gained=(np.maximum(0,vals[i]-vals[0])).sum(0).tolist(),
                    displaced=(np.maximum(0,vals[0]-vals[i])).sum(0).tolist())
    report=dict(columns=("one","pair","triple","four","total","third_after_opening"),
                zero=compact(0),fixed=fixed.tolist(),within_room=upper.tolist(),
                choices=candidates[choices.T].tolist(),per_offer=vals.max(0).sum(0).tolist(),
                by_room=room.tolist(),settings=[compact(i) for i in range(len(candidates))],
                optima=best.tolist(),
                progress=bool(upper[1]-fixed[1]>=3 or upper[5]-fixed[5]>=5))
    return report


def run():
    start=process_time()
    files=sources()
    p,k,rows=records(files)
    candidates=stance.shifts()
    results=[]
    for update in candidates:
        results.append(trial(p,k,rows,np.tile(update,(len(p),1))))
    with TAPE.open("xb") as f:
        np.savez_compressed(f,results=results,candidates=candidates)
    data=summarize(np.asarray(results),candidates)
    files.add(TAPE)
    print({k:data[k] for k in ("zero","fixed","within_room","per_offer","optima","progress")})
    for j in set(data["optima"]):
        print(data["settings"][j])
    data.update(pins=delivery.pins(files),cpu=process_time()-start)
    with REPORT.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
