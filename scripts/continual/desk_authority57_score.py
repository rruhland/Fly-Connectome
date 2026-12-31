"""Independent dense verifications. The fixed window is a teacher assumption."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import desk_authority57 as study, pitch_field as judge
from .desk_authority57 import ROOT, c, source, delivery


def within(u,start,end):
    if not (0<=start<end<=60 and np.isfinite(u).all() and
            np.array_equal(u,np.rint(u))) or np.any(u[:,[0,4]]) or np.any(u[:start]):
        return False
    if np.any(u[end:]!=u[end-1]) or np.abs(u).max()>34:
        return False
    du=np.diff(u[start:end],axis=0,prepend=0.)
    return bool(np.abs(du).max()<=8 and np.abs(np.diff(du,axis=0,prepend=0.)).max()<=4)


def replay(rows,tape,kernel,base):
    arm=delivery.sim.Court([r["params"] for r in rows],kernel)
    dense=arm.advance(tape,dense=True)
    held=arm.advance(np.repeat(tape[:, -1:], 15, axis=1))
    q=np.concatenate((np.zeros((len(dense),1,5)),dense[:,:,-1,c.Q],held[:,:,c.Q]),axis=1)
    report=[]
    for k,r in enumerate(rows):
        end,start=r["end"],r["start"]
        if base:
            np.testing.assert_array_equal(c.contacts(dense[k]),r["hits"])
            np.testing.assert_array_equal(q[k,:,1:4],r["observed_pitch"])
        block=dense[k,:end]
        a=c.contacts(block)
        heights=judge.common_heights(block,c)
        power=[judge.streak(a,heights,h) for h in (.045,.050,.025)]
        if base:
            assert power==[r["combined"],r["combined50"],r["small"]]
        coast=float(np.linalg.norm(np.diff(q[k,end:end+16],axis=0),axis=1).sum())
        speed=np.linalg.norm(np.diff(q[k,start:end+1],axis=0),axis=1)
        jerk=np.linalg.norm(np.diff(q[k,start:end+1],3,axis=0),axis=1)
        report.append(dict(i=r["i"],j=r["j"],powers=power,contacts=a.tolist(),
            heights=heights,travel=coast,path=float(speed.sum()),
            jerk=float(np.sqrt(np.mean(jerk**2))) if len(jerk) else None,
            position=q[k,:,1:4].tolist()))
    return report


def counts(a):
    return [[int((x>=t).sum()) for t in (1,2,3,4,8)] for x in a.T]


def record(rows,tape,arms,expected,base):
    for u,r in zip(tape,rows,strict=True):
        if not within(u,r["start"],r["end"]):
            if not base:
                raise ValueError([r["i"],r["j"]])
    measures=[replay(rows,tape,k,base and i==0) for i,k in enumerate(arms)]
    result={}
    for j,(key,items) in enumerate(zip(source.CHOICES,measures,strict=True)):
        peaks=np.array([r["powers"] for r in items])
        if j<expected.shape[1]:
            np.testing.assert_array_equal(peaks[:,:2],expected[:,j,1:3])
            np.testing.assert_array_equal([r["contacts"][0][0] for r in items],expected[:,j,4])
        speeds=np.array([r["contacts"][0][0] for r in items])
        result[key]=dict(graded=counts(peaks),down=int((speeds<0.).sum()),
                         first_mm_s=float(np.median(speeds)*1000.),
                         early=int((speeds>.05).sum()),held=float(np.mean([r["travel"] for r in items])),
                         path=float(np.mean([r["path"] for r in items])),
                         jerk=float(np.mean([r["jerk"] for r in items if r["jerk"] is not None])))
    common=np.min([[r["powers"] for r in items] for items in measures],axis=0)
    result.update(shared=counts(common),valid=sum(within(t,r["start"],r["end"])
                        for r,t in zip(rows,tape,strict=True)))
    return result,common,measures


def main():
    t=process_time()
    files={Path(__file__),Path(judge.__file__)}
    rows=study.records(files)
    arms=delivery.read(delivery.fit.FIT)["kernels"]
    k=np.array([arms[n] for n in source.CHOICES])
    recordings={}
    costs=0.
    summary={}
    data={}
    for key in ["joint","nominal"]:
        path=ROOT/(key+".json.gz")
        files.add(path)
        d=delivery.read(path)
        active=[r for r in rows if r["active"]]
        assert [i for i,r in enumerate(rows) if r["active"]]==d["active"]
        if "prior" not in data:
            data["prior"]=np.asarray([r["command"] for r in active]),np.asarray(d["initial"])
        data[key]=np.asarray(d["commands"]),np.asarray(d["final"])
        costs+=d["cpu"]
    compare={}
    for key,(u,y) in data.items():
        result,a,measures=record(active,u,k,y,key=="prior")
        if key=="prior":
            prior=a.copy()
        result["compared"]=[]
        for i in [1,2,3,4]:
            diff=(a[:,0]>=i).astype(int)-(prior[:,0]>=i).astype(int)
            result["compared"].append(dict(gain=int(sum(diff>0)),loss=int(sum(diff<0)),
                        net=int(diff.sum())))
        print(key,result["shared"],result["compared"],result["same"]["held"],result["valid"])
        summary[key]=result
        recordings[key]=measures
        compare[key]=a
    source_models=[delivery.read(source.ROOT/f"mjpg-same-{i}.json.gz")["model"] for i in range(8)]
    groups={model:{k:counts(v[[r["i"]==i for r in active]]) for k,v in compare.items()}
            for i,model in enumerate(source_models)}
    proof=ROOT/"witness.json.gz"
    delivery.store(proof,dict(results=recordings,pins=delivery.pins(files)))
    files.add(proof)
    out=dict(offers=len(rows),active=len(active),results=summary,rooms=groups,
             advance=summary["joint"]["compared"][1]["net"]>=8,
             cpu=costs+process_time()-t,pins=delivery.pins(files))
    print(out["cpu"],out["advance"])
    with (ROOT/"summary.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
