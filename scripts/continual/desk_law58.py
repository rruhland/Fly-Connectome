"""CL2058. Causal substitutions within the simulator only. Exposes no simulator data to policy."""
from itertools import product
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import desk_authority57 as training, desk_authority57_score as measurement
from .desk_authority57 import c, delivery, source

ROOT=Path("artifacts/cl2058_desk_law")
PLAN=ROOT/"PROTOCOL.md"
PARTS={"body":[4],"material":[6,7,8],"friction":[5],"spin":[3],"inclination":[2]}
DESIGN=np.array(list(product([0,1], repeat=len(PARTS))),dtype=int)


def freeze(params,first,all_normal):
    z=np.asarray(params).copy()
    radius=first[:,2]
    apparent=first[:,6]
    recoil=z[:,143]*(1.+4.*(radius/.076)**2)
    z[:,109]=apparent if all_normal else apparent+(apparent+1.)*recoil
    z[:,142]=0.
    if all_normal:
        z[:,143]=0.
    if not np.all((z[:,109]>0.)&(z[:,109]<1.)):
        raise ValueError("invalid effective response")
    return z


def exchange(xs,selector):
    selected=np.asarray(selector,dtype=bool)
    if selected.shape!=(len(PARTS),) or len(xs)!=8:
        raise ValueError("expected eight reconstructed worlds")
    other=np.roll(xs,4,axis=0)
    out=xs.copy()
    for q,k in zip(selected,PARTS.values(),strict=True):
        if q:
            out[:,k]=other[:,k]
    return out


def measure(p,u,end,kernel):
    court=delivery.sim.Court(p,kernel)
    result=[]
    samples=court.advance(u[:,:int(max(end))],dense=True)
    for d,n in zip(samples,end,strict=True):
        a=d[:n]
        impact=c.contacts(a)
        clear=measurement.judge.common_heights(a,c)
        scores=[measurement.judge.streak(impact,clear,h) for h in (.045,.050,.025)]
        result.append(dict(hits=impact.tolist(),clear=clear,grades=scores))
    return result


def counts(records):
    return measurement.counts(np.array([r["grades"] for r in records],int))


def first(records):
    return np.asarray([r["hits"][0] for r in records])


def effects(ref,rows):
    report={}
    root=np.array([r["grades"][0] for r in ref])
    for k,v in rows.items():
        assert all(len(t["hits"]) for t in v)
        # The peak in this hit record is the rise until the next collision.
        np.testing.assert_allclose(first(ref),first(v),rtol=0.,atol=1.e-12)
        for a,b in zip(ref,v,strict=True):
            assert (len(a["hits"])>=2)==(len(b["hits"])>=2)
            if len(a["hits"])>=2:
                np.testing.assert_allclose(np.array(a["hits"][1])[[0,2,3,4,5]],
                            np.array(b["hits"][1])[[0,2,3,4,5]],rtol=0.,atol=1.e-11)
        later=[b["hits"][1][6]-a["hits"][1][6] for a,b in zip(ref,v,strict=True)
               if len(a["hits"])>1]
        value=np.array([r["grades"][0] for r in v])
        report[k]=dict(counts=counts(v),median_next_delta=float(np.median(later)) if later else None,
                     next=len(later),gained=[int(((value>=s)&(root<s)).sum()) for s in (1,2,3)],
                     lost=[int(((value<s)&(root>=s)).sum()) for s in (1,2,3)])
    return report


def summary(records):
    report={}
    original=np.asarray([d[0] for d in records])
    for ii,name in enumerate(PARTS):
        variant=(DESIGN@np.eye(len(PARTS))[:,ii]).astype(bool)
        row=np.flatnonzero(variant&(DESIGN.sum(axis=1)==1))[0]
        marginal=(np.mean(original[variant],axis=0)-np.mean(original[~variant],axis=0))
        report[name]=dict(only=records[row],marginal=marginal.tolist())
    return dict(original=records[0],parts=report)


def study(rows,x,u,kernel,ref):
    p=np.asarray([r["params"] for r in rows])
    end=np.array([r["end"] for r in rows])
    i=np.array([r["i"] for r in rows])
    baseline=measure(p,u,end,kernel)
    for a,b in zip(baseline,ref,strict=True):
        assert a["hits"]==b["contacts"] and a["grades"]==b["powers"]
    controlled={"orig":baseline}
    controlled.update({key:measure(freeze(p,first(baseline),mode),u,end,kernel)
                       for key,mode in [("no_speed",False),("constant",True)]})
    factorial=[]
    for mask in DESIGN:
        setting=source.fitted.parameters(exchange(x,mask)[i],p[:,115:118],p[:,118:121])
        if not np.any(mask):
            np.testing.assert_array_equal(setting,p)
        changed=measure(setting,u,end,kernel)
        factorial.append(changed)
    def select(test):
        def group(records):
            return [r for a,r in zip(i,records,strict=True) if test(a)]
        return dict(fixed=effects(group(baseline),{key:group(v) for key,v in controlled.items()}),
                    exchange=summary([counts(group(v)) for v in factorial]))
    out={k:select(fn) for k,fn in [("constant",lambda j:j<4),("speed",lambda j:j>=4)]}
    return out,dict(controlled=controlled,factorial=factorial)


def main():
    t=process_time()
    files={PLAN, Path(__file__), Path(measurement.__file__), Path(measurement.judge.__file__),
           Path(source.fitted.__file__),source.SELECTION,source.fitted.ROOT/"fit.npz"}
    x,_,names=source.conditions()
    record=training.ROOT/"joint.json.gz"
    proof=training.ROOT/"witness.json.gz"
    files.update([record,proof])
    prior=delivery.read(proof)["results"]
    rows=[r for r in training.records(files) if r["active"]]
    kernel=delivery.read(delivery.fit.FIT)["kernels"]["same"]
    detail,results={},{}
    for k,u in [("prior",[r["command"] for r in rows]),("joint",delivery.read(record)["commands"])]:
        results[k],detail[k]=study(rows,x,np.array(u),kernel,prior[k][0])
    path=ROOT/"responses.json.gz"
    delivery.store(path,dict(records=detail,design=DESIGN.tolist(),pins=delivery.pins(files)))
    files.add(path)
    out=dict(governed=len(rows),ids=names,parts=PARTS,results=results,
             cpu=process_time()-t,pins=delivery.pins(files))
    print(out["cpu"])
    with (ROOT/"summary.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
