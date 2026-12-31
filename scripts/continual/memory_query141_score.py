"""Inspect stable starts and the paired response to independent changes."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import memory_query141_switch as shift
from .memory_query141_switch import lab,PROFILES,ROOT,delivery,train,motor

OUT=ROOT/"summary.json"


def linked(path,files):
    d=json.loads(path.read_bytes())
    signed=d.pop("pins")
    assert signed==delivery.pins(map(Path,signed))
    files.update({path,*map(Path,signed)})
    return d


def effect(d):
    # Preserve the original installation as the independent unit across
    # every change and restoration. Matched bootstrap intervals are a
    # descriptive uncertainty check and do not correct for model selection.
    assert d.ndim==1
    rng=np.random.default_rng(2141900)
    b=d[rng.integers(len(d),size=(4000,len(d)))].sum(axis=1)
    return dict(net=int(d.sum()),omit=int(d.sum()-d.max()),positive=int((d>0).sum()),
          negative=int((d<0).sum()),interval=np.percentile(b,[2.5,97.5]).tolist())


def uncertainty(scores):
    # [player, setup, ...]. Only the number of offers or intervention arms
    # is collapsed. Repeated exposures of one setup stay in the same cluster.
    result={}
    for k,role in enumerate(shift.ROLES[1:],1):
        data=scores[[0,k]].reshape(2,scores.shape[1],-1)
        values={}
        for j in (0,1,2,3,4,8):
            a,b=data if j==0 else (data>=j).astype(int)
            values["total" if j==0 else str(j)]=effect((a-b).sum(axis=-1))
        result[role]=values
    return result


def review(name,files):
    stable=linked(ROOT/f"screen-{name}.json",files)
    score=linked(ROOT/f"switch-{name}.json",files)
    u=[lab.NAMES.index(k) for k in shift.ROLES[:5]]
    u.append(u[-1])
    with np.load(ROOT/f"screen-{name}.npz",allow_pickle=False) as d:
        data=d["data"]
        assert data.shape==(len(lab.NAMES),384,6,24)
        report=lab.report(data,d["choices"],d["motion"],d["changed"])
        assert report["rows"]==stable["rows"]
        assert stable["proceed"]==report["proceed"]
        single=uncertainty(data[u,...,1])
        del single["boundary"]
    with np.load(ROOT/f"switch-{name}.npz",allow_pickle=False) as d:
        all_scores=d["data"]
        v=all_scores[1:,...,1].transpose(1,2,0,3,4)
        assert v.shape==(len(shift.ROLES),128,5,3,4)
        assert all_scores.shape[0]==len(shift.CASES)
        assert shift.summarize(all_scores)["pooled"]["carry"]["win"]==score["pooled"]["carry"]["win"]
    intervals=dict(stable=single)
    for i,phase in enumerate(("after_change","after_restore"),1):
        block=v[:,:,:,i]
        intervals[phase]=uncertainty(block)
        intervals[phase+"_first"]=uncertainty(block[:,:,:,0])
    intervals["pooled"]=uncertainty(v[:,:,:,1:])
    print(name,[(k,s["reset"]["3"]) for k,s in intervals.items()],flush=True)
    return dict(stable=stable["rows"],proceed=stable["proceed"],shifts=score["pooled"],
         practice=stable["training"],intervals=intervals,cpu=stable["cpu"]+score["cpu"])


def main():
    t=process_time()
    files={Path(__file__),Path(shift.__file__)}
    data={k:review(k,files) for k in PROFILES}
    total=sum(r["cpu"] for r in data.values())+process_time()-t
    with OUT.open("x") as f:
        json.dump(dict(data=data,cpu=total,pins=delivery.pins(files)),f,
               indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
