"""CL1988. Responsive transfer. Audit encoder error, effect and movement for every offer."""
from pathlib import Path
from hashlib import sha256
from time import process_time
import gzip
import json
import numpy as np

from . import echo_motion_train as train
from .echo_motion_train import ROOT,audit,motor,prior

OUT=ROOT/"comparison.json.gz"
ROLES=("carry","reset","fixed","swap","last","table","cold","acquired","quick","broad","desk")
GROUPS=("external","desk","firm_desk","soft","quick","broad")


def settings(label):
    if label not in ROLES:
        raise ValueError(label)
    if label in audit.MOTORS:
        w=motor.extend(np.load(audit.MOTORS[label])["weights"])
    else:
        w=np.load(train.path("fixed" if label=="acquired" else "carry"))["weights"]
    basis=train.model(label if label in ("table","cold") else "large")
    mode=label if label in ("carry","reset","fixed","swap","last") else (
        "carry" if label in ("table","cold") else "fixed")
    return basis,mode,w


def compare(r,r0):
    # Both scored on the same offers. Include unchanged outcomes.
    effects=[[sum(x["power"]>=n>y["power"] for x,y in zip(a,b,strict=True)) for a,b in ((r,r0),(r0,r))]
             for n in (1,2,3)]
    out=dict(delta=sum(x["power"]-y["power"] for x,y in zip(r,r0,strict=True)),effects=effects)
    first=[]
    for a,b in zip(r,r0,strict=True):
        diff=next((k for k,(x,y) in enumerate(zip(a["commands"],b["commands"],strict=True)) if x!=y),None)
        first.append(None if diff is None else diff-a["start"])
    return dict(out,first=first,changed=sum(i is not None for i in first))


def group(label,seed,n=160):
    drops=tuple(train.draws(np.random.default_rng(seed),n,60,label))
    assert np.array_equal(drops[0].params[:,:115],drops[1].params[:,:115])
    rows={}
    for role in ROLES:
        prior,mode,w=settings(role)
        m=motor.Monitor(prior,n,mode)
        rows[role]=[train.flight(m,w,a,True) for a in drops]
    for k in ("reset","swap","last"):
        assert rows["carry"][0]==rows[k][0]
    outputs=[]
    for i in range(2):
        detail={}
        tests={k:v[i] for k,v in rows.items()}
        for k,r in tests.items():
            y=audit.summary(r)
            early=np.array([s["early"] for s in r if s["active"]])
            y.update(early=float(early.mean()),mae=float(np.mean(abs(np.array([u["error"] for u in r])))),
                     comparisons={b:compare(r,tests[b]) for b in ("fixed","desk","reset")} if k=="carry" else {})
            detail[k]=y
            if i==1:
                print(label,k,y["powers"],y["runs"][:3],np.round([y["early"],*y["measured"][2:],y["coast"]],2),flush=True)
        outputs.append(detail)
    return dict(seed=seed,n=n,summary=outputs,rows=rows)


def run():
    t=process_time()
    files={train.PLAN,Path(__file__),prior.OUT,train.d.OLD,train.d.CURVES,*audit.MOTORS.values(),
        *[train.path(x) for x in train.MODES],train.c.CPP,train.c.CPP.with_name("sliding_impact.inc"),
        train.c.CPP.with_name("fast_impact.cpp"),
        *[Path(m.__file__) for m in (train,prior,audit,audit.train,motor,motor.rate,motor.response,
                                    train.c,train.d)]}
    pins={str(x.resolve().relative_to(Path.cwd())):sha256(x.read_bytes()).hexdigest() for x in files}
    report={}
    for j,label in enumerate(GROUPS):
        path=ROOT/(label+".json.gz")
        if path.exists():
            record=json.load(gzip.open(path))
            assert record["pins"]==pins and label==record["label"]
            report[label]=record["data"]["summary"]
            continue
        a=process_time()
        data=group(label,198870+j)
        report[label]=data["summary"]
        with path.open("xb") as f:
            record=dict(label=label,cpu=process_time()-a,pins=pins,data=data)
            f.write(gzip.compress(json.dumps(record,allow_nan=False,separators=(",",":")).encode(),
                                  compresslevel=3,mtime=0))
        print(path,process_time()-a,flush=True)
    with OUT.open("xb") as f:
        files=[ROOT/(k+".json.gz") for k in GROUPS]
        data=dict(pins={str(p):sha256(p.read_bytes()).hexdigest() for p in files},summary=report,
                  cpu=process_time()-t)
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    run()
