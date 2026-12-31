"""CL2101. Lock supported development, then replay every later historical departure."""
from pathlib import Path
from copy import deepcopy
import sys
import numpy as np

from . import rally_pressure01_support as support,rally_pressure01_reissue as replay
from .rally_pressure01_support import study,ROOT,stage,fit
from .rally_pressure01_develop import score,checked,save,history

PLAN=ROOT/"TRANSFER.md"
LOCK=ROOT/"lock.json"
DEVELOP=ROOT/"development.json.gz"
TRANSFER=ROOT/"transfer.json.gz"
ROLES=dict(carry="pooled",carry_fixed="pooled")


def components():
    return {PLAN,Path(__file__),Path(replay.__file__),Path(support.__file__)}


def choose(rows):
    def ranking(key):
        result=score.group(rows,key)
        return (bool(result["overlap"] or result["shift"]["displaced"]),
                -result["shift"]["net"],-result["robust"]["net"],key!="carry")
    return min(("carry","consistent","pooled"),key=ranking)


def assemble():
    from . import rally_contact94_transfer as original
    files=components()|{Path(original.__file__)}
    pilot=checked(support.PILOT,files)
    assert choose(pilot["rows"])=="pooled"
    previous=checked(original.TEST,files)
    np.testing.assert_array_equal(pilot["limits"],previous["limits"])
    cases=iter(previous["rows"])
    current={tuple(r["index"]):r for r in pilot["rows"]}
    body,maps,lag,student=study.prepare(files)
    rows=[]
    for panel in stage.DEV:
        memory=deepcopy(maps)
        for meta,p,_,tape,obs in stage.stream(panel,files):
            archive=next(cases)
            assert archive["index"]==meta["index"]
            base=archive["results"]["archive"]
            actual=current.pop(tuple(meta["index"]),None)
            if actual is not None:
                assert actual["results"]["archive"]==base
            seen={"archive":base}
            labels={"archive":"archive"}
            details={}
            for name,mode in ROLES.items():
                bank=maps if name.endswith("_fixed") else memory
                actor=support.Stroke(body,bank,student,np.array(pilot["limits"]),lag,p["f"],mode)
                action=study.trial.prefix(actor,p,tape)
                details[name]=actor.info
                labels[name]="archive"
                if actor.info is not None:
                    key="carry_fixed" if name.endswith("_fixed") else "pooled"
                    value=score.value(actual,key)
                    n=min(len(value["q"]),46)
                    np.testing.assert_allclose(action[:n],value["tape"][:n],atol=1.e-8,rtol=0.)
                    alias=next((k for k,v in seen.items() if value==v),None)
                    labels[name]=name if alias is None else alias
                    if alias is None:
                        seen[name]=value
                else:
                    np.testing.assert_array_equal(action,tape)
            before={str(k):len(v.keys) for k,v in memory.items()}
            rows.append(dict(**meta,roles=labels,issued=details,results=seen,matched=archive["matched"],
                             before=before,written=fit.learn(body,memory,p)))
    assert next(cases,None) is None and not current
    save(DEVELOP,files,rows=rows,checks=sum(3*len(r["results"]) for r in rows),limits=pilot["limits"],
         roles=ROLES,panels=stage.DEV,activated=False)
    print("assembled",len(rows),round(history.cpu(),2),flush=True)


def seal():
    files=components()
    result=checked(ROOT/"development.json",files)
    receipt=checked(ROOT/"reissue-development.json",files)
    main=result["groups"]["all"]["all"]["carry"]
    assert not main["overlap"] and not main["shift"]["displaced"]
    assert sum(v["windows"] for v in receipt["checks"])==main["n"]
    assert not any("cl2095_" in str(p) for p in files)
    save(LOCK,files,roles=ROLES,panels=stage.LATER)
    print("sealed",main["shift"])


def transfer():
    files=components()
    lock=checked(LOCK,files)
    assert lock["roles"]==ROLES
    study.evaluate(lock["panels"],lock["roles"],TRANSFER,build=support.Stroke,extra=files)


def summarize(path):
    files=components()|{Path(score.smooth.__file__)}
    data=checked(path,files)
    result=score.summarize(data)
    rows=iter(data["rows"])
    categories={k:[] for k in ("miss","other_fault","center","high","descending","first","later","fast")}
    for panel in data["panels"]:
        for meta,p,*_ in stage.stream(panel,files):
            r=next(rows)
            assert r["index"]==meta["index"]
            f=p["f"]
            conditions=dict(miss=not r["hit"],other_fault=r["hit"] and not r["won"],center=abs(f[0])<=.15,
                high=f[1]>=1.18,descending=f[5]<-.35,first=not r["index"][3],
                later=bool(r["index"][3]),fast=f[4]<-4.)
            for k,v in conditions.items():
                if v:
                    categories[k].append(r)
    assert next(rows,None) is None
    extra=result["slices"]={}
    for k,group in categories.items():
        if group:
            extra[k]={name:score.group(group,name) for name in ["archive",*data["roles"]]}
    for k,v in result["groups"]["all"]["all"].items():
        print(k,v["wins"],v["stable"],v["shift"],v["overlap"],flush=True)
    save(path.with_suffix(""),files,**result)


def verify(path):
    replay.verify(path,ROOT/("reissue-"+path.with_suffix("").name),support.Stroke,extra=components())


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    if sys.argv[1]=="develop":
        assemble()
        summarize(DEVELOP)
        verify(DEVELOP)
        seal()
    elif sys.argv[1]=="transfer":
        transfer()
        summarize(TRANSFER)
        verify(TRANSFER)
    else:
        raise ValueError(sys.argv[1])
