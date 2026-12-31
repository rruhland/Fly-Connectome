"""Test the locked CL2095 extension in chronological archived streams, without new starts."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_live as app,shared_reach138_adapter as adapter
from . import shared_reach138_observe as observations,shared_reach138_precuts as precuts
from . import shared_reach138_memory_trial as memory
from .shared_reach138_cases import ROOT,prior,read,write

PLAN = ROOT/"TRANSFER.md"
LOCK = ROOT/"lock.json"
audit = adapter.audit
verify = audit.verify


def register(files):
    modules = (app,adapter,adapter.install,observations,precuts,memory,audit,audit.test,verify,verify.shadow)
    files.update({Path(__file__),PLAN,*(Path(m.__file__) for m in modules)})
    skill = app.load(files)
    original = prior.live.load(files)
    return skill,original


def lock():
    files = set()
    _,wide = register(files)
    read(adapter.OUT,files)
    read(memory.OUT,files)
    read(precuts.OUT,files)
    read(precuts.field.OUT,files)
    read(ROOT/"coupled-pilot.json.gz",files)
    read(ROOT/"revise.json.gz",files)
    assert wide.eye.n==183
    keys = {s["key"] for s in read(observations.PRACTICE,files)["rows"]}
    keys.update(s["key"] for s in read(precuts.OUT,files)["rows"])
    write(LOCK,files,excluded=sorted(keys),panels=prior.CHECK,initial=wide.eye.n,cpu=process_time())


def signature(eye):
    return dict(n=eye.n,digest=sha256(eye.w.tobytes()+eye.cov.tobytes()).hexdigest())


def evaluate(court,models,eye,r,start,cut):
    skill,wide = models
    p = r["public"]
    assert r["n"]>4
    old = court.run(cut,{"old":prior.match.env.fixed(r["tape"])})["old"]
    g = old["grades"][0]
    assert (g["hit"],g["win"])==(r["hit"],r["won"]),r["index"]
    old["q"] = np.array(old["q"][:46])
    common = dict(key=r["key"],index=r["index"],branch=r["branch"],n=r["n"],prev=p["prev"],last=p["last"],
                  oldq=np.asarray(r["q"][:r["pre"]]),oldu=r["earlier"],initial=eye.n)
    f = skill.early.predict(p["visible"][:5],p["overhead"][:3])
    if f is None:
        return dict(common,covered=False,options=dict(old=old))
    ready,forecast,u,ref = audit.test.approach((skill.early,skill.prepare),r,court.limits)
    changed,q,clearance = verify.advance(court,start,cut,u)
    np.testing.assert_allclose(changed["ref"][:5],ref,rtol=0.,atol=1.e-8)
    frozen = skill.player(wide,deepcopy(ready),p["f"],q[-2])
    carry = skill.player(replace(wide,eye=eye),ready,p["f"],q[-2])
    actors = dict(frozen=frozen,carry=carry)
    result = court.run(changed,{k:audit.issue(v,p["post"][:5]) for k,v in actors.items()})
    verify.shadow.measure(court,changed,result,46)
    for name,v in result.items():
        grade = v["grades"][0]
        if grade["hit"]:
            assert grade["approach"][0]*60.>4.
        actor = actors[name]
        v["arrival"] = actor.arrival
        v["q"] = np.asarray(v["q"][:46])
        v["tape"] = np.asarray(v["tape"])
        v["support"] = np.max(abs(v["tape"][4:len(v["q"])]-actor.tape[:len(v["q"])-4]))>1.e-8
    episode = app.online.Learning(p["f"])
    change = memory.advance(eye,episode,p["post"][:r["n"]],result["carry"]["grades"][0])
    return dict(common,covered=True,predicted=forecast,front=ready.front,value=ready.value,
                newq=q[:-1],newu=u,clear=clearance,change=change,options=dict(old=old,**result))


def panels():
    for name,roles in prior.CHECK:
        for role in roles:
            yield name,role,ROOT/f"transfer-{name[2:6]}-{role}.json.gz"


def option(row,name):
    return row["options"][name if row["covered"] else "old"]


def status(rows):
    used = [r for r in rows if r["unique"]]
    scores = {}
    for k in ("old","frozen","carry"):
        g = [option(r,k)["grades"] for r in used]
        scores[k] = [sum(t[0]["win"] for t in g),sum(all(x["win"] for x in t) for t in g)]
    return len(used),scores


def run():
    files = {Path(__file__)}
    models = register(files)
    info = read(LOCK,files)
    seen = set(info["excluded"])
    with prior.match.native(files) as court:
        for name,role,path in panels():
            if path.exists():
                saved = read(path,set())
                seen.update(r["key"] for r in saved["rows"])
                continue
            start_time = process_time()
            current = files.copy()
            eye = deepcopy(models[1].eye)
            initial = signature(eye)
            rows = []
            for r,start,cut in observations.exchange(((name,(role,)),),current,set()):
                item = evaluate(court,models,eye,r,start,cut)
                item["unique"] = r["key"] not in seen
                seen.add(r["key"])
                rows.append(item)
                if len(rows)%80==0:
                    print(name[:6],role,len(rows),status(rows),eye.n,process_time(),flush=True)
            assert initial==signature(models[1].eye)
            print(name[:6],role,"complete",len(rows),status(rows),eye.n,process_time(),flush=True)
            write(path,current,rows=rows,initial=initial,final=signature(eye),cpu=process_time()-start_time,
                  cumulative=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    if sys.argv[1]=="lock":
        lock()
    elif sys.argv[1]=="run":
        run()
    else:
        raise ValueError(sys.argv[1])
