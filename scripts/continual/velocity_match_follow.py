"""CL1915. Follow-up comparing measured motion with the camera's face motion."""
from hashlib import sha256
from pathlib import Path
import numpy as np

from . import velocity_match_face as optics, velocity_match_replay as replay
from .velocity_match_replay import model, ROLE, ROOT, io, ref, exp, source, pair, films

PLAN = ROOT/"FACE.md"
LOCK = "55c1cf85b8842cb8775fb8461ba1a5414700aa4dd6b93fc09bc065c1d5078ab3"
RESULT = ROOT/"follow.json.gz"
SUMMARY = ROOT/"follow_summary.json"
ROLES = ("base","generic","ready","body","face","reverse","free")


def kernels(ready,memory,face):
    body = memory.estimate(ready)
    weight = face.response()
    return dict(generic=model.GENERIC,ready=ready,body=body,face=optics.coupling(body,weight),
                reverse=optics.coupling(body,2*optics.RIGID-weight))


def score(i,row,files,memory,face,screen,weights,play,sim):
    film,_ = io.load(exp.path(i,ROLE),files)
    prev = row[ROLE]
    state = source.old.audit.initial(film)["table"]
    np.testing.assert_array_equal(state,prev["state"])
    with exp.config(i,ROLE):
        e = source.bench.prepare(i,film,np.array(prev["params"]),state,exp.study.law("online"),screen)
    h = replay.forecast(film)
    start,stop = e["r"]["start"],e["stop"]
    base = ref.actor.rates(e["x"],h or 0.,weights[None])[0]
    batch = np.repeat(base[None],len(ROLES),axis=0)
    detail = {}
    if h is not None:
        ready = state[:24].reshape(3,8)
        response = kernels(ready,memory,face)
        changes = {}
        for j,k in enumerate(ROLES[1:],1):
            kernel = response["face" if k=="free" else k]
            delta = optics.project(h,weights,ready,kernel,e["origin"],k!="free")
            batch[j,:len(delta),2::11] += delta
            changes[k] = delta
    u,q,slots = replay.evaluate(e,film,batch,play,sim)
    for key in ("pitch","shifts","upper"):
        np.testing.assert_array_equal(slots[0][key],prev[key])
    if h is not None:
        contact = slots[0]["hits"][1]
        actual = 30.*(contact[3]-e["frames"][0]["obs"]["now"])
        v,w = replay.feedback(start,stop,u[0],q[0])
        forecasts = {k:[optics.forecast(t,v,b) for t in (h,actual)] for k,b in response.items()}
        detail.update(contact=actual, speed=1000.*contact[0],predicted=forecasts,weight=face.response(),
                      changes=changes,response=response)
        # Only the unchanged rehearsal film teaches the next attempt.
        memory.learn(v,w)
        readings = [(t["obs"]["now"],t["encoder"]) for t in film["trace"]]
        views = film["detections"]
        age = io.model.align(io.model.centerline(views,readings))["age"]
        detail.update(age=age,observations=face.learn(views,readings,age))
    return dict(i=i,seed=film["seed"],panel="original",start=start,stop=stop,deadline=e["deadline"],
                level=row["level"],h=h,detail=detail,**dict(zip(ROLES,slots,strict=True)))


def accuracy(rows,k):
    out = {}
    for name,subset in (("first",[r for r in rows if r["i"]%6==0]),
                        ("later",[r for r in rows if r["i"]%6!=0])):
        errors,groups = [],[]
        for r in subset:
            d = r["detail"]
            if d:
                errors.append(abs(np.array(d["predicted"][k])-d["speed"]))
                groups.append(r["i"]//6)
        a = np.array(errors)
        out[name] = dict(n=len(a),mae=a.mean(axis=0),
                         omit=[a[np.asarray(groups)!=j].mean(axis=0) for j in range(4)])
    return out


def main():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    files = [*replay.inputs(), PLAN, replay.RESULT, Path(__file__),Path(optics.__file__),
             Path(io.model.__file__), Path(io.depth_practice.__file__)]
    screen = source.bench.governor.screen.weights()
    weights = np.array(exp.policy(ROLE)["phaseWeights"])
    parent = pair.read(exp.RESULT)
    rows = []
    with pair.runtime() as (play,sim):
        for i,row in enumerate(parent["rows"]):
            if i%6==0:
                memory,face = model.Memory(),optics.Face()
            result = score(i,row,files,memory,face,screen,weights,play,sim)
            rows.append(result)
            print(i,[int(result[k]["n"]) for k in ROLES],pair.cpu(),flush=True)
    held = pair.read(replay.RESULT)["holds"]
    assert held==[190925,190926] and len(rows)==24
    summary = {k:replay.details(rows,k) for k in ROLES}
    for k in ROLES[1:-1]:
        summary[k]["accuracy"] = accuracy(rows,k)
    io.save(RESULT,dict(rows=rows,holds=held,pins=films.src.pins(files)))
    io.save(SUMMARY,summary)
    print("CPU",pair.cpu())


if __name__=="__main__":
    main()
