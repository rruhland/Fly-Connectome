"""CL1915. Match the first forecast's measured pitch rate on CL1909 cameras."""
from hashlib import sha256
from pathlib import Path
import numpy as np
import scipy.special  # Import before the historical simulator modules.

from . import velocity_match as model, motion_return_score as ref, shaft_clock_score as io
from .motion_return_score import exp, source, pair, grade, films, motion_alternative

ROOT = Path("artifacts/cl1915_velocity_match")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "0c0982abd4938feb000c95faaf430124142690196bd22d6d0d810f15081e5451"
RESULT = ROOT/"results.json.gz"
SUMMARY = ROOT/"summary.json"
ROLE = "rehearsal"
TICK = 360./4096.


def inputs():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    return [PLAN, exp.RESULT, *exp.inputs(), Path(__file__), Path("scripts/continual/drive_loop.cpp"),
            *(Path(m.__file__) for m in (model,ref,io,ref.actor,source,source.old,source.bench,
                                          pair,pair.common,grade,motion_alternative,grade.prior.verifier,
                                          grade.prior.verifier.quality))]


def forecast(film):
    return next((t["choice"]["originalH"] for t in film["trace"] if t["choice"]), None)


def feedback(start, stop, u, q):
    u = u[start-1:stop+1,1:4]
    return u, np.floor(q[start-1:stop+1]/TICK+.5)


def predict(memory, ready, h, u, q):
    """Assess all fits on the same previously issued history and current actions."""
    x, y = model.readings(u, q)
    assert len(y) > h+1
    result = {}
    for k, response in (("generic",model.GENERIC), ("ready", ready),
                        ("carry",memory.estimate(ready)), ("wrong",memory.estimate(ready,True))):
        delta = np.einsum("tjk,jk->tj", x, response)-y
        i = int(np.floor(h-.5))
        result[k] = [abs(delta[:5]).mean(), abs(delta[i]+(h-.5-i)*(delta[i+1]-delta[i])).mean()]
    memory.learn(u, q)
    return result


def window(e, h, weights, models):
    base = ref.actor.rates(e["x"],h or 0.,weights[None])[0]
    batch = np.repeat(base[None],len(models),axis=0)
    info = {}
    if h is None:
        assert not e["frames"]
        return batch, info
    ready = e["state"][:24].reshape(3,8)
    np.testing.assert_allclose(e["frames"][0]["choice"]["body"],ready[:,:3].sum(1))
    for j,(k,memory) in enumerate(models.items()):
        if k=="base":
            continue
        kernel = {"generic":model.GENERIC, "ready":ready}.get(k)
        if kernel is None:
            kernel = memory.estimate(ready,k=="wrong")
        correction, estimate = model.correction(h, weights, ready, kernel)
        if k=="opposite":
            correction *= -1
        size = min(len(correction),len(base))
        batch[j,:size,2::11] += correction[:size]
        info[k] = dict(response=kernel,correction=correction,predicted=estimate)
    return batch, info


def evaluate(e, film, batch, play, sim):
    p, = e["p"]
    u,q,slots = grade.evaluate(e,film,batch,play,sim)
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_allclose(q[0],[r["measured"][1:4] for r in film["trace"][16:]],atol=1.e-8,rtol=0.)
    h = sim(p,u,e["setup"])
    np.testing.assert_allclose(h[0,h[0,:,3]>0,:5],np.array(e["r"]["expected"]).reshape(-1,5),atol=1.e-7,rtol=0.)
    for k,mm in (("n",45),("high",50)):
        assert slots[0][k] == source.old.check.count(film,mm)
    low,high = pair.common.grade(sim,e,u)
    stop = e["stop"]
    for j,s in enumerate(slots):
        np.testing.assert_array_equal(s["shifts"],low[:,j])
        s.update(upper=high[:,j],pitch=u[j,:,1:4].astype(int),complete=None,hits=h[j,h[j,:,3]>0,:5])
        if e["r"]["start"] is not None and stop < len(u[j]):
            tape = np.pad(u[j],((0,max(0,stop+16-len(u[j]))),(0,0)),mode="edge")
            measured = motion_alternative.measured(p,tape)
            np.testing.assert_allclose(measured[:len(q[j]),1:4],q[j],atol=1.e-8,rtol=0.)
            s["complete"] = np.linalg.norm(np.diff(measured[stop:stop+16],axis=0),axis=1).sum()
    return u, q, slots


def record(i, files, row, models, diagnostic, screen, weights, play, sim):
    film,_ = io.load(exp.path(i,ROLE), files)
    assert film["seed"] == row["seed"] == exp.FIRST+i
    prev = row[ROLE]
    state = source.old.audit.initial(film)["table"]
    np.testing.assert_array_equal(state,prev["state"])
    with exp.config(i,ROLE):
        e = source.bench.prepare(i,film,np.array(prev["params"]),state,exp.study.law("online"),screen)
    start, stop, h = e["r"]["start"],e["stop"],forecast(film)
    batch, info = window(e,h,weights,models)
    u, q, slots = evaluate(e,film,batch,play,sim)
    for key in ("pitch","shifts","upper"):
        np.testing.assert_array_equal(slots[0][key],prev[key])
    errors = {}
    if start is not None:
        for j,k in enumerate(models):
            v,w = feedback(start,stop,u[j],q[j])
            if k=="base":
                np.testing.assert_array_equal(w*TICK,[t["encoder"] for t in film["trace"][15+start:17+stop]])
                errors = predict(diagnostic,state[:24].reshape(3,8),h,v,w)
            if k in ("carry","wrong","opposite"):
                models[k].learn(v,w)
    return dict(i=i,panel="original",seed=film["seed"],level=row["level"],start=start,stop=stop,
                deadline=e["deadline"],h=h,adjustment=info,errors=errors,**dict(zip(models,slots,strict=True)))


def regressions(a, b):
    failures = []
    if any((np.asarray(b[k]) < a[k]).any() for k in ("shifts","upper")):
        failures.append("timing")
    for signal in ("issued","measured"):
        u,v = a["motion"][signal],b["motion"][signal]
        if v["rapid"] > u["rapid"]:
            failures.append(signal+" turns")
        x,y = u["axes"]["arm"],v["axes"]["arm"]
        if abs(y["speed"]/x["speed"]-1.)>.05:
            failures.append(signal+" speed")
        if y["jerk_per_speed"] > x["jerk_per_speed"]:
            failures.append(signal+" jerk")
    if b["complete"]>a["complete"]:
        failures.append("tail")
    return failures


def details(rows,k):
    s = grade.stats(rows,k)
    active = [r for r in rows if r["start"] is not None]
    tails = [r[k]["complete"] for r in active if r[k]["complete"] is not None]
    gains = {r["seed"]:regressions(r["base"],r[k]) for r in active if r[k]["n"]>r["base"]["n"]}
    s.update(complete=np.mean(tails),max_tail=max(tails),checks=gains,
             slots={j:np.reshape([r[k][j] for r in rows],(4,6)).sum(0) for j in ("n","high")},
             history={j:np.reshape([r[k][j] for r in rows],(4,6)).sum(1) for j in ("n","high")})
    for level, label in ((.54,"soft"),(.62,"firm")):
        subset = [r for r in rows if r["level"]==level]
        n = [r[k]["n"] for r in subset]
        visits = [[r[k]["hits"][i][:2] for r in subset if r["start"] is not None
                   and len(r[k]["hits"])>i and r[k]["hits"][i][3]<r["deadline"]] for i in range(3)]
        s[label] = dict(n=sum(n),high=sum(r[k]["high"] for r in subset),open=sum(a>0 for a in n),
                        contacts=[[len(a),*(np.mean(a,axis=0)*1000.)] if a else [0] for a in visits])
    return s


def main():
    files = inputs()
    parent = pair.read(exp.RESULT)
    screen = source.bench.governor.screen.weights()
    weights = np.array(exp.policy(ROLE)["phaseWeights"])
    rows, holds = [], []
    with pair.runtime() as (play,sim):
        for i, row in enumerate(parent["rows"]):
            if i%6==0:
                models = {k:model.Memory() for k in model.ROLES}
                diagnostic = model.Memory()
            rows.append(record(i,files,row,models,diagnostic,screen,weights,play,sim))
            print(i,[rows[-1][k]["n"] for k in model.ROLES],pair.cpu(),flush=True)
    for i in (24,25):
        film,_ = io.load(exp.path(i,ROLE),files)
        assert forecast(film) is None and not any(t["started"] for t in film["trace"])
        assert not film["contacts"]
        holds.append(film["seed"])
    assert len(rows)==24
    summary = {k:details(rows,k) for k in model.ROLES}
    for k in ("generic","ready","carry","wrong"):
        summary[k]["mae"] = [np.mean([r["errors"][k] for r in rows if r["errors"] and bool(r["i"]%6)==later],
                                     axis=0) for later in (False,True)]
    io.save(RESULT,dict(rows=rows,holds=holds,pins=films.src.pins(files)))
    io.save(SUMMARY,summary)
    print("CPU",pair.cpu())


if __name__=="__main__":
    main()
