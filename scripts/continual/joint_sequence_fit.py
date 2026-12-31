"""CL1947. Compress the shared solutions, then replay all four movements independently."""
from pathlib import Path

import numpy as np

from . import startup_capacity_score as teacher, rate_distill_score as prior, joint_sequence as actor
from .rate_distill_score import base, train, pair, body, study, sessions, films, old

ROOT = Path("artifacts/cl1947_joint_sequence")
MODEL = ROOT/"fit.json.gz"
RESULT = ROOT/"results.json.gz"
ROLES = ("broad","issued","proposal","fixed")


def inputs():
    return [ROOT/"PROTOCOL.md",teacher.RESULT,study.RESULT,old.MODEL,base.MODEL,prior.steady.RESULT,
            old.prior.fitpath("rehearsal"),Path(__file__),pair.run.CPP,*(Path(m.__file__) for m in
            (teacher,teacher.search,prior,actor,body,study,base,train,train.grade,prior.steady,old,pair,
             pair.run,pair.fit.motor,pair.fit.law,pair.common,old.actor,old.prior))]


def learn(files):
    data = pair.read(teacher.RESULT)
    targets,proposals,bank = [],[],[]
    for law,i,film,e,ref in old.challenge(old.weak,files):
        if i%6==0:
            fast = e["p"][0][31:58].reshape(3,9)
            bank.append(np.stack([fast]*3))
        r = data["rows"][i]
        start = r["start"]
        if start is None:
            continue
        n = min(len(e["x"]),15)
        issued = np.array(r["signed_plain"]["shared"]["pitch"])[start-1:start+n]
        target = np.diff(issued,axis=0)
        k = r["shared"]
        if k<3:
            proposal = target
        else:
            v = np.array(r["w"])[k-3:k-2]
            proposal = teacher.search.requests(e["x"],v)[0,:n,2::11]
        targets.append((e["horizon"],target))
        proposals.append((e["horizon"],proposal))
    assert len(targets)==23 and len(bank)==4
    early = np.array(pair.read(base.MODEL)["early"])
    for mode in ("signed","delay","lead"):
        bank.append(study.model(early[:2],mode))
    return dict(models=np.stack([actor.fit(targets),actor.fit(proposals)]),bank=bank)


def trial(ex,curve,engine,wave,pre,fit):
    law,i,film,b,ref = ex
    e = base.setup(b,curve,pre)
    p, = e["p"]
    if not wave:
        p[106] = 0.
    play,sim = engine
    models = np.array(fit["models"])
    x = np.concatenate([e["broad"][None],actor.rates(e["x"],e["horizon"],models)])
    u,q,slots = train.grade.evaluate(e,film,x,play,sim)
    uf,qf,frozen = train.grade.evaluate(e,film,x[:1],play,sim,"fixed")
    u,q = np.concatenate([u,uf]),np.concatenate([q,qf])
    start,end = e["r"]["start"],e["stop"]
    row = dict(panel=law,i=i,start=start,stop=end)
    assert end>=start+8 and start>=1
    for j,(k,s) in enumerate(zip(ROLES,slots+frozen,strict=True)):
        actual = body.measured(p,u[j],curve)
        np.testing.assert_allclose(actual[:-1,1:4],q[j],atol=1.e-8,rtol=0.)
        issued = u[j,start-1:start+7,1:4]
        enc = np.floor(q[j,start:start+8]/study.TICK+.5)
        error = actor.lesson(issued,enc,np.array(fit["bank"]))
        s["hits"] = s["hits"][s["hits"][:,3]>0,:5]
        tape = np.pad(u[j],((0,max(0,end+16-len(u[j]))),(0,0)),mode="edge")
        travel = np.linalg.norm(np.diff(body.measured(p,tape,curve)[end:end+16],axis=0),axis=1).sum()
        row[k] = dict(s,cue=actor.decide(error),errors=error,enc=enc,pitch=u[j,:,1:4].astype(int),
                      complete=travel,start=start,stop=end)
    return row


def main():
    files = inputs()
    if not MODEL.exists():
        fit = learn(files)
        sessions.base.write(MODEL,dict(**fit,pins=films.src.pins(files),cpu=pair.cpu()))
    files.append(MODEL)
    fit = pair.read(MODEL)
    pre = np.array(pair.read(old.MODEL)["models"]["broad"]["w"])
    data = pair.read(study.RESULT)
    examples = list(prior.additional(files))
    results = {}
    for key in ("original",*teacher.ARMS):
        z = None if key=="original" else np.array(data["curves"][key])
        with body.runtime(z) as engine:
            for wave in (True,False):
                name = key if wave else key+"_plain"
                rows = results[name] = [trial(ex,z,engine,wave,pre,fit) for ex in examples]
                print(name,[int(sum(r[k]["n"] for r in rows)) for k in ROLES],pair.cpu(),flush=True)
    sessions.base.write(RESULT,dict(rows=results,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
