"""One-pass correction of feedback movements with exact retention at previously earned inputs."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt680_oblique_lessons as A, tt675_angle_practice as V
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T,D,F = A.T,A.D,A.F
ROOT = Path("artifacts/tt686_continual_repair")
PLAN = ROOT/"protocol.json"
WIDTH = .48
ROLES = ("carry","reset","free")
SPEED = .18


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    lessons,files = A.collect("rest")
    verify = _read(A.ROOT/"rest.json")
    assert verify["advance"] and all(verify["files"][f.name]==_hash(f) for f in files)
    order = sorted(set(v["parent"] for v in lessons),key=lambda g:digest_json([686,g]))
    steps = [[v["i"] for g in gs for v in lessons if v["parent"]==g]
             for gs in (order[:len(order)//2],order[len(order)//2:])]
    paths = [Path(__file__),Path(V.__file__),Path(F.__file__),Path(F.F.__file__),Path(A.__file__),
             T.PLAN,T.MODEL,A.PLAN,A.C.B.BANK,A.ROOT/"rest.json",*files]
    _write(PLAN,dict(steps=steps,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Walk the 217 archived oblique TT678 windows in two blocks of disjoint parents in "
               "hash order, then archive order within each parent. Simulate each current direct policy "
               "in TT656 before revealing the TT680 lesson. Keep its successful drive, otherwise "
               "restore a successful prior if present, else take the acquired TT680 drive if successful. "
               "A sequential Gaussian kernel update on the six optical coordinates projects each "
               "innovation away from previous successes, including newly coached ones. Compare a reset "
               "at the second block, and an unprojected update with no protection of previous wins. "
               "After each block freeze. Measure retention on A originals and transfer to two synthetic "
               "changes of +/-0.18 m/s sideways speed preserving anticipated crossing width as TT675. "
               "Only these synthetic probes change the camera packet, keeping the original posture. "
               "All rehearsal is isolated and nominal. There is no access to the TT680 answer before "
               "the learner's attempt on that row. All arms share the earlier TT655 prior.",
        gate="Local skill acquisition requires >=10 net legal gains vs prior on synthetic A after "
             "both stages, <=2 losses in total legal count after B vs after A on those variations, "
             "and retention of all originally earned A labels. Forward transfer to real observations "
             "requires >=3 more legal on B before each update than both reset and the fixed prior, "
             "and no decrease on A vs prior before each update. Require both for native promotion. "
             "No live or qualification claims."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


class Memory:
    def __init__(self,protected=True):
        self.protected = protected
        self.x = np.empty((0,6))
        self.c = np.empty((0,50))
        self.inv = np.empty((0,0))

    def kernel(self,x):
        return np.exp(-.5*np.sum(((self.x-x)/WIDTH)**2,axis=1))

    def delta(self,x):
        return self.kernel(x)@self.c

    def learn(self,x,innovation):
        # Schur complement of the enlarged, unit-diagonal kernel matrix.
        if self.protected:
            k = self.kernel(x)
            v = self.inv@k
            scale = 1.-k@v
            if scale<1.e-8:
                return False
            basis = np.r_[-v,1.]
            self.inv = np.pad(self.inv,((0,1),(0,1)))+np.outer(basis,basis)/scale
            self.c = np.vstack([self.c,np.zeros(50)])+np.outer(basis,innovation)/scale
        else:
            if not np.any(innovation):
                return True
            self.c = np.vstack([self.c,innovation])
        self.x = np.vstack([self.x,x])
        return True


def prepare(g,row):
    h = row["history"][:25]
    _,q,ref = D.packet(row)
    D.T.fast.load_state(g,h,24)
    return np.asarray(h[-1]["x"]), (q,np.asarray(h[-2]["q"]),ref)


def grade(g,actor,body,stride,drives):
    return F.grade(g,np.array(drives),actor.gain,*body,stride)


def update(mem,k,change,ok,lesson):
    if ok:
        return "kept" if mem.learn(k,np.zeros(50)) else "duplicate"
    if A.grades(lesson,"base")[0,1]:
        target,tag = np.zeros(50),"restored"
    elif A.grades(lesson,"prior")[0,1]:
        target = np.subtract(lesson["targets"]["prior"],lesson["original"])
        tag = "coached"
    else:
        return "unresolved"
    return tag if mem.learn(k,target-change) else "duplicate"


def observe(g,actor,r,lesson,stride,memories):
    x,body = prepare(g,r)
    k = V.L.key(x)
    prior = actor.opt.predict(k)[-50:]
    d = np.stack([m.delta(k) for m in memories])
    scores = grade(g,actor,body,stride,prior+np.vstack([np.zeros(50),d]))
    np.testing.assert_allclose(prior,lesson["original"],atol=1.e-9,rtol=0)
    np.testing.assert_allclose(scores[0],A.grades(lesson,"base")[0],atol=1.e-7,rtol=0)
    events = [update(m,k,change,s[1],lesson) for m,change,s in zip(memories,d,scores[1:],strict=True)]
    return dict(i=lesson["i"],events=events,grades=scores.tolist())


def probe(g,actor,row,stride,memories):
    x,body = prepare(g,row)
    twin = g.engine.twin
    np.testing.assert_array_equal(np.r_[twin.ball,twin.velocity],x)
    values = []
    for shift in (0.,-SPEED,SPEED):
        y = V.rotate(x,shift,True)
        twin.ball[:],twin.velocity[:] = y[:3],y[3:]
        k = V.L.key(y)
        prior = actor.opt.predict(k)[-50:]
        ds = [prior]+[prior+m.delta(k) for m in memories]
        values.append(grade(g,actor,body,stride,ds).tolist())
    return values


def run():
    p = check()
    data = _read(A.C.B.BANK)["rows"]
    lessons = {v["i"]:v for v in A.collect("rest")[0]}
    assert sorted(sum(p["steps"],[]))==sorted(lessons)
    assert not set(lessons[i]["parent"] for i in p["steps"][0]).intersection(
        lessons[i]["parent"] for i in p["steps"][1])
    F.F.compiled()
    actor = T.Policy()
    stride = D.prior.limits()[0]
    memories = [Memory(),Memory(),Memory(False)]
    with D.E.grade_environment() as g:
        for stage,ids in enumerate(p["steps"]):
            start = process_time()
            if stage:
                memories[1] = Memory()
            attempts = [observe(g,actor,data[i],lessons[i],stride,memories) for i in ids]
            train = process_time()-start
            f = ROOT/f"skills-{stage}.npz"
            np.savez_compressed(f,**{k+str(i):getattr(m,k) for k in ("x","c","inv")
                                     for i,m in enumerate(memories)})
            probes = [probe(g,actor,data[i],stride,memories) for i in p["steps"][0]]
            _write(ROOT/f"stage-{stage}.json.gz",dict(protocol=_hash(PLAN),skills=_hash(f),attempts=attempts,
                probes=probes,train=train,cpu=process_time()-start))
            print(stage,len(attempts),train,process_time()-start,flush=True)


def counts(ok):
    return dict(legal=ok.sum(0).tolist(),gain=(ok&~ok[:,0:1]).sum(0).tolist(),
                loss=(~ok&ok[:,0:1]).sum(0).tolist())


def report():
    p = check()
    stages = []
    for stage,ids in enumerate(p["steps"]):
        f = ROOT/f"stage-{stage}.json.gz"
        v = _read(f)
        assert v["protocol"]==_hash(PLAN) and v["skills"]==_hash(ROOT/f"skills-{stage}.npz")
        assert [r["i"] for r in v["attempts"]]==ids
        attempt = np.array([r["grades"] for r in v["attempts"]])[:,:,1].astype(bool)
        probe_ok = np.asarray(v["probes"])[:,:,:,1].astype(bool)
        events = np.array([r["events"] for r in v["attempts"]])
        if not stage:
            np.testing.assert_array_equal(attempt[:,1],attempt[:,2])
            earned = np.isin(events[:,0],["kept","restored","coached"])
        stages.append(dict(n=len(ids),first=counts(attempt),old=counts(probe_ok[:,0]),
            lost_earned=(~probe_ok[earned,0]).sum(0).tolist(),earned=int(sum(earned)),
            angles=counts(probe_ok[:,1:].reshape(-1,4)),cpu=v["cpu"],train=v["train"],
            outcomes={k:(events==k).sum(0).tolist() for k in np.unique(events)},file=_hash(f)))
    a,b = stages
    al,bl = a["angles"]["legal"],b["angles"]["legal"]
    first = b["first"]["legal"]
    local = bl[1]>=bl[0]+10 and bl[1]>=al[1]-2 and b["lost_earned"][1]==0
    forward = first[1]>=max(first[0],first[2])+3 and a["first"]["legal"][1]>=a["first"]["legal"][0]
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),order=["prior",*ROLES],stages=stages,
                                    local=local,forward=forward,advance=local and forward))
    print(stages,local,forward)


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
    else:
        if sys.argv[1]=="run":
            run()
        report()
