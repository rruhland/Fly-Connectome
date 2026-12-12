"""Acquire focused lessons on physical oblique arrivals, with and without the pupil's own motion."""
import os,sys
from pathlib import Path
from time import process_time
import numpy as np
from . import tt679_followup_check as C
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

D,F,T = C.D,C.F,C.T
ROOT = Path("artifacts/tt680_oblique_lessons")
PLAN = ROOT/"protocol.json"
SEED = 68095
ROLES = ("prior","mixed")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    C.check()
    result = _read(C.ROOT/"summary.json")
    assert result["advance"]
    data = _read(C.B.BANK)["rows"]
    groups = {}
    for i,r in enumerate(data):
        if abs(r["history"][24]["x"][3])>.5:
            groups.setdefault(r["case"]["parent"],[]).append(i)
    pilot = sorted(i for g in groups.values() for i in sorted(g,key=lambda j:digest_json([SEED,j]))[:2])
    rest = sorted(set(sum(groups.values(),[]))-set(pilot))
    paths = [Path(__file__),Path(F.__file__),Path(F.F.__file__),C.PLAN,C.ROOT/"summary.json",C.B.BANK,
             T.MODEL,T.PLAN,*sorted(C.ROOT.glob("grades-*.json.gz"))]
    _write(PLAN,dict(pilot=pilot,rest=rest,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="First two hash-ranked oblique TT678 receipts per parent, then remaining oblique if passed. "
               "At cue+10 compute ten-control closed-loop drive from earlier TT476 experience. Convert "
               "the actual subsequent physical commands, successful or failed, into a feedback drive "
               "for retrospective practice. Both teachers see eight antithetic pairs from the earlier "
               "motor covariance. For six additional trials compare three more pairs with an equal "
               "budget of movements interpolating or extrapolating toward the actual pupil drive. "
               "Grade original and best three alternatives in two additional TT38 training ball "
               "conditions. Select with TT666 retention rule. Log all outcomes and training inputs. "
               "A candidate learned on this same ball is never used as a policy output on it.",
        gate="Continue the better teacher by total legal then number of good setups, breaking ties "
             "toward prior. Require >=85% legal, >=68% legal with setup >=1m and >=10 points more "
             "robust triples than unmodified TT655. On the full bank demand the same thresholds. "
             "Require >=3 additional good setups or legal returns in pilot for benefit of pupil tapes. "
             "Only graded successful lessons enter a subsequent direct learner. No qualification."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def replay_drive(row,gain):
    h = row["history"]
    state = np.stack([T.B.body(h[i]["q"],h[i-1]["q"],h[i]["ref"]) for i in range(24,34)])
    return (np.array(row["actions"][:10])[:,:5]+state@gain.T).ravel()


def proposals(row,actor,i):
    k,q,ref = D.packet(row)
    base,factors = F.prior(actor.opt,k[:6])
    rng = np.random.default_rng([SEED,i])
    common = np.vstack([base,F.propose(base,factors,rng)])
    extra = .68*rng.normal(size=(3,len(factors)))@factors
    delta = replay_drive(row,actor.gain)-base
    blend = base+np.array([.25,.5,.75,1.,1.25,-.25])[:,None]*delta
    return np.vstack([common,base+extra,base-extra,blend])


def practice(grader,actor,r,i,roles,stride):
    _,q,ref = D.packet(r)
    prev = np.array(r["history"][23]["q"])
    D.T.fast.load_state(grader,r["history"],24)
    drives = proposals(r,actor,i)
    def trial(ids):
        return F.grade(grader,drives[ids],actor.gain,q,prev,ref,stride)
    ids = {role:np.r_[:17,17:23] if role=="prior" else np.r_[:17,23:29] for role in roles}
    used = np.unique(np.concatenate(list(ids.values())))
    results = np.zeros((29,3))
    results[used] = trial(used)
    picks = {}
    for role,v in ids.items():
        best = v[1:][np.argsort(F.rank(*results[v[1:]].T))[:3]]
        picks[role] = np.r_[0,best]
    final = np.unique(np.concatenate(list(picks.values())))
    twin = grader.engine.twin
    ball,vel = twin.ball.copy(),twin.velocity.copy()
    spin = twin.data.qvel[twin._ball_dof+3:twin._ball_dof+6]
    old = spin.copy()
    full = np.tile(results,(3,1,1))
    try:
        for n,sign in enumerate((-1.,1.),1):
            twin.ball[:] = ball+sign*F.OFFSET[:3]
            twin.velocity[:] = vel+sign*F.OFFSET[3:]
            spin[:] = old+[16.+17.*sign,0.,0.]
            full[n,final] = trial(final)
    finally:
        twin.ball[:],twin.velocity[:],spin[:] = ball,vel,old
    chosen = {k:int(v[F.choose(full[:,v])]) for k,v in picks.items()}
    return dict(i=i,arrival=r["case"]["arrival"],parent=r["case"]["parent"],chosen=chosen,
                used=used.tolist(),outcomes=results[used].tolist(),final=final.tolist(),
                grades=full[:,final].tolist(),original=drives[0].tolist(),
                targets={k:drives[j].tolist() for k,j in chosen.items()})


def run(part,phase):
    os.sched_setaffinity(0,{part})
    p = check()
    roles = ROLES
    if phase=="rest":
        pilot = _read(ROOT/"pilot.json")
        assert pilot["advance"] and pilot["protocol"]==_hash(PLAN)
        roles = (pilot["selected"],)
    f = ROOT/f"{phase}-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    F.F.compiled()
    actor = T.Policy()
    stride = D.prior.limits()[0]
    data = _read(C.B.BANK)["rows"]
    rows = []
    with D.E.grade_environment() as grader:
        for i in p[phase][part::4]:
            start = process_time()
            result = practice(grader,actor,data[i],i,roles,stride)
            rows.append(dict(result,cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),rows=rows))
    print(len(rows),flush=True)


def collect(phase):
    p = check()
    files = sorted(ROOT.glob("pilot-*.json.gz"))
    ids = p["pilot"]
    if phase=="rest":
        files += sorted(ROOT.glob("rest-*.json.gz"))
        ids = sorted(ids+p["rest"])
    rows = []
    for f in files:
        v = _read(f)
        assert v["protocol"]==_hash(PLAN)
        rows.extend(v["rows"])
    rows.sort(key=lambda v:v["i"])
    assert [v["i"] for v in rows]==ids
    return rows,files


def grades(v,role):
    idx = 0 if role=="base" else v["chosen"][role]
    return np.array(v["grades"])[:,v["final"].index(idx)]


def report(phase):
    rows,files = collect(phase)
    prior = {r["i"]:r for f in sorted(C.ROOT.glob("grades-*.json.gz")) for r in _read(f)["rows"]}
    roles = ROLES if phase=="pilot" else (_read(ROOT/"pilot.json")["selected"],)
    stats = {}
    for role in ("base",*roles):
        s = np.array([grades(r,role) for r in rows])
        if role=="base":
            np.testing.assert_allclose(s[:,0],[prior[r["i"]]["direct"] for r in rows],rtol=0,atol=1.e-8)
            baseline = s
        assert np.all(s[:,:,1].sum(1)>=baseline[:,:,1].sum(1)) and np.all(s[:,0,1]>=baseline[:,0,1])
        stats[role] = dict(legal=int(s[:,0,1].sum()),high=int((s[:,0,2]>=1.).sum()),
                           robust=int(s[:,:,1].all(1).sum()),triple_high=int((s[:,:,2]>=1.).all(1).sum()))
    selected = max(roles,key=lambda k:(stats[k]["legal"],stats[k]["high"]))
    a = stats[selected]
    n = len(rows)
    advance = a["legal"]>=.85*n and a["high"]>=.68*n and a["robust"]>=stats["base"]["robust"]+.10*n
    result = dict(advance=advance,n=n,stats=stats,selected=selected,cpu=sum(r["cpu"] for r in rows),
                  trials=sum(len(r["used"])+2*len(r["final"]) for r in rows))
    print(result)
    _write(ROOT/f"{phase}.json",dict(result,protocol=_hash(PLAN),files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
    elif sys.argv[1]=="report":
        report(sys.argv[2])
    else:
        run(int(sys.argv[2]),sys.argv[1])
