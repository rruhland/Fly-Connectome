"""Require one movement change to work on multiple real practice observations."""
import os,sys
from time import process_time
from pathlib import Path

import numpy as np
from scipy.stats import qmc
from scipy.spatial.distance import cdist

from . import tt686_continual_repair as L, tt671_movement_pairs as M
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path("artifacts/tt688_shared_practice")
PLAN = ROOT/"protocol.json"
T,D,F = L.T,L.D,L.F
ROLES = ("optical","execution","shuffled","single")
K = 12


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = L.check()
    M.check()
    assert _read(M.ROOT/"fit.json")["bank"]==_hash(M.BANK)
    files = [Path(__file__),Path(L.__file__),Path(F.F.__file__),L.PLAN,L.ROOT/"summary.json",
             L.A.C.B.BANK,M.BANK,M.ROOT/"fit.json",T.MODEL,T.PLAN]
    _write(PLAN,dict(steps=p["steps"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Practice a common set of changes to TT655 on the 116 oblique TT686 A arrivals. Use "
             "16 signed pairs of four-mode joint drive changes in the TT671 covariance basis, each "
             "of length 1.5 in standard deviation coordinates. For a new observation find twelve "
             "neighbors in previous experience by optical distance or by combined optical and initial "
             "motor distance. Use at most two examples per past family. Require recovery on at least "
             "two distinct families with zero losses in this neighborhood. Select by gains, then good "
             "placements, then clipped cost. Compare practice using scrambled associations or the "
             "closest observation alone. Each A prediction omits the entire parent game and each "
             "shot is assessed once per method. Count a shared opportunity in hindsight only if a "
             "supported change would also save a held fault. If promising run fixed predictions on B "
             "without further fitting. Only the direct motor head and public observations are used "
             "for deployment, no evaluation-time search in physics.",
        gate="On A require at least 12 of 36 faults with a shared opportunity and >=4 net actual "
             "gains, <=3 losses and more legal than both controls. Pick the passing rule with highest "
             "legal then setup count. Require >=3 net gains, <=2 losses and beating both controls on "
             "the 101 separate B observations to pursue chronological acquisition. No fresh starts."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def offsets():
    a = qmc.Sobol(4,scramble=True,seed=688).random_base2(4)-.5
    w = 1.5*a/np.linalg.norm(a,axis=1,keepdims=True)
    with np.load(M.BANK) as z:
        d = w@z["b"]
    return np.vstack([np.zeros(50),d,-d])


def keys(x,body,drive,gain):
    # Reaction to the arm's current departure from its commanded posture.
    raw = drive[:5]-gain@T.B.body(*body)
    optical = L.V.L.key(x)
    return optical,np.r_[optical,raw/.8]


def run(stage,part):
    os.sched_setaffinity(0,{part})
    p = check()
    if stage:
        assert _read(ROOT/"stage-0.json")["selected"]
    path = ROOT/f"batch-{stage}-{part}.json.gz"
    if path.exists():
        assert _read(path)["protocol"]==_hash(PLAN)
        return
    data = _read(L.A.C.B.BANK)["rows"]
    changes = offsets()
    F.F.compiled()
    actor,stride = T.Policy(),D.prior.limits()[0]
    out = []
    with D.E.grade_environment() as g:
        for i in p["steps"][stage][part::4]:
            start = process_time()
            x,body = L.prepare(g,data[i])
            drive = actor.opt.predict(L.V.L.key(x))[-50:]
            opt,execution = keys(x,body,drive,actor.gain)
            scores = L.grade(g,actor,body,stride,drive+changes)
            out.append(dict(i=i,parent=data[i]["case"]["parent"],optical=opt.tolist(),
                            execution=execution.tolist(),grades=scores.tolist(),cpu=process_time()-start))
    _write(path,dict(rows=out,protocol=_hash(PLAN)))
    print(stage,part,len(out))


def collect(stage):
    p = check()
    rows,files = {},sorted(ROOT.glob(f"batch-{stage}-*.json.gz"))
    for path in files:
        v = _read(path)
        assert v["protocol"]==_hash(PLAN)
        for r in v["rows"]:
            assert r["i"] not in rows
            rows[r["i"]] = r
    assert sorted(rows)==sorted(p["steps"][stage])
    return [rows[i] for i in p["steps"][stage]],{f.name:_hash(f) for f in files}


def subset(dist,groups,n):
    out,c = [],{}
    for i in np.argsort(dist,kind="stable"):
        if not np.isfinite(dist[i]):
            break
        g = groups[i]
        if c.get(g,0)<2:
            out.append(int(i))
            c[g] = c.get(g,0)+1
            if len(out)==n:
                return out
    raise ValueError("insufficient neighboring games")


def decide(grades,groups,minimum):
    loss,ok,setup = grades.transpose(2,0,1)
    ok = ok.astype(bool)
    add = ok&~ok[:,:1]
    gains = add.sum(0)
    losses = (~ok&ok[:,:1]).sum(0)
    parents = np.sum([add[groups==g].any(0) for g in np.unique(groups)],axis=0)
    valid = (parents>=minimum)&(losses==0)
    valid[0] = True
    order = np.lexsort((np.clip(loss,-5.,10.).mean(0),-((setup>=1.)&ok).sum(0),-gains,~valid))
    return int(order[0]),valid


def assess(train,test,role):
    mode = "execution" if role=="execution" else "optical"
    groups = np.array([v["parent"] for v in train])
    distances = cdist([v[mode] for v in test],[v[mode] for v in train])
    scores = np.array([v["grades"] for v in train])
    rng = np.random.default_rng(688)
    predictions = []
    for query,dist in zip(test,distances,strict=True):
        valid = groups!=query["parent"]
        # Shuffle only among eligible training examples. No omitted outcome is ever moved in.
        if role=="shuffled":
            dist[valid] = rng.permutation(dist[valid])
        dist[~valid] = np.inf
        one = role=="single"
        ids = subset(dist,groups,1 if one else K)
        pick,possible = decide(scores[ids],groups[ids],1 if one else 2)
        y = np.array(query["grades"])
        predictions.append(dict(i=query["i"],pick=pick,neighbors=[train[j]["i"] for j in ids],
            enabled=int(possible.sum()-1),available=bool(np.any(y[possible,1])),
            legal=bool(y[pick,1]),high=bool(y[pick,1] and y[pick,2]>=1.),base=bool(y[0,1])))
    stats = dict(legal=sum(v["legal"] for v in predictions),active=sum(v["pick"]!=0 for v in predictions),
        high=sum(v["high"] for v in predictions),gains=sum(v["legal"] and not v["base"] for v in predictions),
        losses=sum(not v["legal"] and v["base"] for v in predictions),
        opportunities=sum(v["available"] and not v["base"] for v in predictions))
    return stats,predictions


def report(stage):
    train,files = collect(0)
    test = train
    roles = ROLES
    if stage:
        test,more = collect(stage)
        files.update(more)
        roles = (_read(ROOT/"stage-0.json")["selected"],*ROLES[2:])
        assert not set(v["parent"] for v in train).intersection(v["parent"] for v in test)
    y = np.array([v["grades"] for v in test])
    ref = _read(L.ROOT/f"stage-{stage}.json.gz")["attempts"]
    np.testing.assert_allclose(y[:,0],np.array([v["grades"][0] for v in ref]),rtol=0,atol=1.e-7)
    stats,results = {},{}
    for name in roles:
        stats[name],results[name] = assess(train,test,name)
    baseline = int(y[:,0,1].sum())
    control = max(stats[k]["legal"] for k in ROLES[2:])
    passing = [k for k in roles[:-2] if stats[k]["legal"]>=baseline+4-stage
               and stats[k]["losses"]<=3-stage and stats[k]["legal"]>control
               and (stage or stats[k]["opportunities"]>=12)]
    pick = max(passing,key=lambda k:(stats[k]["legal"],stats[k]["high"])) if passing else None
    f = ROOT/f"decisions-{stage}.json.gz"
    _write(f,results)
    out = dict(protocol=_hash(PLAN),files=files,decisions=_hash(f),selected=pick,stats=stats,
        base=baseline,any_legal=int(y[:,:,1].any(1).sum()),cpu=sum(v["cpu"] for v in test))
    _write(ROOT/f"stage-{stage}.json",out)
    print(baseline,out["any_legal"],stats,pick,out["cpu"])


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
    elif len(sys.argv)==3:
        run(int(sys.argv[1]),int(sys.argv[2]))
    else:
        report(int(sys.argv[1]))
