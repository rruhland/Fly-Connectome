"""Can counterfactual labels teach which earlier movements will transfer?

Only training calls the optical teacher. The pupil sees source and current
sensory keys, disagreement and motor displacements. It has no dynamics model.
"""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt623_label_fidelity as prior
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

L,A,S,mentor = prior.L,prior.A,prior.S,prior.mentor
ROOT = Path("artifacts/tt624_demonstration_value")
PLAN = ROOT/"protocol.json"
GROUPS = [(0,1,2)]+[(i,) for i in range(7)]+list(combinations(range(7),2))
SEED = 624676


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = prior.check()
    summary = prior.ROOT/"summary.json"
    assert _read(summary)["passes"]
    files = [Path(__file__),Path(prior.__file__),Path(L.__file__),prior.PLAN,L.BANK,summary]
    files.extend(sorted(prior.ROOT.glob("trial-*.json")))
    out = dict(cases=p["cases"],groups=GROUPS,seed=SEED,
               pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
               method="Single training replay to the public late cue. Ask the optical training teacher about "
                      "seven nearest distinct demonstration strokes, 21 pair averages, and the TT619 mean. "
                      "Learn to rank candidates using the difference between current and retrieved sensor packets, "
                      "source disagreement, motion and public state. Train a direct conditional reward readout "
                      "without a dynamics model or backprop. Equal-parent grouped validation holding out one fifth "
                      "of starting releases. No true physical labels used in fitting. Require held nominal improvement "
                      "before commissioning actual actions. Compare to training with rewards permuted within parent.",
               fit="ExtraTreesRegressor 160 trees, minimum leaf 5, sqrt feature fraction, target .8 legal + "
                   ".2 clipped desirability from loss, five splits grouped by original release, seed fixed. "
                   "Deploy one argmax, prefer earlier group for exact ties. Evaluate novelty against first group.",
               gate="Require >=5 more nominal legal over the TT619 mean on all 55 and >=4 more than shuffled, "
                    ">=60% within-parent legal vs fault ordering averaged per informative held arrival. "
                    "If passed, next test physically on the separate 43 TT620 approaches. Otherwise stop this ranker.")
    _write(PLAN,out)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    prior.check()
    return p


def neighbors(bank,x,q,ref):
    key = L.code.query(x,q,ref)
    d,i = bank.tree.query(key,min(bank.n,160))
    offset = np.maximum(0.,np.linalg.norm(bank.key[bank.n:]-key,axis=1)-.10)
    order = np.r_[i,np.arange(bank.n,len(bank.key))]
    ids,seen = [],set()
    for j in order[np.argsort(np.r_[d,offset],kind="stable")]:
        if bank.leg[j] in seen:
            continue
        seen.add(bank.leg[j])
        ids.append(int(j))
        if len(ids)==7:
            return ids
    raise ValueError("Insufficient distinct motor examples")


def features(bank,ids,x,q,ref,prev):
    key = L.code.query(x,q,ref)
    rows = []
    for group in GROUPS:
        ix = [ids[j] for j in group]
        delta = bank.key[ix]-key
        motion = bank.ref[ix]
        path = motion.mean(0)
        rows.append(np.r_[key,(q-prev)[:5],delta.mean(0),abs(delta).mean(0),
                          np.linalg.norm(delta,axis=1).mean(),np.linalg.norm(delta.mean(0)),
                          path[0]-ref[:5],path[2]-ref[:5],path[4]-ref[:5],
                          path[4]-path[0],motion.std(0).mean(0),len(ix)])
    return np.stack(rows)


def example(i,c,bank):
    start = process_time()
    coach = mentor.TEACHER
    coach.begin()
    src = A.grade_record(c["origin"],c["point"])
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(src["shot"],card=src["card"])
    a.partner.reset(seed=src["card"]["seed"])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    t0 = _read(Path(c["receipt"]))["cut"]["t"]
    with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
        for t in range(t0+11):
            q = a.joints.copy()
            _,x,_,_,_ = eye.step(t,wide,q)
            coach.engine.observe(t,eye.base.eye,q,ref.copy())
            if t==t0+10:
                break
            u = np.asarray(src["actions"][t])
            _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
            assert not done and not cap
            ref = np.clip(ref+stride*u,lo,hi)
            prev = q
    old = _read(prior.ROOT/f"trial-{i:02}.json")
    assert digest_json([x.tolist(),q.tolist(),ref.tolist()])==old["packet"]
    ids = neighbors(bank,x,q,ref)
    assert ids[:3]==old["ids"]
    rows = list(coach.priors.rows)+list(coach.priors.online)
    full = np.array([rows[j][1] for j in ids])
    np.testing.assert_array_equal(full[:,:5,:5],bank.ref[ids])
    full[:,:,5] = ref[5]
    actions = [full[list(g)].mean(0) for g in GROUPS]
    assert coach.engine.sync()
    coach.in_rank,coach.metrics,coach.decision_tick = False,{},t
    pre = process_time()
    loss,legal,_,_,_ = coach.trial(actions,long=True)
    assert np.isfinite(loss).all() and bool(legal[0])==old["pred"]["demo-mean"]["legal"]
    np.testing.assert_allclose(loss[0],old["pred"]["demo-mean"]["loss"],rtol=0.,atol=1e-10)
    return dict(i=i,protocol=_hash(PLAN),ids=ids,x=x.tolist(),q=q.tolist(),ref=ref.tolist(),
                prev=prev.tolist(),loss=loss.tolist(),legal=legal.tolist(),
                batch_s=process_time()-pre,cpu=process_time()-start)


def run(part):
    p = check()
    with np.load(L.BANK) as data:
        bank = L.Library(data)
    with S.C.speed.fast_court():
        mentor.worker([part],"teacher")
        for i in range(part,len(p["cases"]),4):
            f = ROOT/f"train-{i:02}.json"
            if not f.exists():
                _write(f,example(i,p["cases"][i],bank))
            z = _read(f)
            assert z["protocol"]==_hash(PLAN)
            print(i,sum(z["legal"]),round(z["batch_s"],3),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
