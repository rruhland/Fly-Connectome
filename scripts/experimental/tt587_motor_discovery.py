"""Acquire five-joint movements on balls where every earlier motor direction physically failed."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt573_expanded_course as history
from . import tt576_prospective_effect as optical
from . import tt583_local_memory as memory
from . import tt584_population_motor as broad
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt587_motor_discovery")
PLAN = ROOT / "protocol.json"
DEVELOP = (12432, 6301, 15302)


def unit_rows(m):
    return m / np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-7)


def proposals(rng,count):
    items = []
    for _ in range(count//2):
        # A broad motor change plus a second change driven by present optical depth.
        raw = rng.normal(size=(2,5))
        common, variation = unit_rows(raw)
        law = .68 * unit_rows(np.array([common + .75*variation,common - .75*variation]))
        items.extend([law.tolist(),(-law).tolist()])
    return items


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        return _read(PLAN)
    candidates = []
    for c in history.check()["practice"]:
        if not any(_read(history.dest(c,k))["target"]["legal"] for k in range(13)):
            candidates.append(c)
    by_id = {c["id"]: c for c in candidates}
    if len(candidates)!=9 or not set(DEVELOP)<=set(by_id):
        raise ValueError("Fixed prior evidence for nine wholly unresolved motor cases changed")
    held = sorted((c for c in candidates if c["id"] not in DEVELOP),key=lambda c:digest_json([58712,c["id"]]))
    rng = np.random.default_rng(587113)
    banks = {c["id"]:proposals(rng,16 if c["id"] in DEVELOP else 4) for c in candidates}
    release_count = len({c["parent_id"] for c in candidates})
    if release_count != len(candidates):
        raise ValueError("Same parent repeated in acquisition and assessment")
    p = dict(develop=[by_id[k] for k in DEVELOP],held=held,banks=banks,source=_hash(Path(__file__)),
             prior=_hash(history.PLAN),reference=_hash(optical.ROOT/"held-camera.json"),
             objective="All nine physical failures of TT553 plus all twelve previously tried direct motor alternatives. "
             "Practice on three, then test the very first four earlier experience proposals vs four symmetric new cold proposals "
             "on six distinct held parents without updating from them. Proposals use only actually measured public velocity, "
             "own encoders and feedback outcome. Advance on genuine new physical capability; distinguish it from independent transfer.")
    _write(PLAN,p)
    return p


class Feedback:
    def __init__(self, law):
        self.law = np.asarray(law)

    def __call__(self, unused, x, q, ref, stride, lo, hi, u, previous):
        if x is None:
            return u
        amount = broad.envelope(x)
        if not amount:
            return u
        mix = np.clip((-x[1]-.60)/.90,0.,1.)
        change = self.law[0]*(1.-mix)+self.law[1]*mix
        out = u.copy()
        out[:5] = history.A.receipts.rails.limit_signed(u[:5]+amount*change,ref[:5],stride[:5],lo[:5],hi[:5])
        return out


def public_quality(row,center,precision):
    flight = optical.first_effect(row)
    if flight is None:
        return -1.
    error = np.asarray(flight)-center
    return float(1/(1+np.sqrt(max(0.,error@precision@error))))


def file(stage,idx,role,j):
    return ROOT/f"{stage}-{idx:02d}-{role}-{j:02d}.json.gz"


def rank_transfer(cut, case, plan):
    query = memory.public_state(cut)
    examples = []
    for i,c in enumerate(plan["develop"]):
        for j in range(len(plan["banks"][str(c["id"])])):
            z = _read(file("practice",i,"search",j))
            examples.append(z)
    # A release gets one position in the initial rotation before another recommendation
    # from that same release. Similarity and physical success decide within that order.
    features = np.array([z["cue"] for z in examples])
    scale = np.maximum(np.ptp(features,axis=0),np.r_[[.06,.06,.06,.25,.25,.25],np.full(5,.04),np.full(5,.025),np.full(5,.01)])
    def key(z):
        near = float(np.mean(((query-z["cue"])/scale)**2))
        return (z["legal"],z["following"],z["quality"]-.05*min(near,6.))
    ordered = sorted(examples,key=key,reverse=True)
    diverse = []
    seen = set()
    for z in ordered:
        if z["id"] not in seen:
            diverse.append(z)
            seen.add(z["id"])
    # A never-paid source must not displace an actually successful motor merely
    # to fill its source quota.
    priority = [z for z in diverse if z["legal"]]
    priority.extend(z for z in ordered if z not in priority)
    return [dict(law=z["law"],source=z["id"],sample=z["sample"]) for z in priority[:4]]


def practice(core,stage):
    plan = seal()
    if plan["source"]!=_hash(Path(__file__)):
        raise ValueError("Sealed method changed")
    arena = history.A
    arena.S.C.worker([core])
    camera = _read(optical.ROOT/"held-camera.json")
    center, precision = np.asarray(camera["center"]), np.linalg.inv(camera["covariance"])
    cases = plan["develop"] if stage=="practice" else plan["held"]
    for i,c in enumerate(cases):
        archived = _read(history.dest(c,0))
        frozen = plan["banks"][str(c["id"])]
        independent = [dict(law=law,source=None,sample=None) for law in frozen]
        arms = {"search":independent} if stage=="practice" else {"cold":independent,"warm":rank_transfer(archived["cut"],c,plan)}
        with patch.object(arena.S.M.C.core,"draw",arena.DRAW),arena.S.C.NEAR.local.partner.enabled([]):
            snap = arena.snapshot(c)
            base = arena.branch(c,"zero",None,{},snap)
            if any(base[k]!=archived[k] for k in ("cut","events","actual_suffix","target")):
                raise ValueError("Failed to reconstitute original untreated physical ball")
            for arm,options in arms.items():
                for j,option in enumerate(options):
                    dest = file(stage,i,arm,j)
                    if dest.exists():
                        continue
                    motor = Feedback(option["law"])
                    with patch.object(arena.skill,"direct",motor):
                        trial = arena.branch(c,"paired",None,{"paired":None},snap)
                    target = trial["target"]
                    if not trial["scorable"] or target["incoming"]!=base["target"]["incoming"] or trial["cut"]!=base["cut"]:
                        raise ValueError("Alternative did not play the same real receive")
                    quality = public_quality(trial,center,precision)
                    _write(dest,dict(id=c["id"],sample=j,cue=memory.public_state(base["cut"]).tolist(),
                                     law=option["law"],source=option["source"],source_sample=option["sample"],
                                     legal=target["legal"],answered=target["powered"],following=target["next_legal"] is True,
                                     quality=quality,trial=trial,protocol=_hash(PLAN)))
                    print(stage,c["id"],arm,j,target["legal"],round(quality,3),flush=True)


def report():
    p=seal()
    out={}
    for stage,cases,arms,n in (("practice",p["develop"],("search",),16),("held",p["held"],("cold","warm"),4)):
        lines=[]
        for i,c in enumerate(cases):
            summary={}
            for arm in arms:
                trials=[_read(file(stage,i,arm,j)) for j in range(n)]
                paid=[j+1 for j,z in enumerate(trials) if z["legal"]]
                summary[arm]=dict(first=min(paid,default=None),paid=len(paid),answered=sum(r["answered"] for r in trials),
                                  following=sum(r["following"] for r in trials))
            lines.append(dict(id=c["id"],width=c["width"],arms=summary))
        out[stage]=lines
    _write(ROOT/"results.json",out)
    print(out)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("seal","practice","held","report"))
    cli.add_argument("--core",type=int,default=1)
    a=cli.parse_args()
    practice(a.core,a.stage) if a.stage in ("practice","held") else globals()[a.stage]()
