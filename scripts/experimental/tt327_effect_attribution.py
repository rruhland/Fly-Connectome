"""Break only the association between incoming motion and earned effect in TT323."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import tt323_partial_feedback as base
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt327_effect_attribution")
PLAN = ROOT / "protocol.json"
DECK = ROOT / "short-plan.json"
KEYS = ("normal","patch_velocity","delta_ball")
SHUFFLES = {"shuffle_a": 32701, "shuffle_b": 32702}
ROLES = ("average", *SHUFFLES)


def seal():
    original = base.checked()
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p["inputs"].items()):
            raise ValueError("Underlying controller or original evidence changed")
        return p
    labels = [r for r in _read(base.prior.DAT)["labels"] if r["split"]=="train"]
    source_ids = np.array([r["release"] for r in labels])
    perms = {}
    for name,seed in SHUFFLES.items():
        cost=np.random.default_rng(seed).uniform(size=(len(labels),len(labels)))
        cost[source_ids[:,None]==source_ids[None,:]] += len(labels)+1
        idx,perm = linear_sum_assignment(cost)
        if not np.array_equal(idx,np.arange(len(labels))) or np.any(source_ids==source_ids[perm]):
            raise ValueError("Effect shuffle lacked complete cross-release support")
        perms[name] = perm.tolist()
    average = {k:np.mean([r[k] for r in labels],axis=0) for k in KEYS}
    average["normal"] /= np.linalg.norm(average["normal"])
    inputs = [base.PLAN,base.DECK,base.RESULT,base.ROOT/"partial.json.gz",
              base.ROOT/"control.json.gz",base.prior.DAT,Path(base.__file__),Path(base.prior.__file__)]
    p = dict(inputs={str(f):_hash(f) for f in inputs}, source_ids=source_ids.tolist(), permutations=perms,
             average_effect={k:v.tolist() for k,v in average.items()}, cards=original["cards"],
             scope="Post-success mechanism check on all four TT323 known ordinary launches and seeds. "
                    "Keep the controller, public forecasts, memory, empirical motor envelope and score. "
                    "Only replace the conditional physical effect labels with a fixed training average "
                    "or cross-release permutations of their original intact triples. A flat result means "
                    "the existing ordinary rescue does not demonstrate context-specific effect learning.")
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,p)
    _write(DECK,dict(assessment=[s["card"] for s in p["cards"]],cap=base.CAP,protocol=_hash(PLAN)))
    return p


def controller(role, p):
    original = base.Partial
    class Counterfactual(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            factual = self.training
            if [r["release"] for r in factual]!=p["source_ids"]:
                raise ValueError("Movement source order changed")
            self.training=[]
            for i,r in enumerate(factual):
                effects = p["average_effect"] if role=="average" else factual[p["permutations"][role][i]]
                self.training.append({**r,**{k:effects[k] for k in KEYS}})
    return Counterfactual


def play(role):
    p = seal()
    base_plan = base.checked()
    with (patch.object(base,"Partial",controller(role,p)),patch.object(base,"ROOT",ROOT),
          patch.object(base,"DECK",DECK),patch.object(base,"seal",lambda:base_plan)):
        base.run(role)


def report():
    p = seal()
    result = {}
    for role in ("control","partial",*ROLES):
        root = ROOT if role in ROLES else base.ROOT
        src = root/(role+".json.gz")
        d = _read(src)
        deck = DECK if role in ROLES else base.DECK
        if (d["cards"]!=[r["card"] for r in p["cards"]] or d["plan_sha256"]!=_hash(deck)
            or d["carry_sha256"]!=_hash(base.prior.earlier.SOURCE) or d["cap"]!=base.CAP
            or d["checkpoint_sha256"]!=_hash(base.stock.weights(src))):
            raise ValueError("Changed branch or course")
        rows=[]
        for target,r in zip(p["cards"],d["rows"],strict=True):
            observed=r["tt323"]
            if not observed["same_first"] or observed["incoming"]!=target["exact_input"]:
                raise ValueError("Physical incoming flight changed")
            hit=observed["actual_touch"]
            departure=next((e for e in r["events"] if hit and e["kind"]=="separation"
                 and e.get("collider")=="learner_racket" and e["time"]>=hit["time"]),None)
            rows.append(dict(id=r["shot"]["id"],paid=observed["own_return"],answered=observed["answered"],
                             cue=observed["cue"]["tick"] if observed["cue"] else None, end=observed["end"],
                             changes=len(observed["changed"]),contact=hit["ball"] if hit else None,
                             departure=departure["velocity"] if departure else None,actions=base.digest_json(r["actions"]),
                             first=observed["incoming"],score=[r["score"]["learner"],r["score"]["opponent"]]))
        result[role]=rows
    _write(ROOT/"results.json",result)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal",*ROLES,"report"))
    s=parser.parse_args().stage
    if s=="seal":seal()
    elif s=="report":report()
    else:play(s)
