"""Run the sealed native TT506 transfer and retention panels, and audit actuated response."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt506_onset_memory as study
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

stock = study.stock
base = stock.base
match = stock.incumbent.match
witness = stock.incumbent.native
ROOT = study.ROOT
ROLES = ("residual","phased","memory")


class Compare(study.Player):
    """Shadow TT503 on the same live public plant, without issuing its command."""

    def __init__(self, role):
        super().__init__(role)
        self.same_plant = stock.Player("phased")
        self.commands = np.zeros(6,dtype=int)
        self.different = np.zeros(6,dtype=int)
        self.material = np.zeros(6,dtype=int)
        self.max_delta = np.zeros(6)

    def command(self,*packet):
        u = super().command(*packet)
        ordinary = self.same_plant.command(*packet)
        age = self.prior.age
        if age!=self.same_plant.prior.age:
            raise ValueError("Causal opportunity schedule changed")
        exact = np.array_equal(u,ordinary)
        if age<=0 and not exact:
            raise ValueError(f"Initial same-arm phase{age} command is not TT503")
        d = float(abs(u-ordinary).max())
        j = age+1
        self.commands[j] += 1
        self.different[j] += int(not exact)
        self.material[j] += int(d>.03)
        self.max_delta[j] = max(self.max_delta[j],d)
        return u

    def evidence(self):
        return dict(phase=[-1,0,1,2,3,4],commands=self.commands.tolist(),
                    different=self.different.tolist(),material=self.material.tolist(),
                    max_delta=self.max_delta.tolist())


def native(c, shot, role):
    readers = []
    def create(name):
        actor = {"residual":base.Player,"phased":stock.Player,"memory":Compare}[role](name)
        readers.append(actor)
        return actor
    with patch.object(base.source,"far",base.local.partner), patch.object(base.local.court.actor,"Player",create):
        actual = base.local.court.native(c,shot,role)
    tape = actual["record"]
    if not np.array_equal(tape["public_demonstration"][0]["q"],_read(base.source.PLAN)["ready"]):
        raise ValueError("Native reset has a different measured ready posture")
    evidence = readers[0].evidence() if role=="memory" else None
    return tape,evidence


def sentinel(stage):
    old = stock.seal()
    i = 4
    checked = {}
    for role, ref, c, shot in [
        ("residual",_read(base.ROOT/"held-10151-residual.json.gz"),
         next(c for c in base.seal()["held"] if c["id"]==10151),base.seal()["shots"]["10151"]),
        ("phased",_read(stock.ROOT/f"streak-{i:02d}-phased.json.gz")["points"][0],
         old["assessment"][i],old["shots"][str(old["assessment"][i]["id"])])]:
        r,_ = native(c,shot,role)
        parity = {k:digest_json(r[k])==digest_json(ref["commands" if k=="actions" and
                    "commands" in ref else k]) for k in ("actions","events","placements")}
        if not all(parity.values()):
            raise ValueError(f"Original signed control did not reproduce: {role}/{c['id']} {parity}")
        checked[role] = dict(id=c["id"],legal=sum(z["legal"] for z in rally_outcomes(r["events"])),exact=parity)
    _write(ROOT/f"sentinel-{stage}.json",checked)


def path(i,role,older=False):
    return ROOT / ("retention" if older else "fresh") / f"streak-{i:02d}-{role}.json.gz"


def stream(i,role,p,older=False):
    file = path(i,role,older)
    token = dict(protocol=_hash(study.PLAN),fit=_hash(ROOT/"fit.json"),role=role,
                 roster="previous" if older else "fresh")
    d = _read(file) if file.exists() else dict(**token,complete=False,returns=0,points=[])
    if any(d[k]!=v for k,v in token.items()):
        raise ValueError("Changed policy or native stream")
    carry = match.verify_stream(d,p,i)
    while not d["complete"]:
        j = len(d["points"])
        c,shot = match.serve(p,i,j)
        r,audit = native(c,shot,role)
        live = match.PointCounter(carry)
        live.observe(r["events"])
        score = live.finish()
        public = rally_outcomes(r["events"])
        independent = witness.update_count(carry,witness.native_stats(r["events"]))
        if (independent["closing"]!=score["closing_count"] or
                independent["reason"]!=score["reason"] or
                sum(x["legal"] for x in public)!=len(score["counted_times"])):
            raise ValueError("Native public streams disagree about the next score")
        d["points"].append(dict(point_index=j,card=c,shot=shot,actions=r["actions"],
              events=r["events"],placements=r["placements"],same_arm=audit,**score))
        carry = score["closing_count"]
        d.update(complete=score["reason"]=="arm_fault",returns=carry)
        match.verify_stream(d,p,i)
        _write(file,d)
        print(token["roster"],i,c["id"],role,carry,score["reason"],flush=True)
    return d


def summarize(p, roster, older):
    rows = []
    for i,kind in roster:
        tapes = {role:_read(stock.ROOT/f"streak-{i:02d}-{role}.json.gz"
                            if older and role!="memory" else path(i,role,older))
                 for role in ROLES}
        if not all(v["complete"] for v in tapes.values()):
            raise ValueError("Unfinished transfer stream")
        for r in tapes.values():
            match.verify_stream(r,p,i)
        exact_first = []
        offered = []
        received = []
        summary = {}
        for role,r in tapes.items():
            first = r["points"][0]
            offers = first["placements"]["delivered"]
            first_offer = offers[0] if offers else None
            exact_first.append(arrival(first["events"],first_offer) if first_offer else None)
            offered.append(bool(first_offer))
            received.append([bool(first_offer and first_offer["near_landed"]),
                             bool(first_offer and first_offer["near_contact"] is not None)])
            pub = [e for q in r["points"] for e in rally_outcomes(q["events"])]
            summary[role] = dict(legal=r["returns"],powered=sum(o["powered"] for o in pub),
                 won_on_return=sum(o["won_on_return"] for o in pub),
                 points=[len(q["counted_times"]) for q in r["points"]],
                 ending=[q["reason"] for q in r["points"]])
        rows.append(dict(index=i,kind=kind,id=p["assessment"][i]["id"],
            exposure=p["assessment"][i]["exposure"],roles=summary,first=received,
            opening_same=len(set(exact_first))==1,offered=offered))
    totals={}
    for role in ROLES:
        rs=[r["roles"][role] for r in rows]
        scores=[r["legal"] for r in rs]
        totals[role]=dict(scores=scores,total=sum(scores),median=median(scores),
                          powered=sum(r["powered"] for r in rs),zeros=scores.count(0),
                          winners=sum(r["won_on_return"] for r in rs),best=max(scores))
    q=[point["same_arm"] for i,_ in roster for point in _read(path(i,"memory",older))["points"]]
    audit = dict(phase=q[0]["phase"])
    for k in ("commands","different","material","max_delta"):
        s=np.asarray([r[k] for r in q])
        audit[k]=(s.max(0) if k=="max_delta" else s.sum(0)).tolist()
    if audit["different"][:2]!=[0,0]:
        raise ValueError("Non-memory ages materially differ on the same arm")
    return dict(rows=rows,roles=totals,same_arm=audit)


def report():
    p=study.seal()
    result = dict(fresh=summarize(p,[(i,"fresh") for i in range(len(p["assessment"]))],False),
                  retention=summarize(stock.seal(),[(r["index"],r["kind"]) for r in p["retention"]],True),
                  plan=_hash(study.PLAN),fit=_hash(ROOT/"fit.json"))
    _write(ROOT/"results.json",result)
    print({a:r["roles"] for a,r in result.items() if isinstance(r,dict)},flush=True)


def play(core):
    p=study.seal()
    (ROOT/"fresh").mkdir(exist_ok=True)
    (ROOT/"retention").mkdir(exist_ok=True)
    base.source.motor.worker([core])
    sentinel("before")
    for i in range(len(p["assessment"])):
        for role in ROLES:
            stream(i,role,p)
    old=stock.seal()
    for c in p["retention"]:
        stream(c["index"],"memory",old,older=True)
    sentinel("after")
    report()


def prove():
    rows=_read(ROOT/"results.json")["fresh"]["rows"]
    def delta(r):
        return r["roles"]["memory"]["legal"]-r["roles"]["phased"]["legal"]
    paired={max(rows,key=delta)["index"],min(rows,key=delta)["index"]}
    p=study.seal()
    out=[]
    with witness.court(_read(base.source.PLAN)["ready"]) as (court,cad):
        for i in sorted(paired):
            proofs={}
            for role in ("phased","memory"):
                results=[]
                for r in _read(path(i,role))["points"]:
                    with base.local.partner.enabled([]):
                        w=witness.replay_point(court,cad,r,role)
                    if not w["clearance"]["clear"] or w["stats"]["near"]!=len(r["counted_times"]):
                        raise ValueError("Unreproduced physical result")
                    results.append(w)
                proofs[role]=results
            out.append(dict(id=p["assessment"][i]["id"],roles=proofs))
    _write(ROOT/"native-pairs.json",dict(plan=_hash(study.PLAN),rows=out))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("play","report","prove"))
    parser.add_argument("--core",type=int,default=3)
    a=parser.parse_args()
    globals()[a.mode](a.core) if a.mode=="play" else globals()[a.mode]()
