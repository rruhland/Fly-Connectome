"""Independent full natural points for the two matched recovery-course banks."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt509_recovery_instruction as study
from .tt258_matched_receives import arrival
from .tt462_streak_witness import native_stats, verify_draws
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

ROOT=study.ROOT
TRAIN=study.clean
ROLES=study.ROLES
PLAN=ROOT/"exam.json"


def seal():
    p=study.seal();q=_read(ROOT/"fit.json")
    stage=_read(ROOT/"commissioning.json")
    if not q["assessment_qualified"] or not stage["continue"]:
        raise ValueError("No qualifying physically recovered matched training data")
    if q["plan"]!=_hash(study.PLAN) or any(_hash(study.CHECKPOINTS[k])!=h for k,h in q["checkpoint_sha256"].items()):
        raise ValueError("Trial or weights changed")
    r=dict(plan=_hash(study.PLAN),fit=_hash(ROOT/"fit.json"),code=_hash(Path(__file__)),
           role_weights=q["checkpoint_sha256"],entrance=p["entrance"],fresh=p["fresh"],retained=p["retained"],
           scope="All eight first natural points on fixed TT507 fresh starts. Four prior TT503 paid-retention "
                 "starts only. No adaptive role or outcome selection. Archived original entrance if available. "
                 "Independent regulation TT478 and no teacher or noised action in any role.")
    if PLAN.exists() and _read(PLAN)!=r:
        raise ValueError("Assessment changed after physical training")
    _write(PLAN,r)
    return p


@lru_cache(maxsize=2)
def learned_heads(role):
    with np.load(study.CHECKPOINTS[role]) as a:
        x,y,z=a["keys"],a["targets"],a["ages"]
    return {k:(cKDTree(x[z==k]),x[z==k],y[z==k]) for k in range(5)}


class Player(TRAIN.phase.Player):
    ROLE="entrance"

    def __init__(self,role):
        super().__init__("phased")
        if self.ROLE!="entrance":
            self.heads=learned_heads(self.ROLE)


def lookup_entrance(c,retained):
    if retained is not None:
        f=Path(retained["file"])
        return _read(f)["points"][0],dict(source=str(f),sha256=_hash(f))
    f=TRAIN.ROOT/"transfer"/f"new-{c['index']:02d}-original.json.gz"
    if f.exists():
        source=_read(f)
        if source["points"]:
            declaration=TRAIN.ROOT/"transfer/protocol.json"
            pins=_read(declaration)
            if (source["plan"]!=_hash(declaration) or source["role"]!="original"
                    or pins["checkpoints"]["original"]!=TRAIN.digest(0)):
                raise ValueError("Archived reference used another entrant")
            return source["points"][0],dict(source=str(f),sha256=_hash(f))
    return None,None


def scored(r):
    native=native_stats(r["events"],truncated=r.get("truncated",False))
    q=rally_outcomes(r["events"]);out=r["placements"]["delivered"]
    if (native["near"]!=sum(z["legal"] for z in q) or native["far"]!=len(out)
            or native["answered"]!=sum(z["powered"] for z in q)
            or len(q)!=len(out) or sum(bool(z["near_landed"]) for z in out)!=native["near"]):
        raise ValueError("Native complete point and receipt audit disagree")
    stamps=[arrival(r["events"],z) for z in out]
    verify_draws(r["card"],r["placements"])
    return dict(legal=native["near"],answered=native["answered"],delivered=native["far"],
                won=native["winner"]==1,winner_credit=sum(z["won_on_return"] for z in q),
                missing=native["far"]==0,opened=None if not q else q[0]["legal"],
                complete=native["terminal"]!="timeout",terminal=native["official_terminal"],
                stamps=stamps,outcomes=q,clocks=len(r["actions"]))


def use_point(c,shot,role,retained=None):
    a,r=(lookup_entrance(c,retained) if role=="entrance" else (None,None))
    if a is None:
        if TRAIN.coach.TEACHER is not None:
            raise ValueError("An expert is initialized in the held process")
        S=TRAIN.STOCK
        Player.ROLE=role
        with patch.object(S.source,"far",S.local.partner),patch.object(S.local.court.actor,"Player",Player):
            z=S.local.court.native(c,shot,"phased")
        a={**z["record"],"card":c,"shot":shot,
           "truncated":z["summary"]["terminal"]["kind"]=="timeout"}
        r=dict(cpu_s=z["summary"]["cpu_s"],source="TT509 contemporaneous natural point")
    if a["card"]!=c or a["shot"]!=shot:
        raise ValueError("Point was assigned another release or seed")
    return dict(role=role,ref=r,score=scored(a),card=c,shot=shot,actions=a["actions"],
                events=a["events"],placements=a["placements"],plan=_hash(PLAN))


def run():
    p=seal()
    TRAIN.worker([0],False)
    original=TRAIN.phase.seal()
    fresh=[("fresh",c,p["shots"][str(c["id"])],None) for c in p["fresh"]]
    retained=[("retention",original["assessment"][v["index"]],
               original["shots"][str(v["id"])],v) for v in p["retained"]]
    for scope,c,shot,v in fresh+retained:
        for role in ROLES:
            f=ROOT/f"{scope}-{c['id']}-{role}.json.gz"
            if f.exists():
                if _read(f)["plan"]!=_hash(PLAN):
                    raise ValueError("A result belongs to a different frozen assessment")
                continue
            q=use_point(c,shot,role,v)
            _write(f,q)
            g=q["score"]
            print("TT509 natural",scope,c["id"],role,g["legal"],g["answered"],g["missing"],flush=True)
    return report()


def compare(a,b):
    A,B=a["score"],b["score"]
    common=[(x["legal"],y["legal"]) for x,y,u,v in zip(
        A["outcomes"],B["outcomes"],A["stamps"],B["stamps"]) if u==v]
    actions=list(zip(a["actions"],b["actions"]))
    first=next((i for i,(u,v) in enumerate(actions) if u!=v),None)
    material=sum(max(abs(x-y) for x,y in zip(u,v,strict=True))>.025 for u,v in actions)
    return dict(delta=B["legal"]-A["legal"],common_incoming=len(common),
                same_ball_saved=common.count((False,True)),same_ball_lost=common.count((True,False)),
                first_different_issued_clock=first, material_common_clock_differences=material)


def report():
    p=seal()
    result={}
    for scope,ids in (("fresh",[c["id"] for c in p["fresh"]]),("retention",[v["id"] for v in p["retained"]])):
        rows=[]
        for i in ids:
            d={role:_read(ROOT/f"{scope}-{i}-{role}.json.gz") for role in ROLES}
            rows.append(dict(id=i,width=d["entrance"]["card"]["exposure"],
                             receipts={k:v["score"] for k,v in d.items()},
                             perturbed_vs_clean=compare(d["clean"],d["perturbed"]),
                             clean_vs_entrance=compare(d["entrance"],d["clean"]),
                             perturbed_vs_entrance=compare(d["entrance"],d["perturbed"])))
        summary={}
        for r in ROLES:
            z=[a["receipts"][r] for a in rows]
            v=[q["legal"] for q in z if q["complete"]]
            summary[r]=dict(total=sum(v),median=median(v) if v else None,zero=v.count(0),p5=sum(s>=5 for s in v),
                            complete=len(v),answered=sum(q["answered"] for q in z),no_feed=sum(q["missing"] for q in z),
                            first_legal=sum(q["opened"] is True for q in z),values=v)
        result[scope]=dict(rows=rows,roles=summary)
    _write(ROOT/"results.json",dict(plan=_hash(PLAN),**result))
    return result


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("seal","run","report"))
    globals()[cli.parse_args().stage]()
