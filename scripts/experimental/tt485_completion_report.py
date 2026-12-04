"""Grade the teacher work actually relinquished and verify issued physical controls."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np

from . import tt485_completion_fade as e, tt485_completion_anchor as a
from . import tt462_streak_witness as native
from .tt29_rally_physics import mujoco
from .tt37_opponent_audit import guarded, contact_observer, verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


def load_rows(plan,stage,role):
    r=[_read(e.ROOT/f"{stage}-{c['id']}-{role}.json.gz") for c in plan[stage]]
    assert [x["card"] for x in r]==plan[stage]
    for z in r:
        assert z["plan_sha256"]==_hash(e.PLAN)
        if role=="anchor":assert z["anchor_protocol"]==_hash(a.PLAN)
        c=z["record"];s=z["summary"]
        t=rally_outcomes(c["events"])
        assert s["offers"]==len(t)==len(c["placements"]["delivered"])
        assert s["legal"]==sum(q["legal"] for q in t)
        assert s["powered"]==sum(q["powered"] for q in t)
        assert s["teacher_ticks"]==sum(k["expert"] for k in c["public_demonstration"])
        if stage=="held":
            assert s["teacher_ticks"]==s["near_plan_calls"]==0 and s["terminal"] is not None
    return r


def metrics(rows):
    v=[z["summary"] for z in rows]
    totals={k:sum(s[k] for s in v) for k in ("legal","powered","offers","teacher_ticks","issued_ticks",
        "completion_ticks","near_plan_calls","tail_legal","tail_powered","cpu_s")}
    total=totals["issued_ticks"]
    made=[s["legal"] for s in v]
    return dict(**totals,median=median(made),max=max(made),zeros=made.count(0),
                paid_opening=sum(s["opening"]==1. for s in v),absent=sum(s["opening"] is None for s in v),
                at_least_five=sum(k>=5 for k in made),censored=sum(s["experimentally_censored"] for s in v),
                teacher_fraction=totals["teacher_ticks"]/total,
                teacher_ticks_per_real_offer=totals["teacher_ticks"]/max(1,totals["offers"]))


def same_receipt(r):
    p=r["record"];keys={}
    for d,s in zip(p["placements"]["delivered"],r["outcomes"],strict=True):
        f=d["far_contact"];b=d["near_bounce"]
        out=next(v for v in p["events"] if v["kind"]=="separation" and v.get("collider")=="rival_racket"
                 and f["time"]<=v["time"]<=b["time"])
        keys[digest_json([f,out,b])]=int(s["legal"])
    return keys


def pairs(x,y):
    rows=[]
    for a,b in zip(x,y,strict=True):
        s,t=map(same_receipt,(a,b))
        common=set(s)&set(t)
        rows.append(dict(id=a["id"],first_arrival_matches=next(iter(s),None)==next(iter(t),None),
                         exact_input_rescued=sum(s[k]==0 and t[k]==1 for k in common),
                         exact_input_lost=sum(s[k]==1 and t[k]==0 for k in common),
                         shared_inputs=len(common),before=a["summary"],after=b["summary"]))
    return rows


def summary():
    p=_read(e.PLAN)
    train=[_read(e.ROOT/f"training-{c['id']}.json.gz") for c in p["train"]]
    aux={r:load_rows(p,"assisted",r) for r in (*e.ROLES["assisted"],"anchor")}
    held={r:load_rows(p,"held",r) for r in e.ROLES["held"]}
    s=dict(protocol_sha256=_hash(e.PLAN),training=metrics(train),
           training_probe_clocks=sum(t["summary"]["completion_ticks"] for t in train),
           assisted={r:metrics(v) for r,v in aux.items()},
           held={r:metrics(v) for r,v in held.items()},
           aided_pairs={r:pairs(aux["teacher"],aux[r]) for r in ("late","earlier","anchor")},
           equivalent_late_cut=pairs(aux["anchor"],aux["late"]),autonomous_pairs=pairs(held["entry"],held["direct"]))
    _write(e.ROOT/"results.json",s);return p,aux,held,s


def exact_capped(arena,clearance,row):
    arena.launch(row["shot"],card=row["card"])
    arena.partner.reset(seed=row["card"]["seed"])
    guarded(arena,clearance)
    observations=[]
    with contact_observer(arena,observations):
        for u in row["record"]["actions"]:
            arena.exchange(np.asarray(u),e.source.MP.FAR_COMMAND)
    data=arena.events; p=arena.point_placements()
    verify_clearance(arena)
    if any(digest_json(v)!=digest_json(row["record"][k]) for k,v in (("events",data),("placements",p))):
        raise ValueError("Signed command-only reissue did not reproduce the physical receipt")
    native.verify_draws(row["card"],p)
    d=mujoco.MjData(clearance.model);d.qpos[:]=arena.data.qpos
    nearest=min(clearance.distances(d,horizon=.025),default=None,key=lambda z:z[2])
    clear=arena.clearance_result()
    return dict(id=row["id"],mode=row["mode"],events=digest_json(data),placements=digest_json(p),
                actions=digest_json(row["record"]["actions"]),summary=row["summary"],marked_contacts=observations,
                clearance=clear,terminal_clearance=nearest,positive=not clear["penetration_samples"]
                and (nearest is None or nearest[2]>=0.))


def reissue():
    p,aux,held,_=summary()
    training=max((row for group in ("late","earlier") for row in aux[group]),
                 key=lambda r:(r["summary"]["tail_powered"],r["summary"]["tail_legal"]))
    auto=max(zip(held["entry"],held["direct"],strict=True),
             key=lambda r:r[1]["summary"]["legal"]-r[0]["summary"]["legal"])
    samples=[
        ("max_faded_physical_tail",training),
        ("nominal_matched_teacher",next(r for r in aux["teacher"] if r["id"]==training["id"])),
        ("biggest_autonomous_gain",auto[1]),
    ]
    ready=_read(e.source.PLAN)["ready"]
    proofs=[]
    with native.court(ready) as (arena,clearance),e.far.enabled([]):
        for kind,r in samples:
            proofs.append(dict(kind=kind,proof=exact_capped(arena,clearance,r)))
    _write(e.ROOT/"native-reissue.json",dict(protocol_sha256=_hash(e.PLAN),proofs=proofs))


if __name__=="__main__":
    import os
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("report","reissue"));p.add_argument("--core",type=int,default=1)
    c=p.parse_args();os.sched_setaffinity(0,{c.core})
    (summary if c.stage=="report" else reissue)()
