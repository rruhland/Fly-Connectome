"""Audit causal reference forecasts and independently replay every changed opening result."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt612_overlap as T, tt462_streak_witness as W
from .tt37_opponent_audit import guarded, verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash

A = T.A
S = A.S


def validate(r,role,model,cal):
    stride,lo,hi = cal
    actor = T.Control(model,role=="overlap")
    previous = r["cut"]["prev"]
    records = {v["i"]:v for v in r["forecasts"]}
    for i,obs in enumerate(r["public_suffix"][:20]):
        q = np.array(obs["q"])
        x = np.array(obs["x"]) if obs["x"] is not None else None
        if x is not None and x[4]>.85:
            break
        u = np.array(records[i]["base"]) if i in records else np.array(r["actual_suffix"][i])
        y = actor(None,x,q,np.array(obs["ref"]),stride,lo,hi,u,np.array(previous))
        np.testing.assert_allclose(y,r["actual_suffix"][i],atol=1e-12,rtol=0.)
        previous = q
    assert actor.forecasts==r["forecasts"]


def report():
    p = T.check()
    with np.load(T.MODEL) as data:
        model = T.Forecast(data)
    cal = list(map(np.asarray,_read(A.receipts.rails.CALIBRATION)["rows"][0]["record"]["calibration"]))
    rows = []
    for c in p["cases"]:
        z = _read(T.ROOT/f'{c["id"]}.json')
        assert z["protocol"]==_hash(T.PLAN)
        prior = A.grade_record(c["origin"],c["point"])
        first = []
        for role in T.ROLES:
            f = T.ROOT/f'{c["id"]}-{role}.json.gz'
            r = _read(f)
            assert _hash(f)==z["roles"][role]["sha256"]
            assert r["protocol"]==z["protocol"] and r["role"]==role
            assert r["target"]==A.receipts.pair_result(r,0) and r["target"]["incoming"]==c["arrival"]
            assert all(r["target"][k]==z["roles"][role][k] for k in r["target"])
            a = r["cut"]["t"]
            assert r["cut"]["prefix"]==digest_json(prior["actions"][:a])
            if role=="stock":
                assert prior["actions"][a:a+len(r["actual_suffix"])]==r["actual_suffix"]
                assert r["target"]==A.receipts.pair_result(prior,0)
            else:
                validate(r,role,model,cal)
                first.append(r["actual_suffix"][0])
        assert first[0]==first[1]
        rows.append(z)
    stats = {}
    for role in T.ROLES:
        results = [r["roles"][role] for r in rows]
        stats[role] = dict(legal=sum(v["legal"] for v in results),answered=sum(v["powered"] for v in results),
                           next_legal=sum(v["next_legal"] is True for v in results),
                           offered=sum(v["next_legal"] is not None for v in results),
                           saved=[r["id"] for r,v in zip(rows,results) if v["legal"] and not r["roles"]["stock"]["legal"]],
                           lost=[r["id"] for r,v in zip(rows,results) if not v["legal"] and r["roles"]["stock"]["legal"]])
    advance = [k for k,v in stats.items() if len(v["saved"])>=4 and len(v["lost"])<=1 and
               v["next_legal"]>=stats["stock"]["next_legal"]]
    summary = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),scores=stats,advance=advance,
                   cpu=sum(v["cpu"] for v in rows))
    print(summary,flush=True)
    _write(T.ROOT/"summary.json",summary)
    return stats


def signed_changed(course,stats,roles):
    cases = {c["id"]:c for c in course.check()["cases"]}
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    proofs = []
    start = process_time()
    with S.C.speed.fast_court(),W.court(ready) as (a,cad),patch.object(S.M.C.core,"draw",A.DRAW):
        for role in roles:
            for ident in stats[role]["saved"]+stats[role]["lost"]:
                c = cases[ident]
                src = A.grade_record(c["origin"],c["point"])
                f = course.ROOT/f"{ident}-{role}.json.gz"
                row = _read(f)
                tape = src["actions"][:row["cut"]["t"]]+row["actual_suffix"]
                with S.C.NEAR.local.partner.enabled([]):
                    a.launch(src["shot"],card=src["card"])
                    a.partner.reset(seed=src["card"]["seed"])
                    guarded(a,cad)
                    for tick,u in enumerate(tape):
                        _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
                        assert not (done or cap) or tick+1==len(tape)
                    verify_clearance(a)
                    q = dict(events=a.events,placements=a.point_placements())
                    assert all(digest_json(row[k])==digest_json(v) for k,v in q.items())
                    grade = A.receipts.pair_result(q,c["leg"])
                    assert grade==row["target"]
                    end = mujoco.MjData(cad.model)
                    end.qpos[:] = a.data.qpos
                    nearest = min(cad.distances(end,horizon=.025),default=None,key=lambda item:item[2])
                    clear = a.clearance_result()
                    assert clear["samples"]>0 and not clear["penetration_samples"]
                    assert not nearest or nearest[2]>=-cad.tolerance
                    proofs.append(dict(id=ident,role=role,grade=grade,controls=len(tape),source=_hash(f),
                                       actions=digest_json(tape),clearance=clear,
                                       final_m=nearest[2] if nearest else None,point_complete=bool(done)))
                print(role,ident,grade["legal"],len(tape),flush=True)
    _write(course.ROOT/"signed.json",dict(summary=_hash(course.ROOT/"summary.json"),proofs=proofs,cpu=process_time()-start))


if __name__=="__main__":
    signed_changed(T,report(),("overlap","current"))
