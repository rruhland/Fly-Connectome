"""Recompute public segment decisions, grade every branch and verify changed blend outcomes."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt607_joint_segments as pupil, tt462_streak_witness as W
from .tt37_opponent_audit import guarded, verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash

A = pupil.A
S = A.S


def stats(rows,role):
    use = [r[role] for r in rows]
    return dict(legal=sum(y["legal"] for y in use),powered=sum(y["powered"] for y in use),
                next_paid=sum(y["next_legal"] is True for y in use),
                next_offered=sum(y["next_legal"] is not None for y in use),
                saved=[r["id"] for r in rows if not r["source"]["legal"] and r[role]["legal"]],
                lost=[r["id"] for r in rows if r["source"]["legal"] and not r[role]["legal"]])


def audit(T):
    with np.load(pupil.MODEL) as data:
        model = pupil.Memory(data["x"],data["y"])
    rows = []
    elapsed = 0.
    for c in T.check()["cases"]:
        z = _read(T.ROOT/f'{c["id"]}.json')
        assert z["protocol"]==_hash(T.PLAN)
        prior = (pupil.trial.old.archive.G.point(c["source"]) if T is pupil else A.grade_record(c["origin"],c["point"]))
        assert A.receipts.pair_result(prior,c["leg"])==z["source"]
        scores = dict(id=c["id"],source=z["source"],width=c["width"])
        elapsed += z["cpu"]
        first = []
        for role in T.ROLES:
            f = T.ROOT/f'{c["id"]}-{role}.json.gz'
            assert z["roles"][role]["sha256"]==_hash(f)
            r = _read(f)
            assert r["protocol"]==z["protocol"] and r["role"]==role and r["id"]==c["id"]
            assert r["scorable"] and r["target"]==A.receipts.pair_result(r,c["leg"])
            assert r["target"]["incoming"]==z["source"]["incoming"]
            assert all(z["roles"][role][k]==v for k,v in r["target"].items())
            scores[role] = r["target"]
            assert digest_json(prior["actions"][:r["cut"]["t"]])==r["cut"]["prefix"]
            first.append(r["cut"])
            for pred in r["predictions"]:
                i = pred["i"]
                assert i in (0,5,10,15)
                obs = r["public_suffix"][i]
                prev = r["public_suffix"][i-1]["q"] if i else r["cut"]["prev"]
                key = pupil.feature(obs["x"],obs["q"],obs["ref"],prev)
                assert np.array_equal(key,pred["key"])
                m = T.Flat(model) if role=="flat" else model
                np.testing.assert_allclose(m.query(key),pred["movement"],rtol=0,atol=1e-12)
        assert first[0]==first[1]
        rows.append(scores)
    scores = {role:stats(rows,role) for role in ("source",*T.ROLES)}
    b = scores["blend"]
    advance = len(b["saved"])>=3 and len(b["lost"])<=1
    if T is not pupil:
        advance = advance and b["next_paid"]>=scores["source"]["next_paid"]
    print(scores,elapsed,"advance",advance,flush=True)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),rows=rows,
                                      scores=scores,cpu=elapsed,advance=advance))
    return b["saved"]+b["lost"]


def verify(T,ids):
    cases = {c["id"]:c for c in T.check()["cases"]}
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    proofs = []
    start = process_time()
    with S.C.speed.fast_court(),W.court(ready) as (a,cad),patch.object(S.M.C.core,"draw",A.DRAW):
        for ident in ids:
            c = cases[ident]
            src = (pupil.trial.old.archive.G.point(c["source"]) if T is pupil else A.grade_record(c["origin"],c["point"]))
            f = T.ROOT/f"{ident}-blend.json.gz"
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
                proofs.append(dict(id=ident,grade=grade,controls=len(tape),source=_hash(f),actions=digest_json(tape),
                                   clearance=clear,final_m=nearest[2] if nearest else None,point_complete=bool(done)))
            print(ident,grade["legal"],len(tape),flush=True)
    _write(T.ROOT/"signed.json",dict(summary=_hash(T.ROOT/"summary.json"),proofs=proofs,cpu=process_time()-start))


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--transfer",action="store_true")
    args = cli.parse_args()
    if args.transfer:
        from . import tt609_segment_transfer as course
    else:
        course = pupil
    verify(course,audit(course))
