"""Independently reissue changed TT703 branches with native contacts and CAD clearance checks."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import mujoco

from . import tt703_teacher_setup as T, tt462_streak_witness as W
from .tt37_opponent_audit import guarded,verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

A,S = T.A,T.S


def changed(row):
    return any(row["coach"][k]!=row["stock"][k] for k in ("legal","offered","paid"))


def proof(a,cad,c,i,v):
    src = A.grade_record(c["origin"],c["point"])
    t = v["cut"]["t"]
    tape = src["actions"][:t]+v["actual_suffix"]
    assert digest_json(tape[:t])==v["cut"]["prefix"]
    def rule(card,leg):
        return A.DRAW(card if leg<=c["leg"] else dict(card,reply_seed=c["futures"][i]),leg)
    with patch.object(S.M.C.core,"draw",rule),S.C.NEAR.local.partner.enabled([]):
        a.launch(src["shot"],card=src["card"])
        a.partner.reset(seed=src["card"]["seed"])
        guarded(a,cad)
        for tick,u in enumerate(tape):
            _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
            assert not cap and (not done or tick+1==len(tape))
        verify_clearance(a)
        assert digest_json(a.events)==digest_json(v["events"])
        assert digest_json(a.point_placements())==digest_json(v["placements"])
        outcomes = rally_outcomes(a.events)
        assert outcomes[c["leg"]:]==v["outcomes"]
        final = mujoco.MjData(cad.model)
        final.qpos[:] = a.data.qpos
        nearest = min(cad.distances(final,horizon=.025),default=None,key=lambda x:x[2])
        clear = a.clearance_result()
        assert clear["samples"] and not clear["penetration_samples"]
        assert not nearest or nearest[2]>=-cad.tolerance
        return dict(controls=len(tape),actions=digest_json(tape),events=digest_json(a.events),
                    clearance=clear,final_m=nearest[2] if nearest else None)


def run(part):
    p = T.check()
    summary = T.ROOT/"summary.json"
    audit = _read(summary)
    assert audit["protocol"]==_hash(T.PLAN)
    proofs = []
    start = process_time()
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    with S.C.speed.fast_court(),W.court(ready) as (a,cad):
        for item in [v for v in audit["rows"] if changed(v)][part::4]:
            c,i = p["cases"][item["i"]],item["j"]
            path = T.file(c,i)
            assert audit["files"][path.name]==_hash(path)
            proofs.append(dict(proof(a,cad,c,i,_read(path)),file=path.name))
            print(path.name,flush=True)
    _write(T.ROOT/f"signed-{part}.json",dict(summary=_hash(summary),verifier=_hash(Path(__file__)),
          proofs=proofs,controls=sum(v["controls"] for v in proofs),cpu=process_time()-start))


def report():
    summary = T.ROOT/"summary.json"
    need = [T.file(dict(index=v["i"]),v["j"]).name for v in _read(summary)["rows"] if changed(v)]
    files = [T.ROOT/f"signed-{i}.json" for i in range(4)]
    runs = [_read(f) for f in files]
    assert all(r["summary"]==_hash(summary) and r["verifier"]==_hash(Path(__file__)) for r in runs)
    assert sorted(need)==sorted(z["file"] for r in runs for z in r["proofs"])
    totals = dict(reissued=len(need),controls=sum(r["controls"] for r in runs),cpu=sum(r["cpu"] for r in runs))
    print(totals)
    _write(T.ROOT/"signed.json",dict(totals,files={f.name:_hash(f) for f in files},summary=_hash(summary)))


if __name__=="__main__":
    report() if sys.argv[1]=="report" else run(int(sys.argv[1]))
