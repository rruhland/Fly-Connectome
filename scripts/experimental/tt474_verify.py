"""Reissue the longest acquired practice streak and check all ordinary opening points."""
from . import tt462_streak_witness as witness
from . import tt474_streaks as trials
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write


def verify():
    root=trials.ROOT
    plan=trials.seal()
    motor=trials.course.M
    source=trials.course.ROOT
    evaluated=sum((_read(source/f"{stage}-{trials.course.WAVES-1}.json.gz")["rows"]
                   for stage in ("course","transfer")),[])
    for role in ("base","learned"):
        for i,c in enumerate(plan["assessment"]):
            first=_read(root/role/f"{i:02d}.json.gz")["points"][0]
            reference=(_read(trials.course.bank.ROOT/"candidate"/f"{c['index']:03d}.json.gz")["point"]
                       if role=="base" else evaluated[i])
            if (digest_json(first["actions"])!=digest_json(reference["actions" if role=="base" else "controls"]) or
                    digest_json(first["events"])!=digest_json(reference["events"])):
                raise ValueError("First serve differs from its independent original full-point run")
    practice=_read(root/"learned.json")["practiced"]["rows"]
    chosen=max(practice,key=lambda r:r["returns"])
    tape=_read(root/"learned"/f"{chosen['index']:02d}.json.gz")["points"]
    ready=_read(motor.T.b.SOURCE)["ready"]
    replays=[]
    score=0
    with witness.court(ready) as (arena,clearance),trials.course.opponent.enabled([]):
        for p in tape:
            proof=witness.replay_point(arena,clearance,p,"learned")
            if not proof["clearance"]["clear"] or score!=p["opening_count"]:
                raise ValueError("Native clearance or carried score mismatch")
            score+=proof["stats"]["near"]
            if score!=p["closing_count"]:
                raise ValueError("Independent referee disagrees with carried score")
            replays.append(proof)
    if score!=chosen["returns"] or tape[-1]["reason"]!="arm_fault":
        raise ValueError("Unfinished native streak")
    _write(root/"verified-practice.json",dict(stream=chosen,near=score,points=replays,
           first_point_parity=2*len(evaluated)))


if __name__=="__main__":
    verify()
