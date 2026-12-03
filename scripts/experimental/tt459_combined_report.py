"""Compose two earned local reflexes and replay every original physical point."""
from argparse import ArgumentParser
from unittest.mock import patch

import numpy as np

from . import tt458_earned_policy as past
from . import tt459_early_crossing as e, tt459_transport as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


def verify_native(world, card, shot, r):
    """Independent command-only reenactment. No camera actor/inverse is called."""
    a,_ = world
    with (patch.object(e.motor.T.b,"draw",e.motor.draw),
          patch.object(e.motor.C.core,"draw",e.motor.draw)):
        a.launch(shot,card=card)
        a.partner.reset(seed=card["seed"])
        for i,u in enumerate(r["actions"]):
            frame = a.exchange(np.asarray(u),e.motor.MP.FAR_COMMAND)
            if frame[2] or frame[3]:
                assert i==len(r["actions"])-1
                break
    assert digest_json(a.events)==digest_json(r["events"])
    assert digest_json(a.point_placements())==digest_json(r["placements"])
    assert digest_json(e.motor.MP.audit(a.events,opening_side=1))==digest_json(r["score"])
    return dict(events=digest_json(a.events),placements=digest_json(a.point_placements()),issued=len(r["actions"]))


def main(deck, cohort="rehearsal"):
    here = e.ROOT
    out = here/("combined.json.gz" if cohort=="rehearsal" else "combined-fresh.json.gz")
    law = here/"transport-model.json"
    late_law = past.lesson.MODEL
    ref_path = past.ROOT/f"{cohort}-games.json.gz"
    ref = {o["id"]:o["after"] for o in _read(ref_path)["rows"]}
    assert all(c["id"] in ref for c in deck["assessment"])
    pin = dict(transport=_hash(law),existing=_hash(late_law),source=_hash(ref_path),cohort=cohort)
    model = _read(law)
    late = _read(late_law)
    data = _read(out) if out.exists() else dict(pins=pin,rows=[])
    assert data["pins"]==pin
    n = len(data["rows"])
    assert [r["id"] for r in data["rows"]]==[c["id"] for c in deck["assessment"][:n]]
    for c in deck["assessment"][n:]:
        ident = c["id"]
        s = deck["shots"][str(ident)]
        r = t.play(c,s,model,past.Player(late))
        new = e.prior.compact(r)
        old = ref[ident]
        summary = dict(id=ident,exposure=c["exposure"],old=old,new=new,
                       exact=new==old,committed=bool(r["early"]),
                       early_tick=r["early"][0]["tick"] if r["early"] else None)
        if not summary["exact"]:
            summary["tape"]=r
        if ident in (e.TRAIN,e.HELD):
            summary["replay"]=verify_native(e.motor.WORLD[0],c,s,r)
            summary["reward"]=rally_outcomes(r["events"])
        data["rows"].append(summary)
        _write(out,data)
        print("combined",cohort,len(data["rows"]),ident,summary["exact"],summary["early_tick"],
              old["grade"]["own"],new["grade"]["own"],flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--core",type=int,default=2)
    p.add_argument("--cohort",choices=("rehearsal","fresh"),default="rehearsal")
    a = p.parse_args()
    e.motor.worker([a.core])
    main(e.prior.seal() if a.cohort=="rehearsal" else past.roster(),a.cohort)
