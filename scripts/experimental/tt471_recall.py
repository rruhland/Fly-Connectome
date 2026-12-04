"""Replay the earliest learned paid openings with the final online body memory."""
from argparse import ArgumentParser
from statistics import median

from . import tt471_online_body_examples as study
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


def describe(point):
    offers=rally_outcomes(point["events"])
    return dict(legal=point["closing_count"],opening=bool(offers and offers[0]["legal"]),
                answered=sum(o["powered"] for o in offers))


def run(core):
    root=study.ROOT
    plan=study.initialize()
    model_path=root/"trained.json.gz"
    trained=_read(model_path)
    online=_read(root/"online.json.gz")["rows"]
    if len(online)!=len(plan["cards"]) or trained["plan"]!=_hash(study.PLAN):
        raise ValueError("Missing the completed online sequence")
    chosen=[r for r in online if describe(r["point"])["opening"]][:6]
    if not chosen:
        raise ValueError("No previously paid opening to reissue")
    memory=study.Memory(trained["rows"],trained["inverse"])
    study.M.worker([core])
    rows=[]
    for initial in chosen:
        first=initial["point"]
        replay=study.play(first["card"],first["shot"],memory,False)["point"]
        same_delivery=study.body.old.same_feed(first,replay)
        rows.append(dict(id=first["card"]["id"],before=describe(first),replay=describe(replay),
                         same_commands=first["actions"]==replay["actions"],same_delivery=same_delivery,point=replay))
    _write(root/"recall.json.gz",dict(model=_hash(model_path),rows=rows))
    _write(root/"recall-summary.json",dict(ids=[r["id"] for r in rows],
           before=sum(r["before"]["legal"] for r in rows),replay=sum(r["replay"]["legal"] for r in rows),
           matched_deliveries=sum(r["same_delivery"] for r in rows),
           opening_retained=sum(r["replay"]["opening"] for r in rows),
           median_before=median(r["before"]["legal"] for r in rows),
           median_replay=median(r["replay"]["legal"] for r in rows),
           changed_points=sum(r["before"]["legal"]!=r["replay"]["legal"] for r in rows)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--core",type=int,default=4)
    run(p.parse_args().core)
