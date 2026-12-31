"""CL2105. Independent physics, arm clearance and chronological public reissue."""
from pathlib import Path
import sys
import numpy as np

from . import rally_depth105_play as study
from .rally_depth105_play import job, prior, io, ROOT, native, STREAM

OUT = ROOT/"clearance.json.gz"


def repeat(w,a,cad,witness,pt):
    a.launch(pt["shot"],card=pt["card"])
    a.partner.reset(seed=pt["card"]["seed"])
    monitor = witness.Inspector(cad)
    w.W.guarded(a,monitor)
    try:
        for obs,u in zip(pt["obs"],pt["actions"],strict=True):
            np.testing.assert_array_equal(obs[2],a.joints[:5])
            assert max(abs(np.asarray(u))) <= .8 and u[-1] == 0.
            _,_,done,cap,_ = a.exchange(np.array(u), w.W.motor.MP.FAR_COMMAND)
            assert not cap
        assert bool(done) == pt["done"]
        assert w.digest_json(a.events) == w.digest_json(pt["events"])
        assert w.digest_json(a.point_placements()) == w.digest_json(pt["placements"])
        offered,win,reply = study.grade(a.events)
        stamps = [e["time"] for e in a.events if e["kind"]=="legal_return" and e["side"]==1]
        proof = dict(count=dict(closing=int(win)), stats=dict(near_score_times=stamps,answered=int(reply)))
        return dict(offered=offered,**monitor.report(a,proof))
    finally:
        a.sample_clearance(False)


def pair(record,reference):
    assert len(record["points"]) == len(reference["points"])
    first = None
    for i,(p,q) in enumerate(zip(record["points"],reference["points"],strict=True)):
        assert p["card"]==q["card"] and p["shot"]==q["shot"]
        k = next((u for u,(a,b) in enumerate(zip(p["actions"],q["actions"])) if a!=b),None)
        if k is None:
            assert all(p[key]==q[key] for key in ("events","placements","obs","actions"))
        else:
            assert i == len(reference["points"])-1 and first is None
            assert p["obs"][:k+1] == q["obs"][:k+1]
            left,right = [x["placements"]["delivered"][0] for x in (p,q)]
            assert all(left[key] == right[key] for key in ("near_bounce","far_contact"))
            first = k
    return first


def proof(rows,files,source):
    from . import rival_clearance as witness
    records = []
    with witness.court(native.READY,files) as (w,a,cad,counts):
        for row in rows:
            result = {}
            for key, record in row["records"].items():
                pts = record["points"]
                for j,p in enumerate(pts):
                    card,shot = source(row["i"],j)
                    assert p["card"] == card and p["shot"] == shot
                checks = [repeat(w,a,cad,witness,p) for p in pts]
                assert all(not c["offered"] for c in checks[:-1])
                assert checks[-1]["offered"] and checks[-1]["scored"] == record["win"]
                assert checks[-1]["replies"] == record["answered"]
                start = pair(record,row["records"]["prior"])
                result[key] = dict(first=start,checks=checks)
            records.append(dict(i=row["i"],records=result))
            if len(records)%16==0:
                print(len(records),round(job.cpu(),1),flush=True)
    return records


def run():
    from . import intercept_games
    files = {Path(__file__),Path(intercept_games.__file__)}
    rows = []
    with prior.court("carry") as (_, practice, models, locked), intercept_games.context(),job.guard.supported() as missing:
        weights = study.checked(locked)
        roles = {k:study.player(k,practice,weights) for k in study.ROLES}
        for begin in range(0,STREAM.starts,16):
            data = io.checked(study.path(begin),files)
            for row in data["rows"]:
                assert row["i"]==len(rows) and set(row["roles"])==set(study.ROLES)
                study.reissue(roles,models,row)
                rows.append(row)
    assert len(rows)==STREAM.starts
    results = proof(rows, files, STREAM.serve)
    io.save(OUT,files,results=results,missing=missing)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()
