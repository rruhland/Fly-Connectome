"""Validate every public write, waiting read, cue, command and powered tally."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import rebound_practice107_panel as app, rebound_practice107_hand as hand
from . import release_energy104_score as base, wrist_entry106_panel as earlier
from .rebound_practice107_panel import ROOT,trial,play,screen,fast,train,delivery,ROLES,H

OUT=ROOT/"summary.json"


def load(files,f):
    d=json.loads(f.read_bytes())
    assert delivery.pins(map(Path,d["pins"]))==d["pins"]
    files.update(map(Path,d["pins"]))
    files.add(f)
    return d


def redo(groups,w,params):
    reads=0
    with trial.exchange(trial.SETS["shared"][1]):
        for key in ROLES:
            rows=groups[key]
            assert [(r["i"],r["j"]) for r in rows]==list(np.ndindex(8,8))
            for r in rows:
                if r["j"]==0:
                    skill=app.Skill(w,key)
                assert (r["before"],r["trace"])==skill.save()
                actor=skill.session(params)
                result,u=base.audit.reissue(r["log"],actor)
                assert r["command"]==u
                assert r["turn"]==actor.vision.first and r["error"]==actor.drive.errors
                if r["turn"] is not None:
                    assert r["turn"][0]==r["log"][r["start"]][0]
                assert json.loads(json.dumps(play.live.records.bank.pack(result)))==r["reading"]
                base.check.validate(np.array(u),r["start"],r["end"],4)
                for k,h in (("combined",.045),("combined50",.05),("small",.025)):
                    assert play.lift.streak(r["hits"][:len(r["clearance"])],r["clearance"],h)==r[k]
                skill.receive(result)
                assert (r["after"],r["retained"])==skill.save()
                reads+=len(u)
    return reads


def stats(rows):
    elapsed=[r["hits"][1][3]-r["start"]/30. for r in rows if r["active"] and len(r["hits"])>=2]
    return dict(**base.splits(rows),
        seen_second=len(elapsed),lead_second_ms=(
             np.percentile(elapsed,[10,50,90])*1000.).tolist() if elapsed else [],
        updates=sum(r["trace"]!=r["retained"] for r in rows),
        powered_hits=sum(r["combined"] for r in rows))


def control(rows,w,params):
    assert len(rows)==len(hand.SCENES)*8*len(H)
    for r in rows:
        hand.verify(r,w,params)
    out={}
    for h in H:
        out[h]={}
        for s in hand.SCENES:
            group=[r for r in rows if r["height"]==h and r["scene"]==s]
            assert [r["j"] for r in group]==list(range(8))
            active=[r["trigger"] for r in group if r["trigger"]]
            out[h][s]=dict(n=len(active),after=sum(r["late"] for r in active))
    return out


def score():
    t=process_time()
    files=app.fileset()|{Path(__file__),Path(base.__file__),Path(base.check.__file__),
          Path(base.audit.__file__),Path(hand.__file__),Path(earlier.__file__)}
    w,fit=screen.load()
    params=fast.base.app.weights()[1]
    cpu=fit+load(files,train.CHECK)["cpu"]+load(files,screen.OUT)["cpu"]
    panels={}
    for height in H:
        r=base.read(ROOT/f"height-{height}.json.gz",files)
        assert r["height"]==height
        cpu+=r["cpu"]
        groups=r["groups"]
        reads=redo(groups,w,params)
        controls=base.read(earlier.ROOT/f"height-{height}.json.gz",files)
        assert controls["height"]==height
        compare=dict(groups,descent=controls["groups"]["carry"])
        data={key:stats(rows) for key,rows in groups.items()}
        contrasts={key:base.contrast(groups["carry"],rows) for key,rows in compare.items() if key!="carry"}
        advances=all(d["gained"]>d["lost"] for d in contrasts["descent"][:2])
        panels[height]=dict(stats=data,compare=contrasts,advance=advances,reads=reads)
        print(height,reads,advances,[r["all"]["combined"] for r in data.values()],flush=True)
    hands=base.read(hand.OUT,files)
    checks=control(hands["rows"],w,params)
    cost=cpu+hands["cpu"]+process_time()-t
    print(checks,"cpu",cost,flush=True)
    with OUT.open("x") as f:
        json.dump(dict(panels=panels,control=checks,pins=delivery.pins(files),cpu=cost),f,
             allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    score()
