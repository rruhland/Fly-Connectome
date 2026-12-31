"""Validate all roles from recorded observations, including holds and waits."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import wrist_entry106_panel as panel, wrist_entry106_hand as hand
from . import release_energy104_score as base
from .wrist_entry106_panel import fit,trial,previous,delivery,ROOT,ROLES

OUT=ROOT/"summary.json"


def agreement(data,w,params):
    n=0
    with trial.exchange(trial.SETS["shared"][1]):
        for key in ROLES:
            rows=data["groups"][key]
            assert [(r["i"],r["j"]) for r in rows]==list(np.ndindex(8,8))
            for r in rows:
                if r["j"]==0:
                    skill=panel.Skill(key,w,params)
                assert r["before"]==skill.save()
                actor=skill.start()
                signal,u=base.audit.reissue(r["log"],actor)
                assert r["command"]==u
                base.check.validate(np.array(u),r["start"],r["end"],4)
                for k,h in (("combined",.045),("combined50",.05),("small",.025)):
                    assert r[k]==base.play.lift.streak(r["hits"][:len(r["clearance"])],r["clearance"],h)
                assert r["reading"]==json.loads(json.dumps(base.play.live.records.bank.pack(signal)))
                updated=skill.finish(actor,signal)
                assert all(v==r[k] for k,v in updated.items())
                if r["used"] is not None:
                    assert r["used"][0]==r["log"][r["start"]][0]
                n+=len(u)
    return n


def predictive(rows,w):
    errors=[]
    for r in rows:
        for stamp,x,h,error in r["samples"]:
            fixed=h-w[0]-w[1]*x
            errors.append((r["j"],error,fixed,stamp))
    def score(data):
        if not len(data):
            return dict(n=0)
        e=np.asarray(data)
        return dict(n=len(e),mm=(np.mean(abs(e[:,1:3]),axis=0)*1000).tolist(),
                    m90=(np.percentile(abs(e[:,1:3]),90,axis=0)*1000).tolist())
    return dict(all=score(errors),first=score([r for r in errors if not r[0]]),
                later=score([r for r in errors if r[0]]))


def diagnostics(rows):
    contact=[len(r["clearance"]) for r in rows]
    added=[r for r in rows if r["used"]]
    return dict(ordinary=base.splits(rows),entry=base.stats(added) if added else None,
              contacts=[sum(t>=n for t in contact) for n in range(1,6)],
              no_second=sum(r["active"] and k==1 for r,k in zip(rows,contact,strict=True)))


def count_controls(rows):
    answer={}
    for h in (0,160):
        for label in hand.SCENES:
            a=[r for r in rows if r["height"]==h and r["scene"]==label]
            assert [r["j"] for r in a]==list(range(8))
            name=f"{h}_{label}"
            answer[name]={}
            for key in hand.roles:
                triggers=[z for r in a if (z:=r["triggers"][key])]
                answer[name][key]=dict(n=len(triggers),early=sum(not z["late"] for z in triggers),
                                 new=sum(z["new"] for z in triggers))
    return answer


def run():
    t=process_time()
    files={Path(__file__),Path(base.__file__),Path(base.check.__file__),Path(base.audit.__file__)}
    weight=fit.prior(files)
    cost=0.
    for f in (fit.FIT,fit.REPORT):
        d=json.loads(f.read_bytes())
        assert delivery.pins(map(Path,d["pins"]))==d["pins"]
        files.update({f,*map(Path,d["pins"])})
        cost+=d["cpu"]
    params=previous.previous.app.weights()[1]
    panels={}
    for h in previous.H:
        archive=panel.inputs(files,h)
        d=base.read(ROOT/f"height-{h}.json.gz",files)
        assert d["height"]==h
        cost+=d["cpu"]
        n=agreement(d,weight,params)
        rows=d["groups"]
        predictions=predictive(rows["carry"],weight)
        stats={key:diagnostics(rr) for key,rr in rows.items()}
        compare={key:base.contrast(rows["carry"],rr) for key,rr in rows.items() if key!="carry"}
        compare["prior"]=base.contrast(rows["carry"],archive["carry"])
        panels[h]=dict(stats=stats,compare=compare,prediction=predictions,reads=n)
        print(h,n,[(key,ss["ordinary"]["all"]["combined"][:3],ss["no_second"])
                       for key,ss in stats.items()],predictions["later"],flush=True)
    hands=base.read(hand.OUT,files)
    for r in hands["rows"]:
        hand.replay(r,weight,params)
    controls=count_controls(hands["rows"])
    print(controls)
    cost+=hands["cpu"]+process_time()-t
    print("cpu",cost)
    with OUT.open("x") as f:
        json.dump(dict(panels=panels,controls=controls,pins=delivery.pins(files),cpu=cost),
                  f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
