"""CL1990. A chronological reset or freeze of the identical learned motion."""
from pathlib import Path
from time import process_time
import sys
import json
import numpy as np

from . import rival_random as source, rival_settle as next_arm
from .rival_random import field, earlier, guard, read, game, pins

ROOT=Path("artifacts/cl1990_rival_retention")
PLAN=ROOT/"PROTOCOL.md"
ROLES=("highreset","settlereset","settlefixed")


def opponent(role):
    if role not in ROLES:
        raise ValueError(role)
    return "high" if role.startswith("high") else "settle"


def path(role,i):
    return ROOT/f"{role}-{i}.json.gz"


def primary(role,i):
    if opponent(role)=="high":
        return source.path("high",i)
    return next_arm.inputs("settle")[0][i]


def roster(role):
    deck,practice,library,locked=source.roster()
    files={*map(Path,locked),Path(__file__),PLAN,Path(next_arm.__file__)}
    if opponent(role)=="settle":
        library=next_arm.models(files,library)
    files.update(primary(role,i) for i in range(24))
    return deck,practice,library,pins(files)


def factory(role):
    return source.controller("high") if opponent(role)=="high" else next_arm.held.Controller


def player(role,practice):
    return source.player("frozen" if role=="settlefixed" else "high",practice)


def start(role,i,practice,library):
    arm=player(role,practice)
    assert source.state(arm)["n"]==0 and arm.player.gain.read()==0.
    actor=factory(role)(arm,library)
    actor.begin((-1,1)[i%2])
    return actor


def exact(actor,g):
    """Accept an existing native trajectory only after public step-by-step reproduction."""
    lens=dict(g["samples"])
    assert len(lens)==len(g["samples"])
    for p in g["points"]:
        actor.point()
        for obs,act in zip(p["obs"],p["actions"],strict=True):
            receipt,x,q,ref=obs
            t=actor.ordinary.phase
            if actor.wants_view()!=(t in lens):
                return None
            move=actor.step(receipt,x,np.array(q),np.array(ref),lens.pop(t,None))
            if not np.array_equal(move,act[:5]):
                return None
    assert not lens and actor.samples==g["samples"]
    return dict(g,trials=actor.trials,requests=actor.ordinary.requests,
                history=actor.ordinary.player.memory.n,samples=actor.samples)


def reissue(role,i,row,practice,library,locked):
    assert (row["i"],row["role"],row["pins"],row["deck"])==(i,role,locked,str(source.DECK))
    actor=start(role,i,practice,library)
    with guard.supported() as absent:
        game.issue(actor,row["game"])
    assert row["after"]==source.state(actor.ordinary) and row["absent"]==absent
    if row["identical"]:
        original=read(primary(role,i))["game"]
        assert all(original[k]==row["game"][k] for k in ("points","returns","complete","samples"))
    return row["game"]


def run(role):
    deck,practice,library,locked=roster(role)
    ready=read(earlier.path("original",0))["ready"]
    with field.court(ready) as (env,capture):
        for i in range(24):
            dest=path(role,i)
            if dest.exists():
                reissue(role,i,read(dest),practice,library,locked)
                continue
            t0=process_time()
            a=start(role,i,practice,library)
            with guard.supported() as absent:
                g=exact(a,read(primary(role,i))["game"])
            same=g is not None
            if not same:
                arm=player(role,practice)
                with guard.supported() as absent:
                    g=game.launch(env,deck,i,ready,arm,library,capture,factory(role))
            else:
                arm=a.ordinary
            assert g["complete"] and g["points"][0]["card"]==deck["assessment"][i]
            row=dict(i=i,role=role,ready=ready,deck=str(source.DECK),game=g,
                     after=source.state(arm),absent=absent,pins=locked,identical=same,
                     cpu=process_time()-t0)
            reissue(role,i,row,practice,library,locked)
            game.write(dest,row)
            print(role,i,g["returns"],g["history"],same,round(process_time(),2),flush=True)


def verify(role):
    paths=[path(role,i) for i in range(24)]
    field.witness.verify(paths,source.DECK,ROOT/f"{role}.json")


if __name__=="__main__":
    sys.setrecursionlimit(7500)
    role=sys.argv[1]
    if role not in ROLES:
        raise ValueError(role)
    if len(sys.argv)==2:
        run(role)
    elif sys.argv[2]=="verify":
        verify(role)
    else:
        raise ValueError(sys.argv)
