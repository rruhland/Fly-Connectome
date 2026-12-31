"""CL2077. Disjoint native assessment. Independent histories on a common measured roster."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import rival_renew71 as source, rival_speed74 as speed
from .rival_renew71 import job,proof,witness,pressure,old,update

ROOT=Path("artifacts/cl2077_rival_field")
RESERVE=ROOT.parent/"tt2438_cl2077_roster"
PLAN=ROOT/"PROTOCOL.md"
DECK=RESERVE/"allocation.json"
LOCK=ROOT/"lock.json"
RANGES=ROOT/"ranges.json"
SEED=32207700
ROLES=("carry","frozen","reference")
HIGH=True


def controller(role):
    def new(a,models):
        ordinary,high=models
        if role=="reference":
            return (source.learner if HIGH else old.learner)(a,ordinary)
        if HIGH:
            from . import rival_balance76
            motor=rival_balance76.extend(source.Controller)
            arms,direction=ordinary
            return motor(a,*arms,opening=direction,balance=high,response="hold")
        return source.learner(a,ordinary)
    return new


@contextmanager
def protocol():
    with old.protocol():
        prior,previous,bank=job.player,job.state,job.library
        def player(role,practice):
            if role not in ROLES:
                raise ValueError(role)
            a=prior("frozen" if role=="frozen" else "carry",practice)
            if role!="reference" or HIGH:
                a.retarget=update.Memory(writes=role!="frozen")
            return a
        def state(a):
            info=previous(a)
            if hasattr(a,"retarget"):
                info["ordinary_rising"]=a.retarget.signature()
            return info
        def library(files):
            files.update({PLAN,Path(__file__),Path(source.__file__),Path(speed.__file__),
                          Path(old.__file__),*update.sources(),source.ROOT/"summary.json"})
            auxiliary=None
            if HIGH:
                from . import rival_balance76
                auxiliary=rival_balance76.load(files)
            return bank(files),auxiliary
        with (patch.multiple(job,ROOT=ROOT,RESERVE=RESERVE,DECK=DECK,PLAN=PLAN,LOCK=LOCK,
                  SEED=SEED,ROLES=ROLES,player=player,state=state,controller=controller,library=library),
              patch.multiple(proof,ROOT=ROOT,DECK=DECK,ROLES=ROLES)):
            yield


def check(deck):
    a=json.loads(DECK.read_bytes())
    assert a["deck"]==deck and a["study"]==str(PLAN) and a["seed"]==SEED
    stamps=deck["fingerprints"]
    assert len(stamps)==len(set(stamps.values()))==40
    assert not any(91000000<=int(x)<=91099999 for x in stamps)
    for j in range(2433,2438):
        prev,=ROOT.parent.glob(f"tt{j}_cl*_roster/allocation.json")
        past=json.loads(prev.read_bytes())["deck"]["fingerprints"]
        assert set(past).isdisjoint(stamps) and set(past.values()).isdisjoint(stamps.values())


def allocate():
    from scripts.experimental import tt562_rehearsal_course as allocator
    pool,raw=allocator.S.match.measured()
    eligible=pool.eligible
    comparisons=[]
    def enroll(records,deny,bounds):
        a=eligible(records,deny,bounds)
        b=eligible(records,deny,old.expansion.broader(bounds))
        assert len(a)<=19 and set(a).issubset(b)
        comparisons.append((len(a),len(b),bounds.copy()))
        return b
    with protocol(),patch.object(pool,"eligible",enroll):
        job.allocate()
        deck=job.roster()[0]
        check(deck)
    (previous,expanded,bounds),=comparisons
    measured=old.expansion.describe(deck,raw,pool,bounds)
    data=dict(old=previous,current=expanded,limits=bounds.tolist(),measured=measured,
              extended=old.expansion.broader(bounds).tolist(),pins=job.pins(
              {Path(__file__),DECK,LOCK,PLAN,Path(old.expansion.__file__)}))
    with RANGES.open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
    print(previous,expanded,sum(bool(m["outside"]) for m in measured if m["assessment"]))


@contextmanager
def court(role):
    if role not in ROLES:
        raise ValueError(role)
    with protocol():
        inputs=job.roster()
        check(inputs[0])
        with patch.object(job,"roster",lambda:inputs):
            yield inputs


def play():
    ready=job.read(job.earlier.path("original",0))["ready"]
    with (court("carry") as (deck,practice,models,locked),pressure.clearance.fast.enabled(),
          job.field.court(ready) as (env,capture),job.guard.supported() as absent,
          speed.enabled(env,capture) as (camera,measures)):
        players={k:job.player(k,practice) for k in ROLES}
        for i in range(24):
            for k,a in players.items():
                dst=job.path(k,i)
                n=len(absent)
                if dst.exists():
                    item=job.read(dst)
                    assert (item["i"],item["role"],item["pins"])==(i,k,locked)
                    job.reissue(a,models,item)
                    assert item["absent"]==absent[n:]
                    continue
                t=job.cpu()
                before=job.state(a)
                counts=measures.copy()
                g=job.game.launch(env,deck,i,ready,a,models,camera,controller(k))
                after=job.state(a)
                if k=="frozen":
                    assert before==after
                elapsed=job.cpu()-t
                job.game.write(dst,dict(i=i,role=k,deck=str(DECK),ready=ready,game=g,
                                before=before,after=after,absent=absent[n:],pins=locked,
                                cache=dict(measures-counts),cpu=elapsed))
                print(k,i,g["returns"],after["n"],round(elapsed,2),flush=True)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    if sys.argv[1]=="allocate":
        allocate()
    elif sys.argv[1]=="play":
        play()
    elif sys.argv[1]=="verify":
        from . import rival_field77
        witness.verify(sys.argv[2],rival_field77)
    else:
        raise ValueError(sys.argv[1])
