"""CL1986. New measured launches, independent complete games, matched learning controls."""
from pathlib import Path
from unittest.mock import patch
import sys
import json

from . import rival_combined_native as field, rival_games as base
from .rival_combined_native import earlier,game,guard,cpu,pins,read,policy

ROOT=Path("artifacts/cl1986_rival_random")
RESERVE=ROOT.parent/"tt2434_cl1986_roster"
PLAN=ROOT/"PROTOCOL.md"
DECK=RESERVE/"allocation.json"
LOCK=ROOT/"lock.json"
SEED=32198600
ROLES=("original","high","frozen")


class Ordinary(base.Controller):
    def forecast(self,t):
        super().forecast(t)
        self.sign=self.current["side"]=0
        return self.sign


def library(files):
    files.update({PLAN,Path(__file__),field.ROOT/"summary.json"})
    return field.library(files,"high")


def allocate():
    from . import fresh_revision as fresh
    assert not LOCK.exists() and not DECK.exists()
    _,_,refs=earlier.roster()
    files=set(map(Path,refs))
    library(files)
    with LOCK.open("x") as f:
        json.dump(pins(files),f,sort_keys=True)
        f.write("\n")
    with patch.multiple(fresh,ROOT=ROOT,RESERVE=RESERVE,ALLOCATION=DECK,SEED=SEED):
        fresh.allocate()


def roster():
    lock=json.loads(LOCK.read_bytes())
    assert all(earlier.digest(k)==v for k,v in lock.items())
    files={LOCK,DECK,ROOT/"sources.json.gz",*map(Path,lock)}
    data=json.loads(DECK.read_bytes())
    assert all(earlier.digest(k)==v for k,v in data["pins"].items())
    assert all(earlier.digest(k)==v for k,v in read(ROOT/"sources.json.gz").items())
    deck=data["deck"]
    assert len(deck["assessment"])==24 and len(deck["fingerprints"])==40
    _,practice,prior=earlier.roster()
    ids=set(map(int,deck["fingerprints"]))
    assert ids.isdisjoint(p["card"]["id"] for g in practice for p in g["points"])
    model=library(files)
    return deck,practice,model,pins(files)


def player(role,practice):
    if role not in ROLES:
        raise ValueError(role)
    a=earlier.player("original",practice)
    if role=="frozen":
        assert a.player.mode=="carry" and a.player.gain.read()==0.
        # Preserve visible later evidence and the ordinary command code.
        # Suppress the write and update count in intercept_games.Player.
        a.player.mode="fixed"
    return a


def controller(role):
    if role=="original":
        return lambda a,m:Ordinary(a,m.low)
    return policy.Controller


def path(role,i):
    return ROOT/f"{role}-{i}.json.gz"


def state(a):
    return earlier.state(a,"original")


def reissue(a,models,row):
    assert row["before"]==state(a)
    who=controller(row["role"])(a,models)
    who.begin((-1,1)[row["i"]%2])
    game.issue(who,row["game"])
    assert row["after"]==state(a)


def run(role):
    deck,practice,models,locked=roster()
    ready=read(earlier.path("original",0))["ready"]
    with field.court(ready) as (env,capture),guard.supported() as missing:
        a=player(role,practice)
        for i in range(24):
            p=path(role,i)
            first=len(missing)
            if p.exists():
                row=read(p)
                assert (row["i"],row["role"],row["pins"])==(i,role,locked)
                reissue(a,models,row)
                assert row["absent"]==missing[first:]
                continue
            start=cpu()
            before=state(a)
            g=game.launch(env,deck,i,ready,a,models,capture,controller(role))
            after=state(a)
            if role=="frozen":
                assert before==after
            game.write(p,dict(i=i,role=role,deck=str(DECK),ready=ready,game=g,before=before,
                              after=after,absent=missing[first:],pins=locked,cpu=cpu()-start))
            print(role,i,g["returns"],after["n"],len(g["samples"]),round(cpu(),2),flush=True)


if __name__=="__main__":
    sys.setrecursionlimit(7400)
    if sys.argv[1]=="allocate":
        allocate()
    else:
        run(sys.argv[1])
