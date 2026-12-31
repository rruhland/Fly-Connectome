"""CL2062. Responsive play on matched flex modes and repeated desk alternatives."""
from pathlib import Path
from time import process_time
import sys

import numpy as np
from . import lift_space62_bank as setups,lift_space62_fit as fit,steer_flight56_transfer as prior
from .lift_space62_bank import bank,ROOT,live,delivery,policy

aim = fit.aim
T = prior.T
PRIMARY = ("same","fresh")
SHIFT = ("early","late")
ROLES = ("ordinary","lateral","current","learned","frozen","first","zero","reversed")


def sources(body):
    files = set(bank.stress.sources())
    files.update(Path(m.__file__) for m in (prior,aim,setups,fit,bank,live,policy,policy.mark,prior.earlier))
    files.update((Path(__file__),fit.LOCK,ROOT/"TRANSFER.md",ROOT/"screen.npz",fit.practice.old.weights("learned")))
    files.update(fit.weights(k) for k in fit.ROLES)
    if body!="fresh":
        files.add(prior.path(body))
        files.update(bank.stress.ROOT/f"proxy-{body}-{i}.json.gz" for i in range(bank.stress.N))
    return files


def roster(body):
    if body=="fresh":
        first,total = setups.SPLITS[body]
        return [(*world,None) for seed in range(first,first+total) for world in setups.matched(seed,T,True)]
    return prior.earlier.roster(body)


def models():
    return dict(fit.models(),steer=fit.practice.old.models()["learned"])


class Actor(prior.Actor):
    def __init__(self,role,weights):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.steer = weights["steer"]*(role!="ordinary")
        self.lift = (np.zeros(aim.DIM) if role in ("ordinary","lateral") else
                     weights["current" if role=="current" else "learned"])
        self.base = live.prior.player("curve")
        self.memory = policy.Memory()

    def session(self):
        model = bank.session(self.base,np.zeros(policy.DIM),np.zeros(policy.CONTEXT))
        model.frame = aim.Frame(self.steer,self.signal(),self.lift)
        return model

    def fingerprint(self):
        return super().fingerprint()+(self.lift.tobytes(),)


def score(body):
    start = process_time()
    worlds = roster(body)
    reference = None if body=="fresh" else delivery.read(prior.path(body))
    weights = models()
    players = [{k:Actor(k,weights) for k in ROLES} for _ in worlds]
    histories = {k:[[] for _ in worlds] for k in ROLES}
    rows = []
    for j in range(T):
        for i,(x,offers,law,archive) in enumerate(worlds):
            cache = {}
            for key in ROLES:
                actor = players[i][key]
                state = actor.fingerprint()
                if state not in cache:
                    sensor = (bank.camera(x,setups.SPLITS[body][0]+i//2,j) if body=="fresh" else
                              bank.stress.camera(x,i,j,"proxy"))
                    record,reading = prior.episode(offers[j],law,sensor,actor)
                    cache[state] = len(rows),reading
                    rows.append(dict(record,i=i,j=j))
                h,reading = cache[state]
                if reference is not None and key in ("ordinary","lateral"):
                    ref = (archive["rows"][archive["histories"]["carry"][j]["row"]] if key=="ordinary"
                         else reference["rows"][reference["histories"]["learned"][i][j]["row"]])
                    for item in ("command","hits","clearance","observed_pitch","start","end"):
                        assert rows[h][item]==ref[item],(i,j,key,item)
                item = dict(row=h,signal=actor.signal(),before=actor.save(),source=None)
                actor.update(reading,rows[h]["record"])
                histories[key][i].append(dict(item,after=actor.save()))
            assert len({rows[index]["start"] for index,_ in cache.values()})==1
            if j==0:
                assert len({histories[k][i][j]["row"] for k in ROLES[3:]})==1
        print(body,j,len(rows),round(process_time()-start,2),flush=True)
    return dict(rows=rows,histories=histories,body=body,pins=delivery.pins(sources(body)),cpu=process_time()-start)


def path(body):
    return ROOT/f"active-{body}.json.gz"


def extend():
    outcomes = []
    for key in PRIMARY:
        data = delivery.read(path(key))
        def pairs(name):
            return sum(data["rows"][h["row"]]["combined"]>=2
                       for history in data["histories"][name] for h in history[1:])
        outcomes.append(pairs("learned")>=pairs("ordinary"))
    return any(outcomes)


def run(name):
    if name not in PRIMARY+SHIFT:
        raise ValueError(name)
    if name in SHIFT and not extend():
        print("Skip",name)
    elif path(name).exists():
        delivery.read(path(name))
    else:
        delivery.store(path(name),score(name))


if __name__=="__main__":
    for name in sys.argv[1:]:
        run(name)
