"""CL2056. Matched paired projection and actuator comparison in simulation only."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np

from . import adaptive_drift52_transfer as earlier
from . import steer_flight56_bank as setups,steer_flight56_fit as fit
from .steer_flight56_bank import bank,ROOT,live,delivery,policy

aim = fit.aim
T = 8
BODIES = ("fresh","same","early","late")
ROLES = ("ordinary","current","learned","frozen","zero","first","reversed","swapped")


def sources():
    files = set(bank.stress.sources())
    files.update(Path(m.__file__) for m in (earlier,aim,setups,fit,bank,live,policy,policy.mark))
    files.update((fit.LOCK,ROOT/"TRANSFER.md",ROOT/"screen.npz"))
    files.update(fit.weights(k) for k in fit.ROLES)
    files.update(bank.stress.ROOT/f"proxy-{b}-{i}.json.gz" for b in earlier.BODIES
                 for i in range(bank.stress.N))
    return files


def roster(body):
    if body=="fresh":
        first,total = setups.SPLITS[body]
        return [(*world,None) for seed in range(first,first+total) for world in setups.matched(seed,T,True)]
    return earlier.roster(body)


def model(role,weights):
    if role=="ordinary":
        return np.zeros(aim.DIM)
    return weights["current" if role=="current" else "learned"]


class Actor:
    def __init__(self,role,weights):
        self.role = role
        self.steer = model(role,weights)
        self.base = live.prior.player("curve")
        self.memory = policy.Memory()

    def signal(self):
        value = float(self.memory.state()[1])
        return -value if self.role=="reversed" and value else value

    def session(self):
        player = bank.session(self.base,np.zeros(policy.DIM),np.zeros(policy.CONTEXT))
        player.frame = aim.Frame(self.steer,self.signal())
        return player

    def save(self):
        return [self.base.save(),self.memory.snapshot()]

    def fingerprint(self):
        return (self.base.weights().tobytes(),self.base.estimate().values().tobytes(),
                self.steer.tobytes(),self.signal())

    def update(self,reading,record):
        if self.role=="frozen":
            return
        self.base.update(reading)
        if self.role in ("ordinary","current","zero") or (self.role=="first" and self.memory.count):
            return
        self.memory.add(record)


def assignment(key,i,records):
    other = i^1
    row = records[i]
    if key!="swapped" or row is None or records[other] is None:
        return row,None
    return dict(row,drift=records[other]["drift"]),other


def episode(p,law,sensor,actor):
    player = actor.session()
    with patch.object(live.s,"c",delivery.Apparatus(law)):
        row,log,dense = live.s.run(p,player,live.replay.Delivery(sensor,player.vision),details=True)
    assert not player.orientation.present
    row.pop("decision_ms")
    bank.dev.audit(p,law,row,dense)
    live.replay.verify(row)
    trace = policy.Trace()
    for item in log:
        trace.observe(*item)
    reading = trace.reading()
    row.update(record=trace.evidence(reading),reading=live.records.bank.pack(reading),log=earlier.encode(log),
               late=bool(row["active"] and row["hits"] and row["start"]/30>=row["hits"][0][3]),
               reason=next((q.reason for _,q,_ in log if q.ended),"timeout" if row["active"] else "waiting"))
    return row,reading


def score(body):
    start = process_time()
    worlds = roster(body)
    weights = fit.models()
    players = [{k:Actor(k,weights) for k in ROLES} for _ in worlds]
    histories = {k:[[] for _ in worlds] for k in ROLES}
    rows = []
    for j in range(T):
        pending = {}
        for i,(x,offers,law,archive) in enumerate(worlds):
            cache = {}
            for key in ROLES:
                actor = players[i][key]
                state = actor.fingerprint()
                if state not in cache:
                    cache[state] = len(rows)
                    sensor = (bank.camera(x,setups.SPLITS[body][0]+i//2,j) if body=="fresh" else
                              bank.stress.camera(x,i,j,"proxy"))
                    record,reading = episode(offers[j],law,sensor,actor)
                    pending[len(rows)] = reading
                    rows.append(dict(record,i=i,j=j))
                h = cache[state]
                if key=="ordinary" and archive is not None:
                    ref = archive["rows"][archive["histories"]["carry"][j]["row"]]
                    for item in ("command","hits","clearance","observed_pitch"):
                        assert rows[h][item]==ref[item],(i,j,item)
                histories[key][i].append(dict(row=h,signal=actor.signal(),before=actor.save()))
            assert len({rows[index]["start"] for index in cache.values()})==1
            if j==0:
                assert len({histories[k][i][j]["row"] for k in ROLES[2:]})==1
        for key in ROLES:
            seen = [rows[g[j]["row"]]["record"] for g in histories[key]]
            for i,actors in enumerate(players):
                h = histories[key][i][j]
                record,source = assignment(key,i,seen)
                actors[key].update(pending[h["row"]],record)
                h.update(source=source,after=actors[key].save())
        print(body,j,len(rows),round(process_time()-start,2),flush=True)
    return dict(rows=rows,histories=histories,body=body,pins=delivery.pins(sources()),cpu=process_time()-start)


def path(body):
    return ROOT/f"active-{body}.json.gz"


if __name__=="__main__":
    for name in sys.argv[1:]:
        if name not in BODIES:
            raise ValueError(name)
        if path(name).exists():
            delivery.read(path(name))
        else:
            delivery.store(path(name),score(name))
