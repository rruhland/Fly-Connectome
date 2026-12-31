"""CL2052. Chronological paired-camera comparisons, no setup labels in inference."""
from dataclasses import asdict
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import adaptive_drift52_bank as bank, adaptive_drift52_fit as fit
from .adaptive_drift52_bank import policy,stress,delivery,live,ROOT

ROLES = ("ordinary","frozen","learned","first","zero_lateral","reversed","shuffled")
BODIES = ("same","early","late")
T = 8
FRESH = 520900


def sources():
    files = set(stress.sources())
    files.update((Path(__file__),Path(policy.__file__),Path(policy.mark.__file__),
                  Path(bank.__file__),Path(fit.__file__),Path(bank.signed.__file__),
                  fit.LOCK,fit.WEIGHTS,ROOT/"TRANSFER.md",ROOT/"screen.npz"))
    files.update(stress.ROOT/f"proxy-{body}-{i}.json.gz" for body in BODIES for i in range(stress.N))
    return files


class Player:
    def __init__(self,key):
        self.key = key
        self.base = live.prior.player("curve")
        self.memory = policy.Memory()

    def state(self):
        return [self.base.save(),self.memory.snapshot()]

    def signal(self):
        value = self.memory.state()
        if self.key=="zero_lateral":
            value[1] = 0.
        if self.key=="reversed" and value[1]:
            value[1] *= -1.
        return value

    def update(self,reading,record):
        if self.key=="frozen" or (self.key=="first" and self.memory.count):
            return
        self.base.update(reading)
        if self.key!="ordinary":
            self.memory.add(record)


def assign(records):
    """Rotate earlier lateral responses among the complete, usable measurements."""
    ready = [i for i,r in enumerate(records) if r is not None]
    return dict(zip(ready,ready[1:]+ready[:1])) if len(ready)>1 else {}


def roster(body):
    if body=="fresh":
        return [(*bank.draw(FRESH+i,T,True),None) for i in range(24)]
    if body not in BODIES:
        raise ValueError(body)
    law = np.asarray(delivery.read(delivery.fit.FIT)["kernels"][body])
    x,launches,ids = stress.conditions()
    rows = []
    for i,sensor in enumerate(x):
        history = delivery.read(stress.ROOT/f"proxy-{body}-{i}.json.gz")
        assert history["model"]==ids[i]
        pts = []
        for j,a in enumerate(launches[i]):
            pos,vel,_ = stress.release(a)
            p, = stress.fitted.parameters(sensor[None],pos,vel)
            idx = history["histories"]["carry"][j]["row"]
            assert p.tolist()==history["rows"][idx]["params"]
            pts.append(p)
        rows.append((sensor,np.array(pts),law,history))
    return rows


def encode(log):
    return [[obs.time,list(obs.q),list(obs.ref),obs.blade,[asdict(f) for f in obs.frames],
             req.enabled,req.ended,req.reason] for obs,req,_ in log]


def advance(history,players,rows,pending,key,j):
    measurements = [rows[history[key][i][j]["row"]]["record"] for i in range(len(players))]
    shift = assign(measurements) if key=="shuffled" else {}
    for i,agent in enumerate(players):
        entry = history[key][i][j]
        record = measurements[i]
        if i in shift:
            assert shift[i]!=i
            record = dict(record,drift=measurements[shift[i]]["drift"])
        agent[key].update(pending[entry["row"]],record)
        entry.update(source=shift.get(i),after=agent[key].state())


def evaluate(body,parameters):
    start = process_time()
    roster_rows = roster(body)
    players = [{k:Player(k) for k in ROLES} for _ in roster_rows]
    history = {k:[[] for _ in roster_rows] for k in ROLES}
    rows = []
    for j in range(T):
        pending = {}
        for i,(x,drops,law,archive) in enumerate(roster_rows):
            cache = {}
            for key in ROLES:
                player = players[i][key]
                actor = player.base
                signal = player.signal()
                token = actor.weights().tobytes(),actor.estimate().values().tobytes(),signal.tobytes()
                if token not in cache:
                    cache[token] = len(rows)
                    sensor = (bank.camera(x,FRESH+i,j) if body=="fresh" else stress.camera(x,i,j,"proxy"))
                    r,obs,log = bank.episode(drops[j],law,sensor,actor,parameters,signal)
                    pending[len(rows)] = obs
                    small = bank.dev.score.streak(r["hits"][:len(r["clearance"])],r["clearance"],.025)
                    rows.append(dict(r,i=i,j=j,log=encode(log),small=small))
                index = cache[token]
                if archive is not None and key in ("ordinary","frozen"):
                    reference = "carry" if key=="ordinary" else "frozen"
                    old = archive["rows"][archive["histories"][reference][j]["row"]]
                    for name in ("start","end","command","hits","observed_pitch","clearance"):
                        assert old[name]==rows[index][name],(body,i,j,key,name)
                history[key][i].append(dict(row=index,before=player.state(),signal=signal.tolist()))
            if j==0:
                assert len(cache)==1
            assert len({rows[r]["start"] for r in cache.values()})==1
        for key in ROLES:
            advance(history,players,rows,pending,key,j)
        print(body,j,len(rows),round(process_time()-start,2),flush=True)
    return dict(body=body,rows=rows,histories=history,pins=delivery.pins(sources()),cpu=process_time()-start)


def path(name):
    return ROOT/f"panel-{name}.json.gz"


def run(name):
    assert fit.pins()==fit.LOCK.read_text()
    if path(name).exists():
        delivery.read(path(name))
        return
    if name=="fresh":
        from . import adaptive_drift52_report as report
        if not report.permits():
            raise ValueError("Fresh comparison not supported")
    result = evaluate(name,np.load(fit.WEIGHTS)["params"])
    delivery.store(path(name),result)


if __name__=="__main__":
    for key in sys.argv[1:]:
        run(key)
