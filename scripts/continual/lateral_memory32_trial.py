"""CL2032. Responsive independent histories on simulated paired-camera offers."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import lateral_memory32 as motor, small_wave_diagnose as archive
from . import small_wave_trial as baseline
from .small_wave_trial import live

ROOT = Path("artifacts/cl2032_drift_memory")
PILOT = ("prior","frozen","reverse",*motor.CANDIDATES)
GROUPS = ("lively","nonlinear","delayed","slow_nonlinear","weak","dissipative")
STEERING = lru_cache(maxsize=1)(baseline.steering)
c = archive.c


class Biased(motor.Session):
    def initial(self,obs):
        angle = super().initial(obs)
        if self.bias and angle.present:
            return replace(angle,tilt=angle.tilt+self.bias)
        return angle


def score(dense,row):
    """Require simultaneous local normal clearance and height before expiry."""
    span = dense[:row["end"]].reshape(-1,26)
    hits = np.flatnonzero(span[:,c.CLOSING]>0.)
    stop = next(iter(np.flatnonzero(span[:,c.LIVE]==0.)),len(span))
    both = []
    for j,i in enumerate(hits[1:],start=1):
        end = hits[j+1] if j+1<len(hits) else stop
        arc = span[i:end]
        rise = arc[:,c.BALL][:,-1]-span[i,c.BALL][-1]
        gap = np.sum((arc[:,c.BALL]-arc[:,c.FACE])*arc[:,c.NORMAL],axis=1)-.026
        peak = np.minimum(rise,gap).max(initial=0.)
        both.append(peak if span[i,c.LIFT]>.05 else 0.)
    values = np.asarray(both)
    result = dict(both=int(np.cumprod(values>=.045).sum()),both50=int(np.cumprod(values>=.050).sum()),
                  mm=(1000.*values).tolist())
    assert result["both"]<=row["power"] and result["both50"]<=row["strict"]
    return result


def trial(p,seed,scene,shifted,empty,weights,state,offset,bias):
    player = Biased(weights,STEERING(),state,offset,empty=empty)
    player.bias = bias
    player.vision = live.replay.Optics("paired")
    view = live.Camera(live.replay.view(seed,scene,shifted,"paired"),player)
    row,history,dense = live.s.run(p,player,view,details=True)
    trace = motor.Trace()
    for args in history:
        trace.observe(*args)
    reading = trace.reading()
    marks = trace.horizontal()
    change = motor.evidence(marks,reading)
    row.pop("decision_ms")
    row.update(state=state.tolist(),reading=live.records.bank.pack(reading),side=marks,signal=change,
               tilt=float(player.orientation.tilt) if player.orientation.present else None,
               late=bool(row["active"] and row["hits"] and row["start"]/30.>=row["hits"][0][3]),
               **score(dense[0],row))
    live.replay.verify(row)
    return row,reading


def roster(seed,count,offers,groups=GROUPS):
    spec = archive.last.pilot.settings(seed,count,offers,groups)
    spec.pop("error")
    return spec


def play(spec,modes,*,bias=False,choice="drift"):
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    games = {k:[] for k in modes}
    calls = 0
    for i,settings in enumerate(spec["params"]):
        actors = {k:live.prior.player("curve") for k in games}
        memories = {k:motor.Memory(motor.CANDIDATES[k if k in motor.CANDIDATES else choice]) for k in games}
        for key in games:
            games[key].append([])
        scene = int(spec["camera"][i])
        shifted = bool(spec["shifted"][i])
        error = (1.-2.*((i+i//len(GROUPS))%2))*np.deg2rad(1.5) if bias else 0.
        for j,offer in enumerate(np.asarray(settings)):
            seed = scene+j
            cache = {}
            empty = live.render.empty(offer,seed,scene,shifted)
            for k,actor in actors.items():
                memory = memories[k]
                w,state = actor.weights(),actor.estimate().values()
                offset = memory.adjustment(state)
                if k=="reverse":
                    offset *= -1.
                token = (tuple(offset),w.tobytes(),state.tobytes())
                if token not in cache:
                    cache[token] = trial(offer,seed,scene,shifted,empty,w,state,offset,error)
                    calls += 1
                row,record = cache[token]
                before = actor.save()
                incoming = memory.value
                count = memory.count
                if k!="frozen":
                    actor.update(record)
                if k not in ("prior","frozen") and (k!="once" or not count):
                    memory.update(row["signal"])
                games[k][-1].append(dict(row,before=before,after=actor.save(),count=count,
                                         memory=incoming,updated=memory.value,offset=offset.tolist()))
            if j==0:
                assert len(cache)==1
        if (i+1)%8==0 or i+1==len(spec["params"]):
            print(i+1,calls,round(process_time()-t0,1),flush=True)
    for k,v in games.items():
        rows = [r for h in v for r in h[1:]]
        def counts(key):
            t = np.array([r[key] for r in rows])
            return [t.sum().item(),*[int((t>=j).sum()) for j in (1,2,3,4)]]
        print(k,counts("power"),counts("both"),sum(r["signal"] is not None for r in rows),flush=True)
    return dict(cpu=process_time()-t0,calls=calls,games=games,bias=bias,choice=choice)


def pilot(name):
    f = ROOT/f"pilot-{name}.json.gz"
    if f.exists():
        raise FileExistsError(f)
    spec = roster(203210,24,4)
    archive.save(f,dict(roster=spec,**play(spec,PILOT,bias=name=="error")))


if __name__=="__main__":
    for key in sys.argv[1:]:
        if key not in ("level","error"):
            raise ValueError(key)
        pilot(key)
