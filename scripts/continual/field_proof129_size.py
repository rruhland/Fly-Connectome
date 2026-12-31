"""Separate measurement stress. No change to a prior study or controller.

Apply the CL1954 optical size perturbation only on the evaluator side.
"""
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import field_proof129_score as score
from .field_proof129_score import ROOT, active, base, dependencies, pilot, reader, second, sim, verify
from .field_proof129_play import attempt, sight


class Enlarge:
    """A missing sample breaks the measurement. Positive closure only."""
    def __init__(self):
        self.last=None

    def radius(self, t, face, ball):
        old, self.last = self.last, None
        if not face or not ball:
            return None if ball is None else ball[2]
        gap=face[1]-ball[1]
        self.last=t,gap
        if old is None or not 0 < t-old[0] <= .085:
            return ball[2]
        return ball[2]+sim.images.cam.CLOSING*max(0.,old[1]-gap)*.031/(t-old[0])


def distorted(data):
    changed = []
    drift = Enlarge()
    for s,(face,ball,wrist) in zip(data["samples"],data["marks"],strict=True):
        r=drift.radius(s["stamp"],face,ball)
        changed.append([face,None if ball is None else [*ball[:2],r],wrist])
    return dict(data,marks=changed)


def fork(row, model, stream):
    before={k:tuple(v) if isinstance(v,list) else v for k,v in row["before"].items()}
    motor=sight.Actor(model,active.Curve(**before),"both")
    original=reader.parse(row["record"])
    new=reader.parse(distorted(row["record"]))
    for n,(old,step) in enumerate(zip(original.steps,new.steps,strict=True)):
        obs=active.public(step.observation)
        if not motor.active:
            motor.tracker.images = stream.images(n,active.public(old.observation))
        p=motor.predict(obs)
        r=step.receipt
        live=step.observation.active and r is not None
        reason=None
        if p.ended != (r is None):
            reason="expiry"
        elif p.enabled != live:
            reason="activation"
        elif r is not None and tuple(x+y for x,y in zip(obs.ref,p.change))!=r.issued:
            reason="target"
        elif motor.tracker.event != row["timings"][n][0]:
            # A change in the charged clock also ends the common prefix.
            reason="processing"
        if reason:
            return dict(reason=reason,read=n+1,at=obs.time+row["record"]["exchanges"][0]["sampled"])
        if r is not None:
            motor.accept(r)
    return None


def reissue(model):
    result=[]
    for i in range(4):
        rows=pilot.load(f"play-{i}")["groups"]["both"]
        for row in rows:
            result.append(fork(row,model,verify.Waiting(i,row["j"])))
        if i==0:
            peak=score.camera([dict(record=distorted(a["record"])) for a in rows])
    return dict(contrasts=result, peak=peak)


BASE_SETUP=second.setup


def render(*args):
    p, world, view = BASE_SETUP(*args)
    sample=view.take
    drift=Enlarge()
    def take(now,history):
        frames=[]
        for f in sample(now,history):
            r=drift.radius(f.stamp,f.face,f.ball)
            ball=None if r is None else (*f.ball[:2],r)
            frames.append(replace(f,ball=ball))
        return tuple(frames)
    view.take=take
    return p,world,view


def pins():
    return pilot.pins(*dependencies(),ROOT/"SIZE.md",Path(__file__),Path(score.__file__),
                      Path(verify.__file__),*(ROOT/f"play-{i}.json.gz" for i in range(4)))


def responsive(model,i):
    start=process_time()
    groups={k:[] for k in ("both","frozen")}
    for key,g in groups.items():
        memory=active.Curve()
        for j in range(8):
            before=memory
            row,memory=attempt(i,j,model,key,before)
            g.append(dict(row,i=i,j=j,before=asdict(before),after=asdict(memory)))
            print(j,key,row["start"],row["power"],round(process_time()-start,1),flush=True)
    pilot.store(f"size-{i}",dict(groups=groups,pins=pins(),cpu=process_time()-start))


def validate(model,i):
    data=pilot.load(f"size-{i}")
    assert score.canonical(data["pins"])==score.canonical(pins())
    groups=data["groups"]
    memory={k:active.Curve() for k in groups}
    dense={k:[] for k in groups}
    original=pilot.load(f"play-{i}")["groups"]
    for j in range(8):
        stream=verify.Waiting(i,j)
        for k,g in groups.items():
            r=g[j]
            memory[k]=verify.reissue(r,model,k,memory[k],stream)
            dense[k].append(verify.restore(stream.params,r))
    return dict(results={k:score.summarize(g) for k,g in groups.items()},
                altered={k:sum(a["dense_hash"]!=b["dense_hash"] for a,b in zip(g,original[k]))
                         for k,g in groups.items()},
                learning=score.prior.causal(groups["both"],groups["frozen"],dense["both"],dense["frozen"]),
                cpu=data["cpu"])


def main():
    import cv2
    cv2.setNumThreads(1)
    if not __debug__:
        raise ValueError("Assertions required")
    args=sys.argv[1:]
    model=base.settings()
    if args in (["0"],["2"]):
        with patch.object(second,"setup",render):
            responsive(model,int(args[0]))
        return
    start=process_time()
    result=reissue(model)
    with patch.object(second,"setup",render):
        result["active"]={i:validate(model,i) for i in (0,2)}
    encoded=(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    path=ROOT/"size.json"
    if args==["--record"]:
        with path.open("xb") as f:
            f.write(encoded)
    assert path.read_bytes()==encoded
    print("cpu",round(process_time()-start,2),flush=True)


if __name__=="__main__":
    main()
