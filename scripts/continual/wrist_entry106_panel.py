"""Responsive simulation. Carry and test simple map separately from the inherited memory."""
from dataclasses import replace
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import wrist_entry106_fit as fit
from . import edge_return_session as motor
from .wrist_entry106_fit import sensor,trial,play,previous,delivery,ROOT
from .field_session import Cue

ROLES=("carry","fixed_map","frozen","reverse","single")


class FirstRead(motor.Screen):
    def __init__(self):
        super().__init__()
        self.external=None

    def read(self,frames,blade,accepted,now):
        cue,fresh=super().read(frames,blade,accepted,now)
        if self.external is not None:
            if accepted!=self.external[0]:
                raise ValueError("no aligned side mark")
            self.cue=Cue(*self.external)
            return self.cue,True
        return cue,fresh


class EntryOptics(play.live.replay.Optics):
    def __init__(self,actor,transfer):
        super().__init__("paired")
        self.actor=actor
        self.entry=sensor.Entry(transfer)
        self.used=None

    def observe(self,obs):
        optical=super().observe(obs)
        self.actor.screen.external=None
        if self.actor.active or self.actor.ended:
            return optical
        new=self.entry.step(obs.frames,obs.blade,obs.time,optical.stamp)
        if new is not None and not optical.engage:
            self.actor.screen.external=new
            self.used=[obs.time,*new]
            return replace(optical,engage=True)
        return optical


class Skill:
    def __init__(self,key,prior,params):
        if key not in ROLES:
            raise ValueError(key)
        mode={"carry":"carry","fixed_map":"frozen","frozen":"frozen",
              "reverse":"reverse","single":"carry"}[key]
        self.key=key
        self.prior=prior
        self.transfer=sensor.Transfer(prior,mode)
        self.policy=previous.player("carry")
        self.params=params

    def save(self):
        return [self.policy.save(),self.transfer.save()]

    def start(self):
        if self.key=="single":
            self.transfer=sensor.Transfer(self.prior)
        actor=play.player(self.policy,self.params,np.zeros(3))
        actor.screen=FirstRead()
        actor.vision=EntryOptics(actor,self.transfer)
        return actor

    def finish(self,actor,reading):
        vision=actor.vision
        if self.key!="frozen":
            self.policy.update(reading)
        # Release the reference to the per-trial actor after taking the trace.
        vision.actor=None
        return dict(used=vision.used,samples=vision.entry.samples,after=self.save())


def play_arm(key,prior,params,p,k,view,model):
    skill=Skill(key,prior,params)
    with trial.exchange(model["delay"]):
        for j,x in enumerate(p):
            before=skill.save()
            actor=skill.start()
            row,reading=trial.play_one(x,k,view(j),np.zeros(3),model,actor)
            yield dict(row,before=before,**skill.finish(actor,reading))


def fileset():
    return {fit.REPORT,Path(__file__),Path(fit.__file__),Path(previous.__file__),
               Path(motor.__file__),Path(motor.base.__file__),Path(trial.__file__),
               Path(play.live.replay.__file__),Path(play.live.replay.release_optics.__file__)}


def inputs(files,h):
    path=previous.ROOT/f"height-{h}.json.gz"
    d=delivery.read(path)
    assert delivery.pins(map(Path,d["pins"]))==d["pins"]
    files.update(map(Path,d["pins"]))
    files.add(path)
    return d["groups"]


def run(h):
    if h not in previous.H:
        raise ValueError(h)
    start=process_time()
    files=fileset()
    prior=fit.prior(files)
    params=previous.previous.app.weights()[1]
    old=inputs(files,h)
    groups={key:[] for key in ROLES}
    for i in range(8):
        scenario=previous.source(i,h)
        for key in ROLES:
            for j,r in enumerate(play_arm(key,prior,params,*scenario)):
                groups[key].append(dict(r,i=i,j=j))
                if j==0 and key=="single":
                    assert groups["carry"][-8]["command"]==r["command"]
                if key=="frozen":
                    assert r["before"]==r["after"]
                base=old["frozen" if key=="frozen" else "carry"][8*i+j]
                if r["used"] is None and base["before"]==r["before"][0]:
                    assert base["command"]==r["command"]
        print(h,i,[(k,sum(r["active"] for r in rows),[sum(r["combined"]>=l for r in rows)
             for l in (1,2,3)]) for k,rows in groups.items()],round(process_time()-start,2),flush=True)
    delivery.store(ROOT/f"height-{h}.json.gz",dict(groups=groups,height=h,cpu=process_time()-start,
                            pins=delivery.pins(files)))


if __name__=="__main__":
    for h in sys.argv[1:]:
        run(int(h))
