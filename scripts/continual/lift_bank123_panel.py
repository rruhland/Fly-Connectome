"""Repeat CL2111 and CL2115 approaches under each physical feedback function."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from . import face_lesson96_panel as earlier, impact_memory121_panel as panel
from . import lift_bank123_lessons as lessons
from .lift_bank123_lessons import ROOT,train,memory,delivery,screen
from .impact_memory121_panel import app,play,audit,COURTS,control,extra

ROLES=("carry","reset","prior",*train.KINDS)
PAIRED=("carry","reset","prior","blend")
initial=panel.fileset
original=panel.screen


class Controller(earlier.Controller):
    """Pick once. Then accumulate evidence only from that movement."""
    def predict(self,obs):
        event=super().predict(obs)
        if event.reason in ("feedback interrupted","outside simulated practice"):
            self.broken=True
        return event

    def infer(self,ref,rate,q,dq,cue):
        if self.selection is None:
            c=memory.view(cue.height,cue.speed,cue.dt,self.when-cue.stamp,cue.lateral,cue.side_speed)
            self.recorder=memory.Exposure(c)
            self.encoding=self.context.info(c)
            k=self.fixed
            if k is None:
                k=memory.choose(self.forest,self.encoding)
            self.selection=k
            self.drive=earlier.motor.Skill(self.motors[k],"frozen").start()
        was=self.stamp
        action=super().infer(ref,rate,q,dq,cue)
        self.recorder.read(cue.height,cue.speed,self.y,cue.stamp,was!=self.stamp,q,dq,ref)
        return action


class Skill:
    def __init__(self,w,role):
        if role not in ROLES:
            raise ValueError(role)
        self.fixed=None if role in ("carry","reset") else ROLES.index(role)-2
        self.write=role=="carry"
        self.prior=play.live.prior.player("curve")
        self.memory=memory.Memory()
        self.motors,self.forest=w
        self.active=None

    def save(self):
        return self.prior.save(),self.memory.save()

    def session(self,params):
        if self.active is not None:
            raise RuntimeError("incomplete previous attempt")
        side,cues=play.live.coefficients("side")
        a=Controller(self.prior.weights(),side,self.prior.estimate().values(),cues=cues,empty=None)
        a.attach(params,0.)
        a.noise=a.y=0.
        a.drive=earlier.motor.Skill(self.motors[0],"frozen").start()
        a.context=self.memory
        a.stamp=a.selection=a.recorder=a.encoding=None
        a.broken=False
        a.stance=np.zeros(3)
        a.vision=app.Vision(True)
        a.fixed=self.fixed
        a.forest=self.forest
        a.motors=self.motors
        self.active=a
        return a

    def receive(self,reading):
        a=self.active
        if a is None:
            raise RuntimeError("no active attempt")
        if self.write and not a.broken and a.recorder is not None:
            self.memory.add(a.recorder.lesson())
        self.active=None


finish0=audit.images.finish


def finish(key,a,obj,reading):
    r=finish0(key,a,obj,reading)
    return dict(**r,selected=obj.selection,encoding=obj.encoding)


def weights(files):
    w,_=train.load(files)
    forest,_=lessons.load(files)
    return w,forest


def fileset():
    with patch.object(panel,"screen",original):
        files=initial()|{Path(__file__),Path(panel.__file__),Path(earlier.__file__),screen.PILOT}
    weights(files)
    return files


def setup(key,render):
    if key not in COURTS:
        raise ValueError(key)
    if render:
        return PAIRED,tuple(extra.ROOMS if key=="loaded" else audit.images.ROOMS)
    return ROLES,tuple(range(8))


def file(key,render):
    return ROOT/(key+("-mjpg" if render else "")+".json.gz")


def benefit(groups):
    def n(role,k):
        return sum(r["combined"]>=k for r in groups[role])
    def net(k):
        return n("carry",k)-max(n(r,k) for r in ("prior","blend"))
    return net(1)>=0 and max(net(2),net(3))>0


def run(key,render):
    import json
    q=json.loads(screen.PILOT.read_bytes())["results"]["all"]
    assert q["oracle"]["per_offer"][2]>q["by_role"]["old"]["count"][3]
    w=weights(set())
    class Loaded:
        @staticmethod
        def load():
            return w,0.
    with patch.multiple(panel,setup=setup,fileset=fileset,screen=Loaded,Skill=Skill,file=file,
                        benefit=benefit),patch.object(audit.images,"finish",finish):
        panel.run(key,render)


if __name__=="__main__":
    for key in sys.argv[1:]:
        run(key.removesuffix("-mjpg"),key.endswith("-mjpg"))
