"""Arms on common desk offers. No policy has access to a physical contact."""
from dataclasses import replace
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import rebound_practice107_screen as screen,face_lesson96_panel as parent
from . import release_energy104 as source,field_session as feedback
from .rebound_practice107_screen import train,fast,ROOT,delivery
from .rebound_practice107_train import motion
from .release_energy104 import trial,play
H=(160,0)
ROLES=("carry","frozen","fixed","prior")


class Vision(play.live.replay.Optics):
    def __init__(self):
        super().__init__("paired")
        self.screen=feedback.Screen()
        self.turn=motion.Turn()
        self.first=None

    def observe(self,obs):
        v=super().observe(obs)
        cue,fresh=self.screen.read(obs.frames,obs.blade,v.stamp,obs.time)
        allow=bool(fresh and self.first is None and self.turn.read(
                       cue.stamp,cue.height,cue.speed,cue.dt))
        if allow:
            self.first=[obs.time,cue.stamp,cue.height,cue.speed,cue.dt]
        return replace(v,engage=allow)


class Skill(parent.Skill):
    def session(self,params):
        actor=super().session(params)
        actor.vision=Vision()
        return actor


def fileset():
    return train.sources()|{Path(__file__),Path(parent.__file__),Path(screen.__file__),
            Path(source.__file__),Path(feedback.__file__),Path(trial.__file__),
            Path(play.live.replay.__file__),Path(play.live.replay.release_optics.__file__),
            train.FIT,train.CHECK,screen.OUT,screen.TAPE}


def run(h):
    if h not in H:
        raise ValueError("Expected ordinary or higher drop")
    start=process_time()
    w=screen.load()[0]
    params=fast.base.app.weights()[1]
    groups={k:[] for k in ROLES}
    files=fileset()
    for i in range(8):
        agents={key:Skill(w,key) for key in ROLES}
        p,k,view,cfg=source.source(i,h)
        with trial.exchange(cfg["delay"]):
            for j,x in enumerate(p):
                starts=[]
                for key,a in agents.items():
                    before,trace=a.save()
                    actor=a.session(params)
                    r,reading=trial.play_one(x,k,view(j),np.zeros(3),cfg,actor)
                    starts.append(actor.vision.first)
                    a.receive(reading)
                    after,retained=a.save()
                    r.update(i=i,j=j,before=before,trace=trace,after=after,retained=retained,
                            error=actor.drive.errors,turn=actor.vision.first)
                    if key=="fixed":
                        assert (before,trace)==(after,retained)
                    groups[key].append(r)
                assert all(v==starts[0] for v in starts)
        print(h,i,sum(r["active"] for r in groups["carry"]),
              [[sum(r["combined"]>=l for r in rows) for l in (1,2,3)]
              for rows in groups.values()],round(process_time()-start,2),flush=True)
    delivery.store(ROOT/f"height-{h}.json.gz",dict(groups=groups,height=h,cpu=process_time()-start,
                                  pins=delivery.pins(files)))


if __name__=="__main__":
    for h in sys.argv[1:]:
        run(int(h))
