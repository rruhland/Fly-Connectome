"""Trial on the same reconstructed setups as CL2107."""
from dataclasses import replace
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import rebound_practice107_panel as earlier,reversal111 as motion
from .rebound_practice107_panel import trial,play,screen,fast,delivery,feedback,source,H

ROOT=Path("artifacts/cl2111_reversal")
PLAN=ROOT/"PROTOCOL.md"
ROLES=(*earlier.ROLES,"plain")


class Vision(play.live.replay.Optics):
    def __init__(self,impulse):
        super().__init__("paired")
        self.detector=motion.Detector(impulse)
        self.screen=feedback.Screen()
        self.first=None

    def observe(self,obs):
        v=super().observe(obs)
        cue,fresh=self.screen.read(obs.frames,obs.blade,v.stamp,obs.time)
        if self.first is not None:
            return replace(v,engage=False)
        self.detector.push(obs.frames,obs.blade,obs.time)
        check=self.detector.read(cue) if fresh else None
        if check:
            self.first=[obs.time,cue.stamp,cue.height,cue.speed,cue.dt,*check]
        return replace(v,engage=bool(check))


class Skill(earlier.Skill):
    def __init__(self,w,key):
        super().__init__(w,"carry" if key=="plain" else key)
        self.impulse=key!="plain"

    def session(self,params):
        a=super().session(params)
        a.vision=Vision(self.impulse)
        return a


def fileset():
    return earlier.fileset()|{PLAN,Path(motion.__file__),Path(__file__)}


def run(h):
    if h not in H:
        raise ValueError("Unexpected height")
    t=process_time()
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
                    if key!="plain":
                        starts.append(actor.vision.first)
                    a.receive(reading)
                    after,retained=a.save()
                    r.update(i=i,j=j,before=before,trace=trace,after=after,retained=retained,
                            error=actor.drive.errors,turn=actor.vision.first)
                    if key=="fixed":
                        assert (before,trace)==(after,retained)
                    groups[key].append(r)
                assert all(v==starts[0] for v in starts)
        rows=groups["carry"]
        print(h,i,sum(r["active"] for r in rows),
           sum(r["active"] and len(r["hits"])>1 and r["start"]/30.<r["hits"][1][3] for r in rows),
           [[sum(r["combined"]>=l for r in rows) for l in (1,2,3)]
              for rows in groups.values()],round(process_time()-t,2),flush=True)
    delivery.store(ROOT/f"height-{h}.json.gz",dict(groups=groups,height=h,cpu=process_time()-t,
                                  pins=delivery.pins(files)))


if __name__=="__main__":
    for h in sys.argv[1:]:
        run(int(h))
