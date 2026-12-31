"""Paired updating and both frozen, plus descent. Independent image histories."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import reversal111_panel as app, wrist_entry106_panel as original
from . import ready_transfer85_queue as queue
from .reversal111_panel import ROOT,trial,play,source,screen,fast,delivery

ROOMS=(0,2,4,6)
ROLES=("carry","fixed","descent")
PLAN=ROOT/"IMAGES.md"


def materials():
    files=app.fileset()|original.fileset()|{Path(__file__),PLAN,Path(queue.__file__),
              Path(play.sample.reviewed.IMAGES.__file__),Path(play.sample.dev.cameras.optics.__file__)}
    w=screen.load()[0]
    prior=original.fit.prior(files)
    params=fast.base.app.weights()[1]
    return files,w,prior,params


def make(key,w,prior,params):
    if key=="descent":
        return original.Skill("carry",prior,params)
    return app.Skill(w,key)


def begin(key,a,params):
    return a.start() if key=="descent" else a.session(params)


def finish(key,a,actor,reading):
    if key=="descent":
        z=a.finish(actor,reading)
        return dict(after=z["after"][0],retained=z["after"][1],used=z["used"],samples=z["samples"])
    a.receive(reading)
    after,retained=a.save()
    return dict(after=after,retained=retained,error=actor.drive.errors,turn=actor.vision.first)


def room(i):
    import cv2
    cv2.setNumThreads(1)
    if i not in ROOMS:
        raise ValueError("room not registered")
    dst=ROOT/f"mjpg-{i}.json.gz"
    if dst.exists():
        raise FileExistsError(dst)
    t=process_time()
    groups={k:[] for k in ROLES}
    files,w,prior,params=materials()
    p,k,_,cfg=source.source(i,160)
    u,view,v=play.practice.prepare("mjpg-same",i)
    np.testing.assert_array_equal(p,source.adjust(u,160))
    np.testing.assert_array_equal(k,v)
    agents={key:make(key,w,prior,params) for key in ROLES}
    with trial.exchange(cfg["delay"]):
        for j,x in enumerate(p):
            for key,a in agents.items():
                before,trace=a.save()
                actor=begin(key,a,params)
                # Fresh camera and tracker for each physical trajectory.
                r,reading=trial.play_one(x,k,queue.Latest(view(j)),np.zeros(3),cfg,actor)
                final=finish(key,a,actor,reading)
                r.update(i=i,j=j,before=before,trace=trace,**final)
                if key=="fixed":
                    assert (before,trace)==a.save()
                groups[key].append(r)
            assert groups["carry"][-1]["start"]==groups["fixed"][-1]["start"]
            print(i,j,[[sum(r["combined"]>=l for r in rows) for l in (1,2,3)]
                   for rows in groups.values()],round(process_time()-t,1),flush=True)
    delivery.store(dst,dict(groups=groups,i=i,cpu=process_time()-t,pins=delivery.pins(files)))


if __name__=="__main__":
    for n in sys.argv[1:]:
        room(int(n))
