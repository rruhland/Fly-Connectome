"""Two models of the tool from CL2111 and CL2115. Every view re-created."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch

import numpy as np

from . import grip_cycle115_images as extra,impact_memory121_screen as screen
from .impact_memory121_screen import ROOT,ROLES,fast,delivery,variant,motor
from .grip_cycle115_images import test,audit,public,lab
from .reversal111_images import app,play,source,trial,queue

COURTS=("desk","loaded")
PAIRED=("carry","frozen","reset","earlier","prior")


def setup(key,render):
    if key not in COURTS:
        raise ValueError(key)
    if render:
        return PAIRED,tuple(extra.ROOMS if key=="loaded" else audit.images.ROOMS)
    return ROLES,tuple(range(8))


def fileset():
    sources=(app,audit.images,public,lab,extra,test,extra.response,extra.response.score,
             queue,play.sample.reviewed.IMAGES,play.sample.dev.cameras.optics)
    return screen.sources()|app.fileset()|{Path(__file__),*(Path(s.__file__) for s in sources)}


class Skill(app.Skill):
    def __init__(self,w,key):
        old=fast.prior()[106:]
        super().__init__(old,"fixed")
        weights,mode=variant(w,key)
        self.filter=motor.Skill(weights,mode,old)


def file(key,render):
    return ROOT/(key+("-mjpg" if render else "")+".json.gz")


def control(key,render,i):
    if key=="desk":
        return app.ROOT/(f"mjpg-{i}.json.gz" if render else "height-160.json.gz")
    return extra.RENDER if render else lab.ROOT/"loaded-001.json.gz"


def benefit(groups):
    def num(key,k):
        return sum(t["combined"]>=k for t in groups[key])
    def change(k):
        return num("carry",k)-max(num(base,k) for base in ("earlier","prior"))
    return change(1)>=0 and max(change(2),change(3))>0


def run(key,render=False):
    t=process_time()
    roles,rooms=setup(key,render)
    if render:
        import cv2
        cv2.setNumThreads(1)
    out=file(key,render)
    if out.exists():
        raise FileExistsError(out)
    w=screen.load()[0]
    params=public.fast.base.app.weights()[1]
    files=fileset()
    if render:
        files.add(file(key,False))
        assert benefit(delivery.read(file(key,False))["groups"])
    def series(tool,w,params):
        groups={k:[] for k in roles}
        for i in rooms:
            path=control(key,render,i)
            files.add(path)
            old=delivery.read(path)["groups"]["fixed"]
            earlier=[z for z in old if z["i"]==i]
            assert len(earlier)==8
            p,k,view,model=source.source(i,160)
            if render:
                u,draw,v=play.practice.prepare("mjpg-same",i)
                np.testing.assert_array_equal(p,source.adjust(u,160))
                np.testing.assert_array_equal(k,v)
                view=lambda j:queue.Latest(draw(j))
            players={h:Skill(w,h) for h in roles}
            with trial.exchange(model["delay"]):
                for j,x in enumerate(p):
                    for name,skill in players.items():
                        before,trace=skill.save()
                        obj=skill.session(params)
                        r,signal=trial.play_one(x,k,view(j),np.zeros(3),dict(model,tool=tool),obj)
                        final=audit.images.finish(name,skill,obj,signal)
                        r.update(i=i,j=j,before=before,trace=trace,**final)
                        if name=="prior":
                            assert r["command"]==earlier[j]["command"]
                            assert r["combined"]==earlier[j]["combined"]
                        if name in ("prior","frozen","reset"):
                            assert skill.save()==(before,trace)
                        groups[name].append(r)
                    assert all(g[-1]["start"]==earlier[j]["start"] for g in groups.values())
                    if not j:
                        assert groups["carry"][-1]["command"]==groups["reset"][-1]["command"]
            print(key,render,i,[[sum(r["combined"]>=n for r in rows) for n in (1,2,3,4)]
                   for rows in groups.values()],round(process_time()-t,2),flush=True)
        return groups
    if key=="loaded":
        with patch.object(public,"run",series):
            groups=test.responsive((0,0,1),w,params)
    else:
        groups=series("desk_pitch",w,params)
    delivery.store(out,dict(groups=groups,cpu=process_time()-t,pins=delivery.pins(files)))
    print(key,"advance",benefit(groups),flush=True)


if __name__=="__main__":
    for key in sys.argv[1:]:
        run(key.removesuffix("-mjpg"),key.endswith("-mjpg"))
