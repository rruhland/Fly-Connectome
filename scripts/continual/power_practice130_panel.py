"""Responsive simulated desks. No hardware dependencies, no launcher changes."""
from contextlib import contextmanager
from functools import lru_cache
from inspect import getsource
from pathlib import Path
import sys
from textwrap import dedent
from time import process_time
from unittest.mock import patch

import numpy as np

from . import power_practice130_screen as screen, reversal111_score as audit
from . import field_session as feedback
from .power_practice130_screen import ROOT, train, fast, delivery, OLD
from .reversal111_score import app, images, trial, play

ROLES=screen.ROLES+("legacy",)
SELECT=("carry","reset","original","trained_middle","legacy")


@lru_cache(maxsize=3)
def isolated(profile):
    # Generate an isolated simulator variant, retaining public receipt checks
    # and every other condition, including the original 34-count excursion.
    if profile not in (OLD,fast.MIDDLE,fast.HIGH):
        raise ValueError("unknown simulated profile")
    source=dedent(getsource(feedback.Session.predict))
    text=fast.replace(source,"(abs(self.rate)>8)","(abs(self.rate)>sim_limit)")
    local={}
    exec(text,dict(vars(feedback),sim_limit=profile[0]),local)
    return local["predict"]


@contextmanager
def simulated(profile):
    predict=isolated(profile)
    with fast.scope(profile),patch.object(feedback.Session,"predict",predict):
        yield


def recipe(name,models,original):
    w,prior=models
    if name=="legacy":
        return original,"frozen",OLD
    return screen.choose(name,w,prior)


class Skill(app.Skill):
    def __init__(self,name,models,original):
        w,mode,self.profile=recipe(name,models,original)
        super().__init__(w,"fixed")
        self.filter=app.earlier.parent.motor.Skill(w,mode)


def materials(files):
    extra,original,_,params=images.materials()
    files.update(extra|{Path(feedback.__file__),Path(__file__),Path(screen.__file__),
                       screen.OUT,screen.TAPE})
    return train.load(files)[:2],original,params


def output(h,render=False):
    if h not in app.H or (h==0 and render):
        raise ValueError("wrong desk")
    return ROOT/("pixels.json.gz" if render else f"height-{h}.json.gz")


def run(h,render=False):
    start=process_time()
    dst=output(h,render)
    if dst.exists():
        raise FileExistsError(dst)
    files=set()
    models,original,params=materials(files)
    rooms=images.ROOMS if render else range(8)
    roles=SELECT if render else ROLES
    if render:
        import cv2
        cv2.setNumThreads(1)
    groups={name:[] for name in roles}
    for i in rooms:
        path=app.ROOT/(f"mjpg-{i}.json.gz" if render else f"height-{h}.json.gz")
        files.add(path)
        previous=[row for row in delivery.read(path)["groups"]["fixed"] if row["i"]==i]
        assert len(previous)==8
        p,k,view,model=app.source.source(i,h)
        if render:
            u,draw,v=play.practice.prepare("mjpg-same",i)
            np.testing.assert_array_equal(p,app.source.adjust(u,h))
            np.testing.assert_array_equal(k,v)
            view=lambda j:images.queue.Latest(draw(j))
        players={s:Skill(s,models,original) for s in roles}
        with trial.exchange(model["delay"]):
            for j,x in enumerate(p):
                for name,skill in players.items():
                    before,trace=skill.save()
                    actor=skill.session(params)
                    with simulated(skill.profile):
                        r,signal=trial.play_one(x,k,view(j),np.zeros(3),model,actor)
                    final=images.finish(name,skill,actor,signal)
                    r.update(i=i,j=j,before=before,trace=trace,**final)
                    if name=="legacy":
                        for key in ("command","hits","combined","coast"):
                            assert r[key]==previous[j][key]
                    if name in ("legacy","original","original_plus","frozen","reset"):
                        assert skill.save()==(before,trace)
                    assert r["start"]==previous[j]["start"]
                    groups[name].append(r)
                if not j:
                    assert groups["carry"][-1]["command"]==groups["reset"][-1]["command"]
        print(h,render,i,[[sum(r["combined"]>=n for r in rows) for n in (1,2,3,4)]
                   for rows in groups.values()],round(process_time()-start,2),flush=True)
    delivery.store(dst,dict(groups=groups,cpu=process_time()-start,pins=delivery.pins(files)))


if __name__=="__main__":
    for arg in sys.argv[1:]:
        run(160,True) if arg=="pixels" else run(int(arg))
