"""Causal control in the responsive desk fixtures. Public motor memory only."""
from hashlib import sha256
from pathlib import Path
from time import process_time
import sys

import numpy as np
from . import reversal111_panel as app,reversal111_images as images
from . import predictive_hand116_screen as screen
from .predictive_hand116_screen import ROLES,ROOT,fast,delivery
from .reversal111_panel import trial,play,source

OUT=ROOT/"higher.json.gz"
BASE=app.ROOT/"height-160.json.gz"


class Skill(app.Skill):
    def __init__(self,w,key):
        v=fast.prior()
        super().__init__(v[106:154],"fixed")
        self.writes=fast.motor.Skill(np.zeros_like(w) if key=="prior" else w,
              "frozen" if key=="prior" else key,v[106:154],v[154:].reshape(3,15))

    def session(self,params):
        a=super().session(params)
        drive=self.writes.start()
        read=drive.read
        drive.read=lambda *args:read(*args,when=a.when)
        a.drive=drive
        return a

    def save(self):
        # Full weights and inverse covariance must replay, not only the count.
        book=self.writes.book
        return ([book.n,sha256(np.round(book.w,11).tobytes()).hexdigest()],
                sha256(np.round(book.p,13).tobytes()).hexdigest())


def fileset():
    return app.fileset()|screen.sources()|{Path(__file__),Path(images.__file__),BASE,
            Path(images.queue.__file__),Path(play.sample.reviewed.IMAGES.__file__),
            Path(play.sample.dev.cameras.optics.__file__)}


def run(render=False):
    t=process_time()
    if render:
        import cv2
        cv2.setNumThreads(1)
    path=ROOT/"render.json.gz" if render else OUT
    if path.exists():
        raise FileExistsError(path)
    w=screen.load()[0]
    roles=("carry","frozen","reset","prior") if render else ROLES
    rooms=images.ROOMS if render else range(8)
    groups={k:[] for k in roles}
    params=app.fast.base.app.weights()[1]
    files=fileset()
    base=delivery.read(BASE)["groups"]["fixed"]
    if render:
        files.add(OUT)
        rows=delivery.read(OUT)["groups"]
        assert benefit(rows)
    for i in rooms:
        p,k,view,cfg=source.source(i,160)
        if render:
            src=app.ROOT/f"mjpg-{i}.json.gz"
            files.add(src)
            base=delivery.read(src)["groups"]["fixed"]
            u,draw,v=play.practice.prepare("mjpg-same",i)
            np.testing.assert_array_equal(p,source.adjust(u,160))
            np.testing.assert_array_equal(k,v)
            view=lambda j:images.queue.Latest(draw(j))
        actors={key:Skill(w,key) for key in roles}
        with trial.exchange(cfg["delay"]):
            for j,x in enumerate(p):
                for key,a in actors.items():
                    before,trace=a.save()
                    actor=a.session(params)
                    r,reading=trial.play_one(x,k,view(j),np.zeros(3),cfg,actor)
                    final=images.finish(key,a,actor,reading)
                    r.update(i=i,j=j,before=before,trace=trace,**final)
                    if key!="carry":
                        assert r["start"]==groups["carry"][-1]["start"]
                    if key in ("prior","frozen"):
                        assert (before,trace)==a.save()
                    if key=="prior":
                        earlier=base[j if render else 8*i+j]
                        assert r["command"]==earlier["command"] and r["combined"]==earlier["combined"]
                    if not j and key=="reset":
                        assert r["command"]==groups["carry"][-1]["command"]
                    groups[key].append(r)
        print(render,i,[[sum(r["combined"]>=h for r in rows) for h in (1,2,3,4)]
                  for rows in groups.values()],round(process_time()-t,1),flush=True)
    delivery.store(path,dict(groups=groups,rooms=list(rooms),cpu=process_time()-t,
                     pins=delivery.pins(files)))


def benefit(rows):
    def delta(k):
        return sum(int(a["combined"]>=k)-int(b["combined"]>=k)
           for a,b in zip(rows["carry"],rows["prior"],strict=True))
    return delta(1)>=0 and delta(2)>0


if __name__=="__main__":
    run(dict(desk=False,render=True)[sys.argv[1]])
