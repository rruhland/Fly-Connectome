"""Run both acquired joint feedback functions inside a common receipt protocol."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import return_cycle65_screen as practice, desk_lessons60_panel as older
from .return_cycle65_screen import control,ROOT,bank
from .desk_lessons60_panel import sample,delivery,live

TRANSFER=ROOT/"TRANSFER.md"
ROLES=(*practice.MODES,"older")


class Session(live.active.base.Session):
    def __init__(self,skill):
        super().__init__(np.zeros(36))
        self.screen=live.active.Screen()
        self.drive=skill.start()
        self.vision=live.replay.Optics("paired")

    def infer(self,ref,rate,q,dq,cue):
        issued=self.drive.read(ref.tolist(),rate.tolist(),q.tolist(),dq.tolist(),
                               cue.height,cue.speed,cue.lateral,self.screen.speed,self.screen.fresh)
        return np.asarray(issued)


def model(name,weights):
    if name=="older":
        return live.prior.player("curve")
    key,k=practice.role(name)
    return control.Skill(weights[key],k)


def prepare(scope,i):
    if scope=="shift":
        rng=np.random.default_rng(2065811+i)
        draw=bank.generate(2065811+i,1,6,1.,True)
        # Use the same delay within each new installation, independent of object or motor.
        side=sample.replace(sample.dev.cameras.SIDE,age_s=rng.uniform(.027,.060),process_s=.00481)
        def camera(j):
            return sample.dev.cameras.Cameras(2065900+i*6+j,mode="proxy",side=side)
        return draw.params[0],camera,draw.kernels[0]
    return older.prepare(i,scope)


def issue(name,a,params):
    return sample.agent(a,params) if name=="older" else Session(a)


def finish(name,a,estimate):
    if name=="older":
        a.update(estimate)


def run(scope):
    t=process_time()
    weights=practice.read()
    params=np.load(bank.prior.previous.MOTOR)["params"]
    output=ROOT/(scope+".json.gz")
    if output.exists():
        raise FileExistsError(output)
    files={Path(__file__),Path(older.__file__),Path(control.__file__),TRANSFER,ROOT/"screen.json",
           *practice.FIT.values(),*bank.prior.sources(),Path(live.active.base.__file__),
           Path(live.active.__file__),Path(live.replay.__file__),Path(bank.__file__),
           Path(practice.__file__),Path(bank.dynamics.__file__)}
    rooms=24 if scope=="shift" else 8
    sets={k:[] for k in ROLES}
    total=0
    for i in range(rooms):
        actors={k:model(k,weights) for k in ROLES}
        p,camera,kernel=prepare(scope,i)
        for j,r in enumerate(p):
            for k,actor in actors.items():
                a=issue(k,actor,params)
                before=actor.save()
                row,estimate=sample.play(r,kernel,camera(j),a)
                finish(k,actor,estimate)
                error=a.drive.error if k!="older" else []
                row.update(i=i,j=j,applied=None,before=before,after=actor.save(),error=error)
                sets[k].append(row)
                total+=len(row["log"])
            assert len({v[-1]["start"] for v in sets.values()})==1
            if j==0:
                assert sets["carry"][-1]["command"]==sets["reset"][-1]["command"]
        print(scope,i,{k:[sum(r["combined"]>=v for r in rows) for v in (1,2,3)]
                      for k,rows in sets.items()},round(process_time()-t,1),flush=True)
    delivery.store(output,dict(groups=sets,rooms=rooms,ticks=total,pins=delivery.pins(files),
                               cpu=process_time()-t))


if __name__=="__main__":
    import cv2
    cv2.setNumThreads(1)
    run(sys.argv[1])
