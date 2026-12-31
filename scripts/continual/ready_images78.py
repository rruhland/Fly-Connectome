"""Render the same learned policy on paired raw simulated camera histories."""
from dataclasses import replace
import json
from pathlib import Path
from time import process_time
import sys

import numpy as np
from . import ready_stance73_panel as app, ready_stance73_score as audit
from .ready_stance73_panel import play,delivery

ROOT=Path("artifacts/cl2078_ready_images")
PLAN=ROOT/"PROTOCOL.md"
SETS={"desk":8,"shift":12}
ROLES=("carry","frozen","first","legacy")


def setup(mode,i):
    if mode=="desk":
        return play.practice.prepare("mjpg-same",i)
    if mode!="shift" or i not in range(12):
        raise ValueError("unknown room")
    rng=np.random.default_rng(207800+i)
    s=play.sample.dev.cameras
    u=rng.uniform
    draw=play.practice.bank.generate(207880+i,1,6,.94,True)
    p=draw.params[0].copy()
    p[:,119]+=u(-.04,.04)
    p[:,116]+=u(-.008,.008)
    p[:,117]+=u(-.014,.013)
    side=replace(s.SIDE,age_s=u(.034,.058),shutter_s=u(.018,.032),
                 jitter_s=u(.0002,.0014),process_s=.00481,drop_probability=u(0.,.023),
                 skip_probability=u(.04,.135),quality=int(rng.integers(78,93)))
    wrist=replace(s.WRIST,age_s=u(.032,.060),shutter_s=u(.017,.032),
                  jitter_s=u(.0002,.0014),drop_probability=u(0.,.05))
    rig=replace(s.optics.Rig(),table_f=u(545.,584.),wrist_f=u(228.,264.),
          table_at=(u(.47,.51),u(-.068,-.027),u(.140,.166)),
          wrist_aim=(u(-.035,.035),1.,u(.405,.53)))
    def view(j):
        seed=2078850+i*6+j
        pair=s.Cameras(seed,mode="mjpg",side=side,wrist=wrist,rig=rig)
        return play.sample.reviewed.IMAGES.Render(pair,seed,"drop")
    return p,view,draw.kernels[0]


def room(mode,i):
    data,params=app.weights()
    files=play.sources()|play.sample.sources()|{PLAN,Path(__file__),Path(app.__file__),
                     app.learned.OUT,Path(app.memory.__file__),Path(app.learned.__file__),
                     Path(play.sample.reviewed.IMAGES.__file__),Path(play.sample.dev.cameras.optics.__file__)}
    out=ROOT/f"{mode}-{i}.json.gz"
    if out.exists():
        saved=delivery.read(out)
        assert saved["i"]==i and saved["mode"]==mode
        return
    t=process_time()
    groups={k:[] for k in ROLES}
    controllers={k:app.start(data,k) for k in ROLES}
    p,view,kernel=setup(mode,i)
    count=0
    for j,v in enumerate(p):
        cache={}
        for k,(stage,controller) in controllers.items():
            setting=stage.propose()
            before=controller.save()
            initial=stage.save()
            key=tuple(setting),json.dumps(before,sort_keys=True)
            if key not in cache:
                row,observed=play.play(v,kernel,view(j),controller,params,setting)
                cache[key]=row,observed
                count+=1
            record,observed=cache[key]
            motion=play.deflection(record["log"],observed)
            controller.update(observed)
            stage.receive(motion,setting)
            groups[k].append(dict(record,i=i,j=j,before=before,after=controller.save(),
                        trace=initial,retained=stage.save(),measured_lateral=motion,
                        initial=play.initialization(setting).tolist(),applied=None,error=[]))
        assert groups["frozen"][-1]["command"]==groups["carry"][-1]["command"] or j>0
    record=dict(groups=groups,mode=mode,i=i,renders=count,cpu=process_time()-t,pins=delivery.pins(files))
    delivery.store(out,record)
    print(mode,i,count,{k:[sum(r["combined"]>=n for r in rows) for n in (1,2,3)]
               for k,rows in groups.items()},round(record["cpu"],1),flush=True)


def run(mode,start=0,step=1):
    import cv2
    cv2.setNumThreads(1)
    for i in range(start,SETS[mode],step):
        room(mode,i)


if __name__=="__main__":
    run(sys.argv[1],*map(int,sys.argv[2:]))
