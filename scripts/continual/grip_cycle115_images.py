"""Small responsive image challenge and out-of-pair controls, unchanged estimator."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import grip_cycle115_loaded as test, grip_cycle115_compare as marks
from .grip_cycle115_loaded import lab,public,response,audit,rig,delivery,ROOT

PLAN=ROOT/"IMAGES.md"
RENDER=ROOT/"mjpg-high.json.gz"
OUT=ROOT/"images.json"
ROOMS=(0,4)


def render(w,params):
    g={key:[] for key in public.ROLES}
    for i in ROOMS:
        p,k,_,model=lab.source.source(i,160)
        origin,view,v=audit.images.play.practice.prepare("mjpg-same",i)
        np.testing.assert_array_equal(p,lab.source.adjust(origin,160))
        np.testing.assert_array_equal(k,v)
        agents={key:lab.panel.Skill(w,key) for key in g}
        with public.trial.exchange(model["delay"]):
            for j,x in enumerate(p):
                for key,a in agents.items():
                    before,trace=a.save()
                    actor=a.session(params)
                    r,signal=public.trial.play_one(x,k,audit.images.queue.Latest(view(j)),
                                                  np.zeros(3),model,actor)
                    final=audit.images.finish(key,a,actor,signal)
                    g[key].append(dict(r,i=i,j=j,before=before,trace=trace,**final))
                print(i,j,g["carry"][-1]["combined"],g["fixed"][-1]["combined"],
                     round(process_time(),2),flush=True)
    return json.loads(json.dumps(g,allow_nan=False))


def main():
    import cv2
    cv2.setNumThreads(1)
    t=process_time()
    w=public.screen.load()[0]
    params=public.fast.base.app.weights()[1]
    # Share only the alternative simulation constructor with projected replay.
    def images(tool,w,params):
        assert tool=="desk_pitch"
        return render(w,params)
    if RENDER.exists():
        g=delivery.read(RENDER)["groups"]
    else:
        with patch.object(public,"run",images):
            g=test.responsive((0,0,1),w,params)
        delivery.store(RENDER,dict(groups=g,cpu=process_time()-t))
    files={PLAN,Path(__file__),Path(test.__file__),Path(marks.__file__),Path(marks.observer.__file__),
           Path(audit.images.__file__),Path(audit.images.queue.__file__),RENDER,ROOT/"marks.json"}
    reads=audit.redo(g,w,None,params,ROOMS)
    prior=[]
    for i in ROOMS:
        src=lab.panel.ROOT/f"mjpg-{i}.json.gz"
        files.add(src)
        prior.extend(delivery.read(src)["groups"]["carry"])
    results=audit.detail(g,dict(earlier=prior),reads)
    optics={}
    for key in ("high","rigid","mild","strong"):
        path=RENDER if key=="high" else ROOT/("public-"+key+".json.gz")
        files.add(path)
        optics[key]=[marks.compare([path],key,noise) for noise in (False,True)]
    with OUT.open("x") as f:
        json.dump(dict(scores=results,optics=optics,pins=delivery.pins(files),cpu=process_time()-t),
                  f,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
