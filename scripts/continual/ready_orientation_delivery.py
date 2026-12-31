"""CL1994. Numeric callback and one-frame helper in the ordinary MJPG schedule."""
from time import process_time
from hashlib import sha256

import numpy as np

from . import ready_orientation as observer, ready_orientation_practice as source
from .ready_orientation_pilot import small

SEED = 199492


def check():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rng = np.random.default_rng(SEED)
    rows = []
    task = source.task
    for i,p in enumerate(task.d.draw(rng,12,60,"desk").params):
        seed,scene = map(int,rng.integers(6100000,6200000,2))
        for changed in (False,True):
            options = task.view(scene,changed,"proxy")
            for angle in (-4.,0.,4.):
                q = task.c.stationary(p,p[115:118],p[118:121],p[138:141],tilt=np.deg2rad(angle))
                a,b = options._streams
                eyes = task.cam.Cameras(seed,side=a.cfg,wrist=b.cfg,rig=a.rig,mode="mjpg")
                view = source.hand.Render(eyes,seed,"drop")
                frames = view.step(task.c.Court(q).start)
                fast = source.empty(q,seed,scene,changed)
                image = view.images.empty_side
                assert (fast.stamp,fast.processed)==(image.stamp,image.processed)
                np.testing.assert_array_equal(fast.bgr,image.bgr)
                diagnostic = observer.detect(image.bgr)
                begin = process_time()
                actual = observer.estimate(frames,view.blade,view.images)
                cpu = (process_time()-begin)*1000.
                assert observer.from_empty(fast,view.blade,0.)==actual
                assert not observer.estimate(frames,view.blade).present
                raw = observer.Reading(diagnostic.raw,.007,True) if diagnostic else observer.MISSING
                rows.append(dict(index=i,seed=seed,scene=scene,changed=changed,true=angle,
                                 raw=small(raw),estimated=small(actual),blade=view.blade,cpu_ms=cpu,
                                 digest=sha256(image.bgr).hexdigest()))
        print(i,round(process_time()-start,2),flush=True)
    source.save("delivery",dict(rows=rows,cpu=process_time()-start))


if __name__=="__main__":
    check()
