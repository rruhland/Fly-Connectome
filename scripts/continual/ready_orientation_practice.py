"""CL1994. Public estimate accuracy on ordinary simulated cameras for training."""
from pathlib import Path
from time import process_time
import gzip
import json

import numpy as np

from . import field_session_score as task, release_optics_images as hand, ready_orientation as vision

ROOT = Path("artifacts/cl1994_ready_orientation")


def save(label, data):
    with (ROOT/(label+".json.gz")).open("xb") as out:
        blob = json.dumps(data,allow_nan=False,separators=(",",":"),default=lambda v:v.tolist())
        out.write(gzip.compress(blob.encode(),mtime=0))


def load(label):
    return json.loads(gzip.decompress((ROOT/(label+".json.gz")).read_bytes()))


def summarize(rows):
    output = {}
    for k in ("zero","raw","tilt"):
        errors = [np.rad2deg((r[k] or 0.)-r["true"]) for r in rows]
        output[k] = dict(mae=np.mean(np.abs(errors)), rms=np.sqrt(np.mean(np.square(errors))),
                         q=np.percentile(errors,[0.,5.,50.,95.,100.]).tolist())
    return dict(n=len(rows), present=sum(r["present"] for r in rows), **output)


def empty(p, seed, scene, changed):
    """Simulator only. One CL1965 empty side exposure for a CL1958 installation."""
    pair = task.view(scene,changed,"proxy")
    template = pair._streams[0]
    # Make just the side stream, matching field_cameras.Cameras(seed,"mjpg").
    sensor = task.cam._Stream(template.cfg,False,template.rig,"mjpg",6*int(seed))
    initial = task.cam.geometry(task.c.Court(p).start[0])
    # _Exposure paints neither hand nor ball on its Ready capture.
    return hand._Exposure(sensor.full, sensor.cfg, None, initial).ready


def offer(p,seed,tilt,changed):
    params = task.c.stationary(p,p[115:118],p[118:121],p[138:141],tilt=tilt)
    view = hand.Render(task.view(seed,changed,"mjpg"),seed+10000,"drop")
    frames = view.step(task.c.Court(params).start)
    mark = vision.detect(view.images.empty_side.bgr)
    obs = vision.estimate(frames,view.blade,view.images)
    return dict(true=tilt,zero=0.,present=obs.present,tilt=obs.tilt,seed=seed,changed=changed,
                raw=mark.raw if mark else None,blade=view.blade,
                geometry=dict(xyz=mark.normal,center=mark.center,radius=mark.radius) if mark else None)


def run():
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    rng = np.random.default_rng(199410)
    n = 160
    params = task.d.draw(rng,n,60,"desk").params
    seeds = rng.choice(3000000,n,replace=False)+50000000
    rows = []
    for i,p in enumerate(params):
        rows.append(offer(p,int(seeds[i]),float(np.deg2rad(rng.uniform(-6.,6.))), i%2==1))
        if len(rows)%40==0:
            print(len(rows),summarize(rows)["tilt"],round(process_time()-t0,2),flush=True)
    summary = {k:summarize([r for r in rows if r["changed"]==v]) for k,v in
               (("fixed",False),("shifted",True))}
    summary["all"] = summarize(rows)
    save("practice",dict(rows=rows,summary=summary,cpu=process_time()-t0))


if __name__=="__main__":
    run()
