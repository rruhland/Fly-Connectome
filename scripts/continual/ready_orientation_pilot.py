"""CL1994. Development screening for unknown side roll and wrist pitch."""
from dataclasses import asdict,replace
from time import process_time

import numpy as np

from . import ready_orientation_scene as sim, ready_orientation_gravity as obs
from . import ready_orientation_pairs as delta, ready_orientation_practice as practice


def small(reading):
    return dict(angle=np.rad2deg(reading.tilt),seen=reading.present,sigma=np.rad2deg(reading.sigma))


def pilot(n=18):
    rows = []
    rng = np.random.default_rng(199419)
    for i in range(n):
        seed = int(rng.integers(100000,700000))
        scene = sim.draw(seed,i+110,wide=True)
        for style,slant in (("panels",0.),("texture",0.),("plain",0.),("panels",.074)):
            prev = None
            for angle in (-2.,3.):
                imgs = sim.render(scene,np.deg2rad(angle),style,slant)
                a,u,left = obs.inspect(imgs[0])
                b,w,right = obs.inspect(imgs[1])
                pair = obs.pair(left,right)
                row = dict(index=i,style=style,slant=slant,angle=angle,
                           side=small(left),wrist=small(right),pair=small(pair),
                           raw=np.rad2deg(obs.bearing(a)) if a else None)
                if prev:
                    row["grip"] = small(delta.wrist_change(prev[2],b))
                    plain,flow = delta.side_changes(prev[0],imgs[0],prev[1],a)
                    row.update(plain=small(plain),flow=small(flow))
                prev = imgs[0],a,b
                rows.append(row)
    return rows


def run():
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    rows = pilot()
    for key,slant in (("panels",0.),("texture",0.),("plain",0.),("panels",.074)):
        print(key,slant)
        for mode in ("side","wrist","pair","grip","plain","flow"):
            error = [r[mode]["angle"]-(r["angle"] if mode in ("side","wrist","pair") else 5.)
                     for r in rows if r["style"]==key and r["slant"]==slant
                     and mode in r and r[mode]["seen"]]
            print(mode,len(error),np.round(np.percentile(abs(np.array(error)),[50,95,100]),2)
                  if error else None,flush=True)
    practice.save("pilot",dict(rows=rows,cpu=process_time()-t0))


if __name__=="__main__":
    run()
