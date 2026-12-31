"""CL2037. Matched pixels during a held or released ball. No motor, no device."""
from pathlib import Path
from time import process_time
from dataclasses import asdict
import numpy as np

from . import desk_transfer37 as experiment, release_optics_score as review
from .desk_transfer37 import delivery, IMAGES, ROOT

PATH=ROOT/"support.json.gz"
CASES=("drop","oblique",*IMAGES.NEGATIVES)


def observe(i,p,law,case):
    eye=experiment.sensor(i,0,"mjpg",case)
    tracker=review.optics.Observer()
    arm=delivery.sim.Court(p,law)
    data=arm.start
    hashes=[]
    readings=[]
    for _ in range(review.READS):
        batch=eye.step(data)
        now=float(data[-1,0])
        sight=tracker.read(now,eye.blade,batch,eye.images)
        hashes.append(review._digest(eye.images))
        readings.append(dict(time=now,frames=[asdict(f) for f in batch],
                             blade=eye.blade,**review._history(sight)))
        data=arm.step(np.zeros((1,5)),dense=True)[0]
    first={k:next((j for j,r in enumerate(readings) if r[k]),None) for k in review.GATES}
    return dict(rows=readings,hashes=hashes,first=first)


def inspect(i):
    _,_,params,law=experiment.body(i)
    results={case:observe(i,params[0],law,case) for case in CASES}
    a,b=results["drop"],results["line"]
    different=next((t for t,(x,y) in enumerate(zip(a["hashes"],b["hashes"],strict=True))
                    if x!=y),review.READS)
    assert different>=4
    assert a["rows"][:different]==b["rows"][:different]
    return dict(results=results,different=different)


def main():
    import cv2
    cv2.setNumThreads(1)
    files=experiment.sources()|{Path(__file__),Path(review.__file__),ROOT/"SUPPORT.md"}
    start=process_time()
    rows=[]
    for i in range(experiment.N):
        rows.append(inspect(i))
        print(i,rows[-1]["different"],rows[-1]["results"]["drop"]["first"],
              round(process_time()-start,2),flush=True)
    delivery.store(PATH,dict(rows=rows,pins=delivery.pins(files),cpu=process_time()-start))


if __name__=="__main__":
    main()
