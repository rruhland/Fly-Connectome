"""Explain the moving support failures. Stop before the first proposed issue.

This extra public prefix witness was added after observing the MJPG controls.
No new tuning or score. The interrupted prefix is deliberately not a v3 file.
"""
import argparse
from dataclasses import asdict
import gzip
import json

import numpy as np

from .ready_clock92_panel import ROOT,sim,settings,source,active


def witness(params,camera,j,model,stop,free):
    world = sim.physics.Field(params)
    view = sim.Rolling(camera,world.start,batch=False,scene="carry")
    cadence = sim.Cadence("ready",j)
    actor = active.Actor(model,active.Curve())
    ref = tuple(params[:5].tolist())
    stream = []
    first = None
    free_steps = active.reader.parse(free).steps
    while cadence.now<=stop:
        t = cadence.now
        encoder,history = world.read(max(0.,t))
        q = tuple((params[:5]+np.r_[0.,np.rint(encoder),0.]*sim.TICK).tolist())
        frames = view.take(t,history)
        obs = active.reader.Observation(t-cadence.first,None,q,ref,None,None,view.blade,
                        sim.shift(frames,cadence.first),False,False,True)
        index = len(stream)
        if first is None and active.public(free_steps[index].observation)!=obs:
            first = index+1
        p = actor.predict(obs)
        if p.enabled:
            assert t==stop
            stream.append(dict(observation=asdict(obs),receipt=None))
            break
        assert not any(p.change)
        ack = t+.0004+.0001+.00004+.0001
        r = active.reader.Receipt(ref,ack-cadence.first,False,False,False,False,True)
        actor.accept(r)
        stream.append(dict(observation=asdict(obs),receipt=asdict(r)))
        cadence.next(frames,False)
    assert stream[-1]["receipt"] is None
    return dict(reads=stream,first_different_read=first,until=t,free_start=free["active"])


def run():
    d = json.load(gzip.open(ROOT/"mjpg-0.json.gz"))
    p,camera,_ = source.play.practice.prepare("mjpg-same",0)
    model = settings()
    rows = []
    for j,item in enumerate(d["scenes"]["carry"]):
        if item["blocked"]:
            rows.append(witness(p[j],camera(j),j,model,item["until"],d["groups"]["ready"][j]["record"]))
        else:
            rows.append(None)
    return rows


def main():
    import cv2
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Require assertions")
    path = ROOT/"supported.json.gz"
    rows = run()
    data = json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(gzip.compress(data,mtime=0))
    assert gzip.decompress(path.read_bytes())==data
    print([x and [x["first_different_read"],len(x["reads"]),x["until"],x["free_start"]] for x in rows])


if __name__=="__main__":
    main()
