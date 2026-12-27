"""CL1804. Render development drops and replay the frozen CL1797 photo detector."""
from copy import deepcopy
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time,perf_counter_ns

import numpy as np

from . import new_desk as bench, side_mix, side_mass, side_response as learner
from . import camera_reuse as recall, side_realism as util

from .new_desk import ROOT,KINDS

LOCK = 'fc63617803cc47db57a64bf6c540734793cf1020029f0828ce646379403de885'


class Observer:
    def __init__(self):
        from . import desk_marks
        self.reader = learner.Learner()
        self.track = desk_marks.PersistentStreak()
        self.recover = desk_marks.small_recovery

    def state(self):
        x = self.reader
        if x.anchor.setup is None:
            return None
        return dict(w=x.weight.tolist(),count=x.n,bank=[list(v) for v in x.history.values()],
                    key=[*x.anchor.setup[0].tolist(),x.anchor.setup[1]])

    def inspect(self,stamp,image,save,ordinary):
        t0 = perf_counter_ns()
        tracker = self.track if ordinary else deepcopy(self.track)
        mark = tracker.locate(stamp,image)
        if mark is None:
            mark = self.recover(tracker,stamp,image)
        ms = (perf_counter_ns()-t0)*1.e-6
        prior = self.state()
        before = self.reader.anchor
        if save and prior is not None:
            f = side_mix.predict(before.history,stamp,prior['key'][3])
            prior['marks'] = [learner.locate(image,before.setup,f,p) if f is not None else None
                              for p in learner.POWERS.tolist()]
            prior['prediction'] = f.tolist() if f is not None else None
        # All proposals are sealed before this genuine reading can teach.
        if ordinary:
            data = self.reader.read(stamp,image,mark)
            if save and prior is not None and mark is None:
                d = data['online']
                assert prior['marks'][learner.POWERS.tolist().index(d['p'])]==d['mark']
                assert (recall.measure(prior,[],'reset')['center'] is not None)==util.accepts(d)
        return dict(ordinary=mark,ms=ms,context=prior,digest=sha256(image.tobytes()).hexdigest())


def record(seq,g,k):
    s = bench.install(seq,g)
    f = bench.release(seq,g,k)
    sensor = bench.Render(s,f)
    observer = Observer()
    frames = sensor.stamps()
    missing = len(frames)-3 if k in (0,2) else None
    earlier = []
    sightings = []
    for j,t in enumerate(frames):
        if j==missing:
            continue
        noise = sensor.noise(j)
        event = j>=len(frames)-2
        views = {}
        for kind in KINDS if event else ('genuine',):
            im,label = sensor.image(j,t,kind,noise)
            response = observer.inspect(t,im,event,kind=='genuine')
            assert label['t']==t
            views[kind] = dict(label=label,**response)
        if event:
            sightings.append(views)
        else:
            earlier.append(views['genuine'])
    return dict(setup=asdict(s),fall=asdict(f),seq=seq,g=g,k=k,missing=missing,
                stamps=frames,earlier=earlier,targets=sightings,post=observer.state())


def generate(seq):
    import cv2
    from . import desk_marks
    cv2.setNumThreads(1)
    start = process_time()
    plan = ROOT/'PROTOCOL.md'
    assert util.digest(plan)==LOCK
    assert 0<=seq<8 and bench.install(seq,0)==bench.install(seq,2)
    files = [Path(__file__),plan,*(Path(m.__file__) for m in (
        bench,bench.lens,desk_marks,side_mix,side_mass,learner,recall,util))]
    rows = []
    for g in range(3):
        for k in range(5):
            rows.append(record(seq,g,k))
        print(seq,g,round(process_time()-start,1),flush=True)
    payload = dict(rows=rows,cpu=process_time()-start,pins=util.pins(files))
    compressed = gzip.compress(json.dumps(payload,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    with (ROOT/f'panel-{seq}.json.gz').open('xb') as f:
        f.write(compressed)


if __name__=='__main__':
    for seq in range(*map(int,sys.argv[1:])):
        generate(seq)
