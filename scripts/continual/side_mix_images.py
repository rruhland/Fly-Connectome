"""CL1792. Rerender the original simulation and measure new side images passively."""
from contextlib import contextmanager
from dataclasses import replace
import inspect as closure
import gzip
from hashlib import sha256
import json
from pathlib import Path
from resource import RUSAGE_CHILDREN,getrusage
import sys
from time import process_time,perf_counter_ns
from unittest.mock import patch

import numpy as np

from . import side_mix as detector, travel_play as study, host_delivery, desk_cameras

ROOT = Path('artifacts/cl1792_side_mix')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '8d9f5ccb482f0f06269c0a825f9a26cff19d46b873273d498e9dee250d657e8d'
ROLES = ('learn','color','flat')
KINDS = ('genuine','empty','still','left','right')


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def cpu():
    child = getrusage(RUSAGE_CHILDREN)
    return process_time()+child.ru_utime+child.ru_stime


def substitute(sample,mode,center):
    def at(t):
        f = sample(t)
        ball = f.ball
        if mode=='empty':
            ball = None
        elif mode=='still':
            ball = center
        elif mode in ('left','right'):
            ball = None if ball is None else ball+np.array([-.040 if mode=='left' else .040,0.,0.])
        else:
            raise ValueError(mode)
        return replace(f,ball=ball)
    return at


def score(image,setup,forecast):
    answers = {}
    for role in ROLES:
        start = perf_counter_ns()
        mark = None if forecast is None else detector.locate(image,setup,forecast,role)
        answers[role] = dict(mark=mark,ms=(perf_counter_ns()-start)*1.e-6)
    return dict(answers=answers,hash=sha256(image.tobytes()).hexdigest())


@contextmanager
def capture(detections,records):
    window = [d for d in detections if d['gate']['stamp']>=.2][:3]
    targets = {d['gate']['stamp'] for d in window}
    assert len(targets)==3

    class Observer(host_delivery.Images):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            stream = self.streams[0]
            render = stream.image
            views = []
            marks = {d['gate']['stamp']:d['ball'] for d in detections}

            def inspect(stamp,sample):
                im = render(stamp,sample)
                if stamp in marks and marks[stamp] and len(views)<5:
                    assert stamp<min(targets)
                    views.append((im,marks[stamp]))
                if stamp not in targets:
                    return im
                assert len(views)==5
                if not hasattr(self,'prepared'):
                    self.prepared = detector.calibration(views)
                setup = self.prepared
                previous = [(t,v) for t,v in marks.items() if t<stamp and v]
                forecast = detector.predict(previous,stamp,setup[1])
                evidence = dict(genuine=score(im,setup,forecast))
                # Reuse the realized cadence offset and the calibrated rotation,
                # without drawing again or adding camera receipts.
                import cv2
                receipt = closure.getclosurevars(render).nonlocals['receipt'][-1]
                assert receipt[0]==stamp
                actual = stamp+receipt[1]
                plain = type(stream).image
                angle = closure.getclosurevars(plain).nonlocals['records'][0]['angle']
                assert np.array_equal(im,plain(stream,actual,sample))
                times = stream.sensor.exposure(actual)
                np.testing.assert_allclose([min(times),max(times)],receipt[2:],atol=1.e-10)
                centers = [sample(t).ball for t in times]
                mid = sample(float(np.mean(times))).ball
                for k in KINDS[1:]:
                    other = plain(stream,actual,substitute(sample,k,mid))
                    evidence[k] = score(other,setup,forecast)
                truth = None if any(z is None for z in centers) else np.mean(
                    stream.rig.table().project(np.asarray(centers)),axis=0).tolist()
                if truth is not None and angle:
                    h,w = im.shape[:2]
                    transform = cv2.getRotationMatrix2D(((w-1)*.5,(h-1)*.5),angle,1.)
                    truth = (transform@np.r_[truth,1.]).tolist()
                records[stamp] = dict(stamp=stamp,ball=marks[stamp],truth=truth,
                    forecast=None if forecast is None else forecast.tolist(),radius=setup[1],
                    color=setup[0].tolist(),earlier=previous[-2:],evidence=evidence)
                return im
            stream.image = inspect

    with patch.object(host_delivery,'Images',Observer):
        yield
    assert records.keys()==targets


def run(i):
    start = cpu()
    assert digest(PLAN)==LOCK and 0<=i<28
    mode = 'prior' if i<24 else 'select'
    cost = study.ROOT/f'cost-{mode}-{i}.json'
    source = study.ROOT/f'{mode}-{i}.json.gz'
    path = ROOT/f'replay-{i}.json'
    assert not path.exists()
    info = json.loads(cost.read_bytes())
    assert all(digest(k)==v for k,v in info['pins'].items())
    original, = json.loads(gzip.decompress(source.read_bytes()))
    receipts,log,rows,records = [],[],[],{}
    def verify(dst,data):
        assert dst==source
        rows.extend(json.loads(json.dumps(data,allow_nan=False)))
    with (study.config(mode),study.trial.condition(i,mode,receipts,log) as ctx,
          capture(original['detections'],records),patch.object(ctx.play.sim.play,'save',verify)):
        ctx.play.generate(study.trial.group(i))
    assert rows==[original]
    assert log and json.loads(json.dumps(log))==info['log']
    assert json.loads(json.dumps(receipts))==info['receipts']
    for evidence,s in zip(records.values(),log[0],strict=True):
        assert evidence['stamp']==s['stamp']
        evidence.update(raw=s['mark'],removed=s['remove'])
    files = [cost,source,PLAN,Path(__file__),Path(detector.__file__),Path(host_delivery.__file__),
             Path(desk_cameras.__file__),Path(study.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    buf = json.dumps(dict(i=i,seed=original['seed'],records=list(records.values()),
                          cpu=cpu()-start,pins=pins),allow_nan=False)
    with path.open('x') as out:
        out.write(buf+'\n')
    print(i,round(cpu()-start,1),flush=True)


if __name__=='__main__':
    for i in range(*map(int,sys.argv[1:])):
        if not (ROOT/f'replay-{i}.json').exists():
            run(i)
