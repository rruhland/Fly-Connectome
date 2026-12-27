"""CL1794. Use a recovered measurement only on a genuine detector blank in play."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from . import side_mass as reader, side_mix_score, side_mass_score, gap_cost_score as prior
from .side_mix_images import study,host_delivery,cpu,digest

ROOT = Path('artifacts/cl1794_side_play')
ROLES = ('moving','rest')
GATE = reader.ROOT/'results.json'


def inputs():
    return [*study.inputs(),Path(__file__),ROOT/'PROTOCOL.md',GATE,
            *[Path(m.__file__) for m in (reader,reader.side_mix,prior,side_mix_score,
                                        side_mass_score,host_delivery,study.old)]]


def offer(data,role):
    if data is None:
        return
    mark = data['mark']
    if reader.consistent(mark,data['radius'],data['area'] if role=='moving' else 1.):
        return [*mark['center'],float(np.sqrt(mark['area'])*data['radius'])]


@contextmanager
def images(play,role,ledger):
    layer = play.job.pair
    stream = layer.stream
    eye = reader.Reader()
    active = False
    now = None
    pending = {}

    class Sensor(host_delivery.Images):
        def read(self,*args,**kwargs):
            # A masked ordinary detection cannot become a recovery opportunity.
            for row,w in super().read(*args,**kwargs):
                t = row['stamp']
                assert now is not None and t<now
                assert t not in pending
                ordinary = row['ball']
                pending[t] = ordinary is not None
                if ordinary is None and active and now-t>=.009:
                    tick = perf_counter_ns()
                    data = eye.read(t,row['image'],None)
                    measured = offer(data,role)
                    elapsed = (perf_counter_ns()-tick)*1.e-6
                    ledger.append(dict(stamp=t,received=now,data=data,measured=measured,ms=elapsed))
                    if measured is not None:
                        row = dict(row,ball=measured)
                yield row,w

    @contextmanager
    def wrap(engine):
        nonlocal active,now
        with stream(engine) as step:
            class Receive(play.sim.play.Images):
                def read(self,stamp,*args,**kwargs):
                    nonlocal now
                    now = stamp
                    for row,w in super().read(stamp,*args,**kwargs):
                        t = row['stamp']
                        ordinary = pending.pop(t)
                        if ordinary and row['ball'] is not None:
                            tick = perf_counter_ns()
                            data = eye.read(t,row['image'],row['ball'])
                            ledger.append(dict(ordinary=True,stamp=t,received=now,n=len(eye.lessons),
                                              ms=(perf_counter_ns()-tick)*1.e-6))
                        yield row,w

            def observed(header,packet):
                nonlocal active
                out = step(header,packet)
                active = bool(out.get('choice'))
                return out
            with patch.object(play.sim.play,'Images',Receive):
                yield observed
        assert not pending
    with patch.object(host_delivery,'Images',Sensor),patch.object(layer,'stream',wrap):
        yield


@contextmanager
def config(role,mode):
    with patch.object(study,'ROOT',ROOT/role),patch.object(study.old,'ROOT',ROOT/role),study.config(mode):
        yield


def run(i,role):
    start = cpu()
    assert 0<=i<28 and role in ROLES
    assert json.loads(GATE.read_bytes())['data'][role]['advance']
    mode = 'prior' if i<24 else 'select'
    root = ROOT/role
    root.mkdir(exist_ok=True)
    file = root/f'{mode}-{i}.json.gz'
    cost = root/f'cost-{mode}-{i}.json'
    assert not file.exists() and not cost.exists()
    files = inputs()
    log,receipts,ledger = [],[],[]
    with config(role,mode),study.trial.condition(i,mode,receipts,log) as ctx,images(ctx.play,role,ledger):
        ctx.play.generate(study.trial.group(i))
    assert len(receipts)==len(log)==1 and ledger
    pins = study.old.src.pins(files+[file])
    buf = json.dumps(dict(cpu=cpu()-start,pins=pins,receipts=receipts,log=log,
                          ledger=ledger,role=role,i=i),allow_nan=False)
    with cost.open('x') as f:
        f.write(buf+'\n')
    print(role,i,sum(bool(x.get('measured')) for x in ledger),round(cpu()-start,2),flush=True)


if __name__=='__main__':
    role = sys.argv[1]
    for i in range(*map(int,sys.argv[2:])):
        if not (ROOT/role/f'cost-{"prior" if i<24 else "select"}-{i}.json').exists():
            run(i,role)
