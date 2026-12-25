"""CL1011. Reissue a single query with one label replaced, keeping the actual body."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import camera_carry as source
from .camera_carry import play,sim,job,trial

ROOT = Path('artifacts/cl1011_recalled_lesson')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def queries(g):
    rows = [r for r in sim.play.read(source.path(g)) if r['role']=='nearest']
    for j,(r,item) in enumerate(zip(rows,source.offers(g),strict=True)):
        if r['level'] is not None and r['cue']['method']=='flight':
            yield rows[:j],r,item


def instead(history,r):
    i = r['cue']['source']
    a = history[i]
    x = r['x']['wrist']
    model = json.loads(play.pivot.SOURCE.read_text())['model']
    return a['estimate']+float(np.subtract(x,a['x']['wrist'])@model['slope'])


def chain(r):
    return r['warm']+r['idle']+r['prefix']['prep']+r['trace']


@contextmanager
def branch(engine,g,item,history,r,estimate):
    # The actuator depends on the past commands. The optical and mechanical
    # renderer also needs the earlier frame timing at each handoff.
    marker = object()
    transfer = play.transfer
    steps = []
    old = [t for a in history for t in chain(a)]
    def restore(header,sample):
        if header and header.get('pause'):
            out = engine(dict(header,commands=[t['issued'] for t in old]),sample)
            for a,b in zip(out['warm'],old,strict=True):
                assert a['issued']==b['issued'] and a['measured']==b['measured']
                steps.append(a['steps'])
            return dict(warm=[],idle=out['idle'])
        return engine(header,sample)
    def restore_frames(previous,w,at):
        if previous is not marker:
            return transfer(previous,w,at)
        tape = iter(steps)
        w.times[0] = (-55-len(history[0]['warm']))/30.
        for a in history:
            first = -55-len(a['warm'])
            for t in range(first,60):
                w.advance(t,next(tape))
            assert w.times[-1]==2.
            transfer(w,w,at)
        assert next(tape,None) is None
    class Alternative:
        @staticmethod
        def read(x):
            assert x==r['x']['wrist']
            return dict(estimate=estimate)
    with patch.object(play,'transfer',restore_frames):
        with source.ORIGINAL(restore,g,item,marker,Alternative()) as out:
            init,_,_ = out
            assert init['idle']==r['idle'] and not init['warm']
            assert init['prefix']['prep'][0]['measured']==r['prefix']['prep'][0]['measured']
            yield out


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    begin = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    with (play.previous.source.parent.guard(),job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(play.SCRIPT) as engine):
        for history,r,item in queries(g):
            key,level,angle,j = item[0]
            estimate = instead(history,r)
            with branch(engine,g,item,history,r,estimate) as (initial,policy,worlds),job.pair.stream(policy) as act:
                out = sim.motor.offer(key,'removed',body,lambda header,obs:act(None,obs))
                assert len(worlds)==1
            rows.append(dict(out,**initial,level=level,angle=angle,offer=j,estimate=estimate))
            print(g,key['seed'],len(out['contacts']),out['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-begin)


if __name__=='__main__':
    generate(int(sys.argv[1]))
