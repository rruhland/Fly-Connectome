"""CL997. An optical correction from an earlier failure on the same moving arm."""
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import failure_repeat as source
from .cross_view import sim,job,trial,view,throw,PRIOR,motor

ROOT = Path('artifacts/cl997_continuous_ready')
SCRIPT = 'continuous_ready'
ROLES = ('learn','keep','level')
ready = job.run.base.panel.study.ready


def cases(g):
    rows = {r['offer']:r for r in sim.play.read(source.path(g)) if r['role']=='filter'}
    held = False
    for (key,level,angle,j),place,wrist,offset in source.offers(g):
        if j not in (2,4,6,8):
            continue
        r = rows[j]
        assert r['seed']==key['seed']
        if not r['trace'][-1]['stopped']:
            assert r['end'] is None
            continue
        assert r['end'] and r['trace'][-1]['i']==59 and r['angle']==angle
        yield r,dict(key,seed=99700+4*g+j//2),(.83 if level==.74 else .74),place,wrist,offset
        if not held:
            yield r,dict(key,seed=99717+g),None,place,wrist,offset
            held = True


def estimates(r,slope):
    label = throw.learn(r['detections'],slope)['adjusted']
    keep = r['estimate']
    value = keep if label is None else label-sum(r['prefix']['origin'])
    return dict(learn=value,keep=keep,level=0.)


def start(engine,g,r,key,estimate):
    history = r['prefix']['prep']+r['trace']
    receipts = [t['issued'] for t in history]
    def send(header,sample):
        return engine(dict(header,receipts=receipts) if header is not None else None,sample)
    policy = motor.policy(send,g,'retain')
    prefix = job.run.base.panel.study.start(policy,key,estimate)
    replay = prefix['prep']['replay']
    for a,b in zip(history,replay,strict=True):
        assert all(b[k]==a[k] for k in ('issued','measured','onset','events'))
    return policy,prefix['origin'],replay,prefix['prep']['recovery']


@contextmanager
def continued(r,level,replay,recovery):
    with ready.panel.mount(r['angle'],r['level']):
        rig = sim.motor.prior.rig_for(r['mode'],r['flex'])[0]
        w = sim.play.desk.World(rig,r['seed'],'drop')
        w.times[0] = -2.
        assert not r['swap']
        for i,t in enumerate(replay,-45):
            w.advance(i,t['steps'])
        assert w.hits==r['contacts'] and w.end==r['end'] and w.times[-1]==2.
        for i,t in enumerate(recovery,60):
            w.advance(i,t['steps'])
        assert w.times[-1]==3.
    # Only replace the spent ball. Preserve base pose, blade flex and the
    # last five reads of mechanical history needed by the camera shutter.
    with ready.panel.mount(r['angle'],level):
        worlds = []
        class Continued(sim.play.desk.World):
            def __init__(self,*args):
                super().__init__(*args)
                self.times = [t-3.5 for t in w.times[-111:]]
                self.frames = [replace(f,ball=None,fingers=None) for f in w.frames[-111:]]
                self.frames[-1] = replace(self.frames[-1],ball=self.start,fingers=self.start)
                self.flex = copy(w.flex)
                assert self.frames[-1].base is w.frames[-1].base and self.times[-1]==-.5
                worlds.append(self)
        with patch.object(sim.play.desk,'World',Continued):
            yield w,worlds


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    begin = process_time()
    body = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    slope = json.loads(PRIOR.read_text())['slope']
    rows = []
    with (source.parent.guard(),job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine):
        for r,key,level,place,wrist,offset in cases(g):
            with view(g,key,place,wrist,offset),job.run.exposure_cache.shared():
                for k,estimate in estimates(r,slope).items():
                    policy,origin,replay,ret = start(engine,g,r,key,estimate)
                    with continued(r,level,replay,ret),job.pair.stream(policy) as act:
                        out = sim.motor.offer(key,k,body,lambda header,obs:act(None,obs))
                    prep = [{k:v for k,v in t.items() if k!='steps'} for t in ret]
                    rows.append(dict(out,previous=r['seed'],level=level,angle=r['angle'],offer=r['offer'],
                                     estimate=estimate,prefix=dict(origin=origin,prep=prep)))
                    print(g,r['seed'],key['seed'],k,len(out['contacts']),out['end'],flush=True)
    sim.play.save(path(g),rows)
    print('CPU',process_time()-begin)


if __name__=='__main__':
    generate(int(sys.argv[1]))
