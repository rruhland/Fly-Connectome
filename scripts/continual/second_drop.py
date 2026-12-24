"""CL814. Second offers with continuous plant, mounting and response history."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import return_ready as testbed

ROOT=Path('artifacts/cl814_second_drop')
ROLES=('reset','carry','rotated','return')
SCRIPT='second_drop'
sim,study,prior=testbed.sim,testbed.study,testbed.prior
ready,scenes=study.ready,study.study


def cases(g):
    baseline=json.loads((study.ROOT/'results.json').read_text())['hashes']
    p=study.path('bank',g)
    assert sha256(p.read_bytes()).hexdigest()==baseline[str(p)]
    wait=True
    for r,(key,level,angle,j,camera,room) in zip(sim.play.read(p),scenes.cases(g),strict=True):
        if prior.status(r)!='eligible':
            continue
        assert r['seed']==key['seed']
        yield r,dict(key,seed=81401+10*g+j),level,angle,j,camera,room
        if wait:
            yield r,dict(key,seed=81441+g),None,angle,None,camera,room
            wait=False


@contextmanager
def continuation(r,level,role,engine):
    origin=r['prefix']['origin']
    header=dict(sign=r['sign'],swap=r['swap'],origin=origin,role=role)
    for t in r['prefix']['prep']:
        u=engine(header,dict(receipt=t['issued']))
        assert all(v==u[k] for k,v in t.items())
        header=None
    with ready.prepared(r['angle'],r['level'],r['prefix']):
        rig=sim.motor.prior.rig_for(r['mode'],r['flex'])[0]
        w=sim.play.desk.World(rig,r['seed'],'drop')
        w.flex.omega*=1.27 if r['swap'] else 1.
        for t in r['trace']:
            u=engine(None,dict(receipt=t['issued']))
            assert all(u[k]==t[k] for k in ('measured','issued','onset','events'))
            w.advance(t['i'],u['steps'])
        assert w.end==r['end'] and w.hits==r['contacts'] and t['stopped']
        recovery=[]
        for i in range(30):
            state=engine(None,dict(ready=i==0))
            w.advance(60+i,state.pop('steps'))
            recovery.append(state)
        assert w.times[-1]==3. and recovery[-1]['issued']==origin
    with ready.panel.mount(r['angle'],level):
        class Continued(sim.play.desk.World):
            def __init__(self,*args):
                super().__init__(*args)
                # Shift the time origin, preserve recent exposures, base pose,
                # blade state and velocities. The new offering starts at -.5.
                self.times=[t-3.5 for t in w.times[-111:]]
                self.frames=[replace(f,ball=None,fingers=None) for f in w.frames[-111:]]
                self.frames[-1]=replace(self.frames[-1],ball=self.start,fingers=self.start)
                self.flex=copy(w.flex)
                # long_trial and its verifier apply the order multiplier once.
                self.flex.omega/=1.27 if r['swap'] else 1.
                assert self.times[-1]==-.5 and self.frames[-1].base is w.frames[-1].base
        with patch.object(sim.play.desk,'World',Continued):
            yield recovery


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine:
        for r,key,level,angle,j,camera,room in cases(g):
            with scenes.view(camera,room):
                for role in ROLES:
                    with continuation(r,level,role,engine) as recovery:
                        out=sim.motor.offer(key,role,model,lambda h,obs:engine(None,dict(obs=obs)))
                    rows.append(dict(out,previous=r['seed'],level=level,angle=angle,
                                     offer=j,recovery=recovery,origin=r['prefix']['origin']))
                print(g,j,r['seed'],key['seed'],flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate,range(4))))
