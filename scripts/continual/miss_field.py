"""CL539. Write signed closest-approach errors even without a visible departure."""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import sys
import numpy as np
from . import encounter_clock as clock, face_center as source
from .face_center import worker,cuts,engine,digest,motor,prior

ROOT = Path('artifacts/cl539_miss_field')
ROLES = ('rolling','carry','frozen','cold','reset','omit','all_faults','errors','reverse')


def lesson(window,poses,won):
    samples = window['samples']
    t,x,p = min(samples,key=lambda s:np.linalg.norm(s[1][:3]-s[2]))
    n = poses[t,3:]
    gap = x[:3]-p
    transverse = gap-n*(n@gap)
    _,turned = clock.label(samples,window['event']['axis'])
    return bool(won),turned,np.clip(transverse[[0,2]],-.10,.10)


class Field:
    def __init__(self,role):
        self.role = role
        self.data = []

    def observe(self,f,example):
        if example is None:
            return
        won,turned,error = example
        if (self.role=='omit' and not turned) or (self.role=='errors' and won):
            return
        adjust = not won and (not turned or self.role in ('omit','all_faults','errors'))
        self.data.append((f.copy(),error if adjust else np.zeros(2)))

    def read(self,f):
        if not self.data:
            return np.zeros(2)
        keys,values = map(np.asarray,zip(*self.data))
        distances = np.square((keys-f)/prior.motor.SCALE[:6]).sum(1)
        w = np.exp(-.5*distances)
        return (-1. if self.role=='reverse' else 1.)*(w@values)/(1.+w.sum())


def histories(path,arm,shift,files):
    files.add(path)
    data = worker._read(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    observer = motor.Motor(False).observer
    for i,g in enumerate(data['games']):
        obs = [o for p in g['points'] for o in p['obs']]
        poses = arm.pose(np.asarray([o[2] for o in obs]))
        poses[:,:3] += shift
        assert g['complete'] and len(g['requests'])==g['returns']+1
        for j,r in enumerate(g['requests']):
            t = r['tick']
            f = observer.predict(*motor.cam.features(obs[t][1]))
            assert 60*f[2]==r['clock']
            if 'choice' in r:
                np.testing.assert_array_equal(f,r['choice']['f'])
            yield i,j,f
            end = g['requests'][j+1]['tick'] if j+1<len(g['requests']) else len(obs)
            stream = ((k,obs[k][1],poses[k],poses[k],None) for k in range(t,end))
            w = next(clock.encounters(stream,1,0,0),None)
            yield lesson(w,poses,j<g['returns']) if w is not None else None


def stream(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update([Path(__file__),Path(clock.__file__),Path(body.__file__),body.MODEL,engine.forecast.optics.gap.DATA])
    files.update(Path(k.__file__) for k in (source,motor,motor.cam,cuts,prior.motor,cuts.revise))
    arm,shift = body.Arm(),engine.load_shift()
    models = {k:Field(k) for k in ROLES[1:]}
    for path in source.SOURCES:
        seq = histories(path,arm,shift,files)
        for i,j,f in seq:
            example = next(seq)
            for k,v in models.items():
                if k!='cold':
                    v.observe(f,example)
    source_n = len(models['carry'].data)
    seq = histories(cuts.live.ROOT/'online/live-0.json.gz',arm,shift,files)
    choices = {}
    for i,j,f in seq:
        if not j:
            models['reset'] = deepcopy(models['frozen'])
        updates = {k:v.read(f) for k,v in models.items()}
        n = len(models['carry'].data)
        example = next(seq)
        assert example is not None
        choices[i,j] = (updates,n-source_n,example)
        for k,v in models.items():
            if k!='frozen':
                v.observe(f,example)
    assert len(choices)==93
    return choices


def propose(train,p,t,r,updates):
    u = cuts.command(train,p,t,r)
    key = np.r_[r['choice']['f'],r['choice']['key']]
    change = r['revision']
    actions = [u]
    for role in ROLES[1:]:
        q = key.copy()
        q[:2] += updates[role]
        v = prior.motor.recall(*train,q,'small')
        if change['length']<=4:
            v = cuts.revise.revise(train,q,v,change['delta'],change['weight']*change['gain'])
        actions.append(v)
    return np.stack(actions)


def run(slot):
    files = set()
    train = worker.training(files)
    choices = stream(files)
    data = iter(cuts.cases(slot,files))
    def requests(*args):
        return next(data)
    def commands(player,h,case):
        s,p,t,j,r,_ = case
        return propose(train,p,t,r,choices[int(s['index'][0]),j][0])
    def save(path,d):
        assert next(data,None) is None
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        worker._write(path,d)
    with patch.multiple(engine,source=cuts,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        engine.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
