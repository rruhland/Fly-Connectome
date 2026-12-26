"""CL1579. Isolate the wrist command at a learned clock transition."""
from contextlib import contextmanager
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import arm_swap as swap
from .arm_swap import old, study, run, job, read, motor, horizon, prior, grade

ROOT = Path('artifacts/cl1579_wrist_rounding')
JS = Path(__file__).with_suffix('.cjs')
STEP = old.replay.STEP
FILES = (study.path(2,1), swap.ROOT/'always.json.gz')


def inputs(row):
    i = next(i for i,t in enumerate(row['trace']) if t['i']==15)
    t = row['trace'][i]
    assert row['trace'][i-1]['choice']['period'] is None and t['choice']['period'] is not None
    assert not t.get('renewed') and t['braking']['bias']==[3]*3
    c,o = t['choice'],t['opening']
    return c['originalH'],o['rise']/o['ratio'],c['ratio']


def treatment(source, options):
    pos = np.array(source['prefix']['origin'][1:4])/STEP
    i = next(i for i,t in enumerate(source['trace']) if t['i']==15)
    t = source['trace'][i]
    u = np.array(source['trace'][i-1]['issued'][1:4])/STEP-pos
    v = u+pos-np.array(source['trace'][i-2]['issued'][1:4])/STEP
    h,speed,ratio = options
    body = np.array(t['choice']['body'])
    model = old.replay.pitch.Motor()
    model.revised = True
    delta,_ = model.propose(h,ratio,speed,body,np.zeros(3),u,v,.62)
    w = model.follow
    b = np.exp(-.5*((np.arange(-9,10,2)-h-model.period)/1.75)**2)
    x = [1.,np.clip((ratio-.61)/.09,-2,2),np.clip((speed-2.1)/.35,-2,2),
         np.clip((body[2]-.45)/.32,-1.5,1.5)]
    continuous = float(x@(w[:40].reshape(4,10)@b)+w[40:43]@[u.mean()/18,(u[2]-u.mean())/12,v[2]/8])
    rate = np.clip(np.array(delta)+3,np.maximum(-8,v-4),np.minimum(8,v+4))
    issued = pos+u+old.law.safe(rate,u,pos)
    return dict(period=model.period,raw=continuous,delta=delta,target=issued.astype(int).tolist())


def compare():
    rows = [read(p)[1] for p in FILES]
    x = [inputs(r) for r in rows]
    all_cases = {}
    for flags in product((0,1),repeat=3):
        opts = [x[f][j] for j,f in enumerate(flags)]
        a,b = [treatment(r,opts) for r in rows]
        assert a['target']==b['target']
        if flags[0]==flags[1]==flags[2]:
            t = next(t for t in rows[flags[0]]['trace'] if t['i']==15)
            np.testing.assert_array_equal(np.array(a['target'])*STEP,t['issued'][1:4])
        all_cases[''.join(map(str,flags))] = a
    return x,all_cases


@contextmanager
def change(slot,receipts,donor,out):
    task = study.fork(2,1,receipts) if slot==0 else swap.swap(2,1,'always',donor,receipts,out)
    with task as src:
        episode = src.play.episode
        @contextmanager
        def wrapped(engine,room,item,*args):
            def send(header,sample):
                if item[0][-1]==1 and sample and 'samples' in sample and abs(sample['now']-.5)<1.e-8:
                    sample = dict(sample,wristTest=1-2*slot)
                return engine(header,sample)
            with episode(send,room,item,*args) as data:
                yield data
        with patch.multiple(src.play,SCRIPT=JS.stem,episode=wrapped,path=lambda g:out):
            yield src


def main(slot):
    x,choices = compare()
    original = read(FILES[slot])[:2]
    donor = swap.snapshot(read(FILES[0])[:1])
    receipts = []
    out = ROOT/f'branch-{slot}.json.gz'
    assert not out.exists()
    with patch.object(run,'OFFERS',run.OFFERS[:2]):
        with change(slot,receipts,donor,out) as src:
            src.play.generate(2)
        rows = read(out)
        assert len(rows)==2 and original[0]==rows[0]
        a,b = original[1],rows[1]
        for k in ('prefix','warm','idle','x','cue','estimate_rise','earlier','local_body'):
            assert a[k]==b[k]
        calls = [t for r in rows for t in r['trace'] if t['choice']]
        saved = old.law.safe
        n = 0
        def safe(d,u,o):
            nonlocal n
            t = calls[n]
            n += 1
            delta = saved(d,u,o)
            if t is target:
                delta = delta+np.array([0.,0.,1.-2*slot])
                np.testing.assert_array_equal(delta,saved(delta,u,o))
                assert np.max(abs(delta))<=8
            return delta
        target = next(t for t in b['trace'] if t['i']==15)
        for j,(p,q) in enumerate(zip(a['trace'],b['trace'],strict=True)):
            if q is target:
                assert p['obs']==q['obs'] and p['encoder']==q['encoder']
                np.testing.assert_array_equal(np.subtract(q['issued'],p['issued'])/STEP,[0,0,0,1-2*slot,0])
                accel = np.diff(np.array([t['issued'][1:4] for t in b['trace'][j-2:j+1]])/STEP,n=2,axis=0)
                assert abs(accel).max()<=q['braking']['limit']
                break
            assert p==q
        model = json.loads(run.MODEL.read_bytes())
        observer = old.law.Session if slot==0 else swap.verifier(1,donor)
        with patch.multiple(old.law,safe=safe,Session=observer):
            if slot==0:
                w = np.asarray(json.loads((motor.ROOT/'fit.json').read_bytes())['w'])[None]
                proof = horizon.verify(rows,2,1,receipts,model,w)
            else:
                proof = prior.verify(rows,2,'always',model)
                for r,clock in zip(rows,receipts,strict=True):
                    grade.timing.verify(r,clock,run.CLOCK)
        assert n==len(calls)==proof[0]
    result = horizon.same(a,b)
    assert result['altered']==15
    files = [ROOT/'PROTOCOL.md', Path(__file__), JS, *FILES, out, swap.ROOT/'always.json',
             Path(old.replay.pitch.__file__),JS.with_name('lift_choice.cjs')]
    for k,h in json.loads(files[6].read_bytes())['pins'].items():
        assert job.base.digest(k)==h
        files.append(Path(k))
    record = dict(pins=motor.src.pins(files),inputs=x,choices=choices,slot=slot,result=result,
                  receipts=receipts,proof=proof,cpu=job.base.cpu())
    print(slot,result['base']['hits'],result['one']['hits'],proof,record['cpu'])
    with (ROOT/f'branch-{slot}.json').open('x') as f:
        json.dump(record,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main(int(sys.argv[1]))
