"""Test command confounding in deciding which arm response is familiar."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import sensor_recall_score as earlier,prefix_response_score as simulator
from .prefix_response_score import quantize,STEP,arm

ROOT = Path('artifacts/cl1267_matched_recall')


def history(path,role):
    with gzip.open(path) as f:
        for r in json.load(f):
            if r['role']!=role or r['offer']>=8:
                continue
            ticks = [t for t in r['trace'] if t['started']]
            if len(ticks)<6:
                continue
            u = np.array([t['issued'][1:4] for t in ticks[:6]])-r['prefix']['origin'][1:4]
            q = np.array([t['encoder'] for t in ticks[:6]])
            yield str(r['seed']),u,q-q[0]


def design(u,q):
    # Incremental impulse from changes in commands to changes in encoders.
    du = np.diff(u[:5],axis=0,prepend=np.zeros((1,3)))
    x = np.stack([np.vstack((np.zeros((k,3)),du[:5-k])) for k in range(5)],axis=-1)
    return x,np.diff(q[:6],axis=0)


def error(x,y,w):
    return np.abs(y-np.einsum('tij,ij->ti',x,w)).mean()


def fit(examples,prior):
    # Initialize with the first sample and the furthest by prediction error.
    data = [design(u,q) for _,u,q in examples]
    def solve(rows):
        x,y = (np.concatenate(v) for v in zip(*rows,strict=True))
        return np.stack([np.linalg.solve(.1*np.eye(5)+a.T@a,.1*w+a.T@b)
                         for a,b,w in zip(x.transpose(1,0,2),y.T,prior,strict=True)])
    a = solve(data[:1])
    b = solve([max(data,key=lambda v:error(*v,a))])
    before = None
    for _ in range(20):
        assignment = [int(error(x,y,b)<error(x,y,a)) for x,y in data]
        if assignment==before:
            break
        assert set(assignment)=={0,1}
        a,b = [solve([v for v,k in zip(data,assignment) if k==i]) for i in (0,1)]
        before = assignment
    return [a,b],assignment


def features(u,q,n,prior,bank):
    x,y = design(u,q)
    x,y = x[:n],y[:n]
    commands = float(abs(u[:n]).mean())
    e = float(error(x,y,prior))
    matched = min(float(error(x,y,w)) for w in bank)
    return dict(commands=commands,response=e,normalized=e/max(STEP,commands),matched=matched)


def main():
    start = process_time()
    raw = arm.logs.recorded()
    records = list(arm.logs.read(StringIO(raw)))[10:]
    real = [(key,quantize(np.array([u for _,u,q in tape])),quantize(np.array([q for _,u,q in tape])))
            for key,tape in records]
    assert [k for k,_,_ in real]==[str(i) for i in range(51,59)]
    sources = {'recorded':real}
    for alt in (False,True):
        for (key,u,variants),(_,v,_) in zip(simulator.simulated(real,alt),real,strict=True):
            np.testing.assert_array_equal(u,v)
            for sign,q in variants.items():
                name = ('exchanged_' if alt else 'native_')+sign
                sources.setdefault(name,[]).append((key,u,q))
    def panel(root,role):
        return [r for g in range(4) for r in history(root/f'part-{g}.json.gz',role)]
    train = panel(earlier.source.SOURCE,'online')
    sources['balanced'] = panel(earlier.source.PANEL,'balanced')
    prior = arm.Profile().model.w.reshape(3,8)[:,:5]
    bank,assignment = fit(train,prior)
    parent = earlier.ROOT/'results.json'
    prev = json.loads(parent.read_text())
    result = {}
    for n in (2,5):
        def score(rows):
            return {key:features(u,q,n,prior,bank) for key,u,q in rows}
        training = score(train)
        thresholds = {k:float(np.percentile([s[k] for s in training.values()],95)) for k in next(iter(training.values()))}
        if n==2:
            thresholds['original'] = prev['threshold']['response']
        report = {}
        for name,rows in sources.items():
            values = score(rows)
            novel = {k:[key for key,s in values.items() if s['response' if k=='original' else k]>cut]
                     for k,cut in thresholds.items()}
            report[name] = dict(n=len(rows),novel=novel,values=values)
            print(n,name,{k:len(ids) for k,ids in novel.items()})
        result[n] = dict(report=report,thresholds=thresholds,training=training)
    files = {ROOT/'PROTOCOL.md',Path(__file__),parent,*map(Path,prev['pins']),Path(simulator.__file__),
             simulator.PLANT,Path('artifacts/cl1247_first_motion/results.json')}
    files.update(map(Path,json.loads(Path('artifacts/cl1247_first_motion/results.json').read_text())['pins']))
    out = dict(result=result,bank=[w.tolist() for w in bank],assignment=assignment,
               source=arm.logs.SOURCE,digest=sha256(raw.encode()).hexdigest(),cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
