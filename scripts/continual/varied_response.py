"""CL1268. Simulated motion diversity and recognition on matched activations."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import resource
from time import process_time

import numpy as np

from . import matched_recall as old
from .matched_recall import simulator,arm,quantize,STEP,earlier

ROOT = Path('artifacts/cl1268_varied_response')


def practice(broad):
    # Independent of the evaluated commands, body labels and camera inputs.
    rng = np.random.default_rng(1268)
    samples = []
    for j in range(96):
        delta = rng.uniform(-1,1,(6,3))
        if broad:
            change = np.rint(17*delta)
        else:
            change = np.repeat(np.rint(8*delta[:,:1]),3,axis=1)
        u = STEP*np.clip(change.cumsum(axis=0),-34,34)
        samples.append((str(j),u,None))
    fit,cal = [],[]
    for alt in (False,True):
        for j,(key,u,variants) in enumerate(simulator.simulated(samples,alt)):
            q = variants[('quiet','plus','minus')[j%3]]
            (fit if j<48 else cal).append((key,u,q))
    return fit,cal


def score(u,q,n,bank):
    if n not in (2,5) or len(u)<n or len(q)<n+1:
        raise ValueError('Need completed arm observations')
    du = np.diff(u[:n],axis=0,prepend=np.zeros((1,3)))
    error = []
    for w in bank:
        delta = np.column_stack([np.convolve(a,b)[:n] for a,b in zip(du.T,w,strict=True)])
        error.append(float(abs(np.diff(q[:n+1],axis=0)-delta).mean()))
    return min(error)


def assess(samples,prior,test):
    train,cal = samples
    bank,classes = old.fit(train,prior)
    out = dict(sizes=[classes.count(i) for i in (0,1)],bank=[w.tolist() for w in bank])
    for n in (2,5):
        values = [score(u,q,n,bank) for _,u,q in cal]
        threshold = float(np.percentile(values,95))
        stats = {}
        for k,rows in test.items():
            scores = {key:score(u,q,n,bank) for key,u,q in rows}
            novel = [key for key,v in scores.items() if v>threshold]
            stats[k] = dict(n=len(scores),novel=novel,omit56=len(set(novel)-{'56'}),scores=scores)
        passed = all(len(v['novel'])>=6 if k=='recorded' else len(v['novel'])<=(4 if k=='balanced' else 2)
                     for k,v in stats.items())
        out[n] = dict(threshold=threshold,stats=stats,passed=passed)
    return out


def main():
    start = process_time()
    raw = arm.logs.recorded()
    real = [(key,quantize(np.array([u for _,u,q in tape])),quantize(np.array([q for _,u,q in tape])))
            for key,tape in list(arm.logs.read(StringIO(raw)))[10:]]
    test = {'recorded':real}
    for alt in (False,True):
        for key,u,variants in simulator.simulated(real,alt):
            for sign,q in variants.items():
                name = ('exchanged_' if alt else 'native_')+sign
                test.setdefault(name,[]).append((key,u,q))
    test['balanced'] = [r for g in range(4) for r in old.history(earlier.source.PANEL/f'part-{g}.json.gz','balanced')]
    prior = arm.Profile().model.w.reshape(3,8)[:,:5]
    results = {name:assess(practice(name=='broad'),prior,test) for name in ('narrow','broad')}
    for k,report in results.items():
        for n in (2,5):
            print(k,report['sizes'],n,report[n]['threshold'],report[n]['passed'],
                  {tag:len(s['novel']) for tag,s in report[n]['stats'].items()})
    src = old.ROOT/'results.json'
    files = {ROOT/'PROTOCOL.md',Path(__file__),src,*map(Path,json.loads(src.read_text())['pins'])}
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    out = dict(results=results,cpu=process_time()-start+child.ru_utime+child.ru_stime,
               source=arm.logs.SOURCE,digest=sha256(raw.encode()).hexdigest(),
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
