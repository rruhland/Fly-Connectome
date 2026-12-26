"""CL1174. Score held windows and independently reconstruct carried forecasts."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean,median
from time import process_time

import numpy as np

from . import signed_hold as run
from .signed_hold import ROOT,H,data


def verify(trials,warm,rows):
    grams = np.repeat((.25*np.eye(44))[None],H,axis=0)
    rhs = np.zeros((H,44))
    todo = {(r['id'],r['at']):r for r in rows}
    for index,(uid,tape) in enumerate(trials):
        q = np.array([r[2] for r in tape])
        u = np.array([r[1] for r in tape])
        def design(i,h):
            vectors = [u[i-1]-q[i]]
            for a,count,end in ((q,2,i),(u,5,i-1)):
                vectors.extend(a[max(end-j,0)]-a[max(end-j-1,0)] for j in range(count))
            vectors.extend(u[i+j]-u[i+j-1] if j<h else np.zeros(3) for j in range(H))
            block = np.zeros((3,44))
            block[:,:11] = np.array(vectors).T
            for j in range(3):
                block[j,11*(j+1):11*(j+2)] = block[j,:11]
            return block
        for i in range(1,len(tape)):
            for j in range(min(H,i-1)):
                k = i-j-1
                a = design(k,j+1)
                grams[j] += a.T@a
                rhs[j] += a.T@(q[i]-q[k])
            if index>=warm and i+H<len(tape) and (u[i:i+H]==u[i-1]).all():
                r = todo.pop((uid,tape[i][0]))
                w = np.stack([np.linalg.solve(p,v) for p,v in zip(grams,rhs,strict=True)])
                np.testing.assert_allclose(w@design(i,0).T,r['predictions']['online'],atol=1e-10,rtol=0)
    assert not todo


def main():
    start = process_time()
    source = data.recorded()
    trials = list(data.read(StringIO(source)))
    report = run.replay(trials,10)
    rows = report['rows']
    prior = ROOT.parent/'cl1156_hold_forecast/results.json'
    old = json.loads(prior.read_text())
    digest = sha256(source.encode()).hexdigest()
    assert digest==old['digest']
    for r,s in zip(rows,old['rows'],strict=True):
        assert (r['id'],r['at'],r['end'])==(s['id'],s['at'],s['known'])
        assert np.abs(r['observed']).max()==s['travel']
    verify(trials,10,rows)
    by = {k:run.summary([r for r in rows if r['id']==k]) for k,_ in trials[10:]}
    overall = run.summary(rows)
    omit = {}
    for mode in overall['scores']:
        if mode=='online':
            continue
        omit[mode] = {}
        for f in ('signed','peak'):
            delta = [v['scores'][mode][f]-v['scores']['online'][f] for v in by.values() if v['n']]
            omit[mode][f] = mean(sorted(delta)[:-1])
    learner = overall['scores']['online']
    passed = (not learner['missed'] and learner['peak']<old['summary']['scores']['online']['mae']
              and all(n>0 for entry in omit.values() for n in entry.values()))
    times = [r['end']-r['at'] for r in rows]
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(run.__file__),Path(data.__file__),prior}
    result = dict(report,summary=overall,by_activation=by,omit=omit,passed=passed,source=data.SOURCE,
                  digest=digest,elapsed_ms=[min(times),median(times),max(times)],
                  pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['elapsed_ms'],learner,omit,passed,result['cpu'])


if __name__=='__main__':
    main()
