"""CL1194. Compare a resumed profile to a dense direct solution at every read."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np

from . import arm_profile as tool,cross_axis, response_span as span

ROOT = Path('artifacts/cl1194_arm_profile')


def reference(trials):
    state = json.loads(tool.PRIOR.read_text())['broad']
    precision = np.linalg.inv(state['P'])
    rhs = precision@state['mean']
    for _,tape in trials:
        x = span.design(np.array([t[1] for t in tape]))
        delta = np.diff([t[2] for t in tape],axis=0)
        forecasts = []
        for v,y in zip(x[1:],delta,strict=True):
            a = (np.eye(3)[:,:,None]*v[:,None,:]).reshape(3,24)
            forecasts.append(a@np.linalg.solve(precision,rhs))
            precision += a.T@a
            rhs += a.T@y
        yield forecasts,np.linalg.solve(precision,rhs),np.linalg.inv(precision)


def aggregate(rows):
    scores = {}
    for label in ('all','early','held','moving'):
        eligible = [r[label] for r in rows if r[label]['carried']['n']]
        if not eligible:
            continue
        values = {m:[s[m]['mae'] for s in eligible] for m in eligible[0]}
        gains = {k:mean(sorted(b-a for b,a in zip(v,values['carried'],strict=True))[:-1])
                 for k,v in values.items() if k!='carried' and len(v)>1}
        scores[label] = dict(n=sum(s['carried']['n'] for s in eligible),activations=len(eligible),
                             omit_best=gains,mae={k:mean(v) for k,v in values.items()})
    return scores


def main():
    start = process_time()
    data = tool.logs.recorded()
    trials = list(tool.logs.read(StringIO(data)))
    assert [int(k) for k,_ in trials]==list(range(41,59))
    full = tool.Profile()
    rows = []
    for i,((key,tape),(y,w,p)) in enumerate(zip(trials,reference(trials),strict=True)):
        if i==10:
            saved = json.dumps(full.save(),allow_nan=False)
            carried,frozen = (tool.Profile(json.loads(saved)) for _ in range(2))
            fresh = tool.Profile()
        answer = full.follow(tape)
        np.testing.assert_allclose([t['prediction'] for t in answer],y,atol=1.e-10,rtol=0)
        np.testing.assert_allclose(full.model.w,w,atol=1.e-10,rtol=0)
        np.testing.assert_allclose(full.model.p,p,atol=1.e-10,rtol=0)
        if i<10:
            continue
        arms = dict(carried=carried.follow(tape),frozen=frozen.follow(tape,False),
                    fresh=fresh.follow(tape),reset=tool.Profile().follow(tape))
        assert arms['carried']==answer and carried.save()==full.save()
        select = {'all':lambda v:v,'early':lambda v:v[:5],'held':lambda v:[x for x in v if x['held']],
                  'moving':lambda v:[x for x in v if x['moving']]}
        rows.append(dict(id=key,**{k:{m:tool.grade(f(v)) for m,v in arms.items()} for k,f in select.items()}))
    files = {Path(__file__),ROOT/'PROTOCOL.md',tool.PRIOR,*[Path(m.__file__) for m in
             (tool,tool.logs,cross_axis,span)]}
    result = dict(source=tool.logs.SOURCE,digest=sha256(data.encode()).hexdigest(),
                  updates=full.updates,practice_updates=frozen.updates,rows=rows,all=aggregate(rows),
                  later=aggregate(rows[1:]),cpu=process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['updates'],result['practice_updates'],result['cpu'])
    for key,v in result['all'].items():
        print(key,v)


if __name__=='__main__':
    main()
