"""CL1402. Grade movement predictions, including before a displaced win."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import next_flight as run, ready_feedback_score as export, ready_report as report
from .opening_replay import LEVER
from . import profile_swap as comparison
from .local_pitch import arm,state

ROOT = Path('artifacts/cl1402_motion_credit')


def error(profile,tape):
    z = profile.follow(tape,learn=False)
    return np.array([np.subtract(r['prediction'],r['change']) for r in z])


def inspect(r,tape,current,prior,swap):
    t = np.array([x[0] for x in tape[1:]])
    e = np.array([error(p,tape) for p in (current,prior)])
    def area(start,end):
        a = e[:,start:end]
        return [abs(a).mean((1,2)).tolist(),abs(a@LEVER).mean(1).tolist()]
    start = next(t['obs']['now'] for t in r['trace'] if t['started'])
    areas = dict(full=area(0,len(t)),early=area(0,5))
    for k,name in [(1,'second'),(2,'third')]:
        if len(r['contacts'])<=k:
            continue
        ms = (r['contacts'][k]['time']-start)*1000
        j = int(np.searchsorted(t,ms))
        if 2<=j<len(t):
            areas[name] = area(j-2,j+1)
    np.testing.assert_allclose(state(current),r['local_body'],atol=1.e-10,rtol=0)
    runs = [swap['runs'][i][1] for i in (1,2)]
    return dict(seed=r['seed'],offer=r['offer'],areas=areas,runs=runs,first=not current.past)


def summarize(rows):
    out = {}
    for key in ('full','early','second','third'):
        s = np.array([r['areas'][key] for r in rows if key in r['areas']])
        if len(s):
            out[key] = dict(n=len(s),mae=s.mean(0).tolist(),better=(s[:,:,0]<s[:,:,1]).sum(0).tolist())
    return out


def main():
    t = process_time()
    src = comparison.ROOT/'results.json'
    d = json.loads(src.read_text())
    swap = {r['seed']:r for r in d['rows'] if r['source']=='new'}
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,d['pins'])}
    groups = {}
    prior = arm.Profile()
    for name in run.GROUPS:
        rows = []
        for g in range(4):
            current = arm.Profile()
            with gzip.open(run.ROOT/name/'local'/f'part-{g}.json.gz') as f:
                batch = json.load(f)[:8]
            for r in batch:
                data = export.convert(r)
                if data['active'] is None:
                    continue
                tape,_ = report.native(data)
                rows.append(inspect(r,tape,current,prior,swap[r['seed']]))
                current.follow(tape)
        assert len(rows)==31
        later = [r for r in rows if not r['first']]
        lost = [r for r in rows if r['runs'][0]<r['runs'][1]]
        gained = [r for r in rows if r['runs'][0]>r['runs'][1]]
        groups[name] = dict(rows=rows,later=summarize(later),lost=summarize(lost),gained=summarize(gained),
                            restored=summarize([r for r in rows if r['offer']>=6]),
                            first=summarize([r for r in rows if r['first']]))
        print(name,groups[name]['later'])
        for r in lost+gained:
            print(r['seed'],r['runs'],np.round(r['areas']['second'],4).tolist())
    result = dict(order=['current','table'],metrics=['joint_deg','vertical_mm'],groups=groups,cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
