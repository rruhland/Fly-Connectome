"""Chronological practice updates from symmetric perturbations, with two different skills."""
from pathlib import Path
import sys
import numpy as np
from . import tt959_low_feedback as L,tt956_motion_planes as R
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt961_reuse')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),L.PLAN,L.ROOT/'fit.json.gz',L.ROOT/'summary.json',R.PLAN,R.ROOT/'summary.json']
    p = _read(L.PLAN)
    jobs = p['jobs']['practice']
    fit = _read(L.ROOT/'fit.json.gz')['history'][0]
    assert _hash(L.ROOT/'fit.json.gz')==_read(L.ROOT/'summary.json')['fit']
    c = [a for b in jobs for a in b['cases']]
    trials = dict(low=[dict(key=a['view'],paid=v) for a,v in zip(c,np.array(fit['paid']).tolist(),strict=True)])
    assert all(v['paid'][0]==a['paid'] for a,v in zip(c,trials['low'],strict=True))
    trials['right'] = []
    for i,h in enumerate(_read(R.ROOT/'summary.json')['files']):
        f = R.path(i)
        assert _hash(f)==h
        files.append(f)
        for r in _read(f)['rows']:
            trials['right'].append(dict(key=r['c']['key'],paid=[r['prior']]+r['previous']))
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN,dict(pins=pins,trials=trials,
        method='Treat TT959 first independent population and TT956 eight '
        'edits as practice arms. Use only earlier rows in saved order, '
        'observe binary outcomes of all actions after the current decision '
        'as if doing training trials. Compare kernel-smoothed advantage to '
        'a global mean, failures alone and no practice. No shared labels '
        'between tasks, common learning rule. All outcomes seen in earlier '
        'studies. This is a feasibility check for transfer after training.',
        gate='For a prospective pilot require >=2 net in each skill, '
        '>=5 total net and <=2 spoiled controls pooled. Require at least '
        'one more net than global to justify the context mechanism. '
        'No parameter search, no qualification.'))


def vector(task,x):
    if task=='low':
        return np.array(x)/[2.,.12,.04,1.,1.,1.5]
    # TT954 key is already scaled. Widen to avoid isolating each trial.
    return np.array(x)/2.


def choose(memory,x,role):
    if not memory:
        return 0
    keys,ys = zip(*memory,strict=True)
    dist = np.sum((np.stack(keys)-x)**2,axis=1)
    weights = np.ones_like(dist) if role=='global' else np.exp(-.5*dist)
    y = np.stack(ys)
    gain = y-y[:,:1]
    if role=='failures':
        gain = np.maximum(gain,0)
    # A lost existing win costs two. Abstain with very little nearby data.
    score = weights@(gain+np.minimum(gain,0))
    return int(np.argmax(score)) if max(score)>.25 else 0


def stream(task,rows,role):
    memory,out = [],[]
    for r in rows:
        x = vector(task,r['key'])
        j = choose(memory,x,role)
        y = r['paid']
        out.append([j,y[0],y[j]])
        memory.append((x,y))
    diff = np.diff(np.array(out)[:,1:]).ravel()
    return dict(actions=out,used=sum(bool(r[0]) for r in out),net=int(sum(diff)),lost=int(sum(diff<0)))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    result = {}
    for role in ('local','global','failures'):
        d = {k:stream(k,rows,role) for k,rows in p['trials'].items()}
        print(role,[(k,v['used'],v['net'],v['lost']) for k,v in d.items()])
        result[role] = dict(net=sum(v['net'] for v in d.values()),lost=sum(v['lost'] for v in d.values()),rows=d)
    s = result['local']
    ok = s['net']>=5 and s['net']>result['global']['net'] and s['lost']<=2 and min(
        v['net'] for v in s['rows'].values())>=2
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),result=result,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
