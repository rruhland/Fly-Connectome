"""Measure early motion capacity and leave-launch-out changes on low practice."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt962_low_course as D,tt955_mixed_acquisition as T
from .tt4_transfer_trial import _read,_write,_hash

C,S,A = T.C,T.S,T.A
ROOT = Path('artifacts/tt963_low_capacity')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(D.PLAN)
    assert _read(D.ROOT/'summary.json')['advance']
    files = [D.PLAN,D.ROOT/'summary.json',D.ROOT/'early.json',Path(__file__),Path(T.__file__),T.PLAN]
    jobs = []
    for i,h in zip(D.IDS,_read(D.ROOT/'early.json')['files'],strict=True):
        f = D.ROOT/f'early-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(_read(f)['points']):
            cases = []
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                v = D.L.H.view(w['ticks'][6]['x'])
                if v is not None and v[2]<1.02:
                    cases.append(dict(k=k,view=v.tolist(),paid=c['legal']))
            if cases:
                jobs.append(dict(job=dict(f=str(f),j=j,i=i),cases=cases))
    pins = p['pins']
    pins.update(_read(T.PLAN)['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=jobs,seed=963121226,
        method='On all TT962 optical projections below 1.02 m at +6 '
        'try TT955 teacher edits starting at +6. Perturb all five joints '
        'for 20 controls with 96 proposals per original fault. Test if '
        'a single new launch can benefit from earlier movements by '
        'leave-one-assignment-out averaging of stable changes with '
        'similar public lateral position and height. Feedback rehearsal '
        'only. Exclude all cases on same launch. Require independent '
        'command replay before treating any solution as a demonstration.',
        gate='Require all but one reference label and >=6 robust '
        'solutions with >=9 of 12 held perturbations. If passed, '
        'transfer needs >=4 net including one on each side, no lost '
        'win. If capacity low, investigate earlier setup.'))


def key(v):
    return np.array(v)[:3]/[4.,.22,.05]


def infer(lessons,c,idx):
    examples = [r for r in lessons if r['i']!=idx]
    if not examples:
        return np.zeros((32,5))
    d = np.array([key(r['view'])-key(c['view']) for r in examples])
    weight = np.exp(-.5*(d*d).sum(1))
    return np.einsum('n,nij->ij',weight/weight.sum(),[r['delta'] for r in examples])


def path(i):
    return ROOT/f'practice-{i:02}.json.gz'


def replay(a,m,b,seed,lessons=None):
    pt = A.episode(b['job'])
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=A.L.F.native.Rollout(a,1)))
    t = 0
    rows = []
    for c in b['cases']:
        k = c['k']
        w = pt['windows'][k]
        while t<w['t']+6:
            end,cap,_ = A.O.advance(a,np.asarray(pt['actions'][t]))
            assert not end and not cap
            t += 1
        window = dict(w,t=w['t']+6,pre=w['pre']+w['ticks'][:6],ticks=w['ticks'][6:])
        d,args = T.Q.block(m,dict(pt,windows=[window]),0,0)
        assert np.array_equal(a.joints,args[1])
        if lessons is not None:
            delta = infer(lessons,c,b['job']['i'])
            y = C.teacher(env,np.stack([d,d+delta,d-delta]),args)[0]
            rows.append(y.astype(int).tolist())
            continue
        old = bool(C.teacher(env,d[None],args)[0][0])
        r = dict(c=c,old=old)
        if not old and not c['paid']:
            q = T.search(env,d,args,seed+k,np.eye(15)*.20**2)
            r.update(lesson=q)
            if q['score']>=9:
                r.update(delta=(np.array(q['drive'])-d).tolist())
        rows.append(r)
    return rows


def run(slot,transfer=False):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    s = _read(ROOT/'summary.json') if transfer else None
    if s:
        assert s['advance']
    C.compiled()
    S.C.worker([slot+2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    with A.G.context(a),patch.object(A.P,'family',D.low),S.C.NEAR.local.partner.enabled([]):
        for i,b in enumerate(p['jobs']):
            if i%2!=slot:
                continue
            f = ROOT/f'transfer-{i:02}.json' if transfer else path(i)
            if not f.exists():
                t = process_time()
                rows = replay(a,m,b,p['seed']+i*1000,s['lessons'] if s else None)
                _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-t))
            z = _read(f)
            assert z['protocol']==_hash(PLAN)
            print(i,z['rows'] if s else [(r['old'],r.get('lesson',{}).get('score')) for r in z['rows']],flush=True)


def report():
    lessons,files = [],[]
    n,agree,solved,cpu = 0,0,0,0.
    for i,b in enumerate(_read(PLAN)['jobs']):
        f = path(i)
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        files.append(_hash(f))
        cpu += z['cpu']
        for r,c in zip(z['rows'],b['cases'],strict=True):
            assert c==r['c']
            n += 1
            agree += r['old']==c['paid']
            solved += r.get('lesson',{}).get('first',97)<97
            if 'delta' in r:
                lessons.append(dict(i=b['job']['i'],view=c['view'],delta=r['delta']))
    ok = agree>=n-1 and len(lessons)>=6
    print(n,agree,solved,len(lessons),ok,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,n=n,agree=agree,
        solved=solved,lessons=lessons,advance=ok,cpu=cpu))


if __name__=='__main__':
    if sys.argv[1] in ('run','transfer'):
        run(int(sys.argv[2]),sys.argv[1]=='transfer')
    else:
        globals()[sys.argv[1]]()
