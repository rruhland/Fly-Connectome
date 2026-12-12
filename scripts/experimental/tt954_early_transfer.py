"""Measure transfer and available actions for eight feedback strokes on other launches."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt953_early_proof as H
from .tt4_transfer_trial import _read,_write,_hash

Q,A,S,O = H.Q,H.A,H.S,H.O
C = Q.C
ROOT = Path('artifacts/tt954_early_transfer')
PLAN = ROOT/'protocol.json'


def key(a,b):
    x0,x = a['x'],b['x']
    if x0 is None or x is None or x[4]>=-.85 or not x[1]<=.10<x0[1]:
        return None
    t = (-1.50-x[1])/x[4]
    width = x[0]+x[3]*t
    if not 0<t*60<=21 or width<=.30:
        return None
    return np.array([width,t*60,x[2],*x[3:],b['q'][0],b['q'][3]])/np.array([.035,1.6,.08,.6,.6,.8,.18,.18])


def cue(w):
    for j,(a,b) in enumerate(zip(w['pre'],w['pre'][1:])):
        v = key(a,b)
        if v is not None:
            return len(w['pre'])-1-j,v


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    s = _read(H.ROOT/'summary.json')
    assert s['advance'] and len(s['solved'])==8
    files = [Path(__file__),Path(H.__file__),H.PLAN,H.ROOT/'summary.json']
    lessons,source = [],set()
    for name,h in s['files'].items():
        i = int(name)
        f = H.path(i)
        assert _hash(f)==h
        files.append(f)
        v = _read(f)
        c = v['case']
        z = _read(Q.path(i))['rows']['early']
        assert c['idx'] in s['solved']
        x = key(*v['history'][:2])
        assert x is not None
        source.add(A.episode(c['job'])['card']['id'])
        lessons.append(dict(i=i,idx=c['idx'],stable=c['idx'] in s['stable'],key=x.tolist(),
                         drive=z['drives'][z['index']]))
    jobs = []
    for b in p['test']:
        pt = A.episode(b['job'])
        assert pt['card']['id'] not in source
        cases = []
        for k,w in enumerate(pt['windows']):
            c = cue(w)
            if c:
                n,x = c
                cases.append(dict(k=k,lead=n,key=x.tolist(),paid=pt['credit'][k]['legal']))
        if cases:
            jobs.append(dict(job=b['job'],cases=cases))
    assert sum(len(b['cases']) for b in jobs)==43
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(jobs=jobs,lessons=lessons,
        method='TT874 base and TT908 carry historical right practice, '
        'launch disjoint from the TT953 teachers. All recorded crossings '
        'of y=.10 within the stored 14 pre-controls with straight width '
        '>30cm at -1.50 m and at most 21 controls projected travel. '
        'Known 26 paid and 17 faults. At each cue transfer every drive '
        'from TT953 with live joint feedback in isolated full-window '
        'practice. Compare nearest camera and body key, nearest stable '
        'and smooth weighting by exp of negative half squared distance '
        'among all. No transfer by the archived action history except '
        'for checking the old label. No time or label fits on test.',
        gate='Require >=41/43 original labels. To deploy a readout need '
        '>=4 net, <=2 losses, no lost opening and nonnegative gain per '
        'course. To learn a new selector require >=8 original faults '
        'fixable including >=3 per course. Otherwise change how '
        'movements are produced. Historical rehearsal only.')
    _write(PLAN,p)


def infer(x,lessons):
    d = np.array([r['drive'] for r in lessons])
    dist = ((np.array([r['key'] for r in lessons])-x)**2).sum(1)
    weights = np.exp(-.5*(dist-dist.min()))
    stable = np.array([r['stable'] for r in lessons])
    return int(np.argmin(dist)),int(np.argmin(np.where(stable,dist,np.inf))),np.einsum('i,ijk->jk',weights/weights.sum(),d)


def point(a,m,b,lessons):
    pt = A.episode(b['job'])
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=A.L.F.native.Rollout(a,1)))
    t = 0
    rows = []
    for c in b['cases']:
        k,n = c['k'],c['lead']
        w = pt['windows'][k]
        while t<w['t']-n:
            end,cap,_ = O.advance(a,np.array(pt['actions'][t]))
            assert not end and not cap
            t += 1
        x = key(*w['pre'][-n-1:][:2])
        assert x.tolist()==c['key']
        prior,args = Q.block(m,pt,k,n)
        assert np.array_equal(a.joints,args[1])
        i,j,blend = infer(x,lessons)
        drives = np.stack([prior,blend]+[np.array(r['drive']) for r in lessons])
        y = C.teacher(env,drives,args)[0].astype(int).tolist()
        rows.append(dict(c=c,idx=[i,j],prior=y[0],blend=y[1],near=y[i+2],stable=y[j+2],all=y[2:]))
    return rows


def path(i):
    return ROOT/f'point-{i:02}.json'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    C.compiled()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    for i,b in enumerate(p['jobs']):
        if i%3!=slot:
            continue
        f = path(i)
        if not f.exists():
            t = process_time()
            with A.G.context(a),A.patch.object(A.P,'family',A.R.family),S.C.NEAR.local.partner.enabled([]):
                rows = point(a,m,b,p['lessons'])
            _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-t))
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        print(i,[(r['prior'],r['near'],r['blend'],sum(r['all'])) for r in z['rows']],flush=True)


def stats(rows):
    s = dict(n=len(rows),paid=sum(r['c']['paid'] for r in rows),old=sum(r['prior'] for r in rows),
             agree=sum(r['prior']==r['c']['paid'] for r in rows),
             recover=sum(any(r['all']) and not r['prior'] for r in rows))
    for keyname in ('near','stable','blend'):
        s[keyname] = dict(new=sum(r[keyname] for r in rows),net=sum(r[keyname]-r['prior'] for r in rows),
            lost=sum(r[keyname]<r['prior'] for r in rows),
            opening=sum(r[keyname]<r['prior'] and not r['c']['k'] for r in rows))
    return s


def report():
    groups,files,cpu = {},[],0.
    p = _read(PLAN)
    for i,b in enumerate(p['jobs']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN) and [r['c'] for r in z['rows']]==b['cases']
        groups.setdefault(b['job']['tag'],[]).extend(z['rows'])
        files.append(_hash(path(i)))
        cpu += z['cpu']
    pooled = stats(sum(groups.values(),[]))
    groups = {k:stats(v) for k,v in groups.items()}
    valid = pooled['agree']>=41
    ok = [k for k in ('near','stable','blend') if valid and pooled[k]['net']>=4 and pooled[k]['lost']<=2
          and not pooled[k]['opening'] and min(g[k]['net'] for g in groups.values())>=0]
    choice = valid and pooled['recover']>=8 and min(g['recover'] for g in groups.values())>=3
    print(pooled,groups,cpu,ok,choice)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,
           stats=pooled,groups=groups,advance=ok,choice=choice))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
