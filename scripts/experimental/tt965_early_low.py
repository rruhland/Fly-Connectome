"""Compare early access to TT963 conventional low practice on identical approaches."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt962_low_course as D,tt955_mixed_acquisition as T
from . import tt963_low_capacity as U
from .tt4_transfer_trial import _read,_write,_hash

C,S,A = T.C,T.S,T.A
ROOT = Path('artifacts/tt965_early_low')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(U.PLAN)
    s = _read(U.ROOT/'summary.json')
    assert not s['solved'] and s['agree']==s['n']
    files = [Path(__file__),Path(U.__file__),U.PLAN,U.ROOT/'summary.json']
    for b in p['jobs']:
        pt = A.episode(b['job'])
        for c in b['cases']:
            w = pt['windows'][c['k']]
            n = T.Q.lead(w)
            assert 0<n<len(w['pre'])
            c['lead'] = n
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='TT963 yielded zero legal alternatives. Same low '
        'approaches selected at +6. Teacher starts from earlier public '
        'crossing at y=.10 m in the preceding history, keeping teacher '
        'draws, loss, budget and stability checks. Only for measuring '
        'physics and the effect of timing. The later cue cannot be used '
        'for early selection in the player.',
        gate='Require >=17/18 original agreements and six of eleven '
        'stable solutions to pursue early training. If no more than '
        'two stable solutions, abandon local perturbations around '
        'the old stroke. Do not use this training cue for deployment.')
    _write(PLAN,p)


def path(i):
    return ROOT/f'practice-{i:02}.json.gz'


def replay(a,m,b,seed):
    pt = A.episode(b['job'])
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    env = A.SimpleNamespace(engine=A.SimpleNamespace(predict=A.L.F.native.Rollout(a,1)))
    t = 0
    rows = []
    for c in b['cases']:
        k = c['k']
        w = pt['windows'][k]
        n = c['lead']
        while t<w['t']-n:
            end,cap,_ = A.O.advance(a,np.asarray(pt['actions'][t]))
            assert not end and not cap
            t += 1
        d,args = T.Q.block(m,pt,k,n)
        assert np.array_equal(a.joints,args[1])
        old = bool(C.teacher(env,d[None],args)[0][0])
        r = dict(c=c,old=old)
        if not old and not c['paid']:
            q = T.search(env,d,args,seed+k,np.eye(15)*.20**2)
            r.update(lesson=q)
            if q['score']>=9:
                r.update(delta=(np.array(q['drive'])-d).tolist())
        rows.append(r)
    return rows


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    C.compiled()
    S.C.worker([slot*3])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    with A.G.context(a),patch.object(A.P,'family',D.low),S.C.NEAR.local.partner.enabled([]):
        for i,b in enumerate(p['jobs']):
            if i%2!=slot:
                continue
            f = path(i)
            if not f.exists():
                t = process_time()
                rows = replay(a,m,b,p['seed']+i*1000)
                _write(f,dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-t))
            z = _read(f)
            assert z['protocol']==_hash(PLAN)
            print(i,[(r['old'],r.get('lesson',{}).get('score')) for r in z['rows']],flush=True)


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
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
