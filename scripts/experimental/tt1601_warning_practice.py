"""Does control six leave time to change the result on predicted faults?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri
from . import tt1600_late_cuts as C, tt1550_departure as T, tt1546_early_alert as A
from .tt4_transfer_trial import _hash,_read,_write

D,P = C.D,C.P
ROOT = Path('artifacts/tt1601_warning_practice')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'programs.npz'
DATA = ROOT/'practice.npz'
N = 20
GROUPS = ['cold','seeded','current']


def design():
    ROOT.mkdir()
    src = _read(T.ROOT/'summary.json')
    demo = [i for i,r in enumerate(src['rows']) if r['legal'] and not r['offset']]
    assert len(demo)==5
    with np.load(T.DATA) as f:
        z,coef = f['chosen'][demo],f['coef']
    noise = ndtri(qmc.Sobol(10,scramble=True,seed=16011212).random_base2(5))[:N]
    cold = noise.copy()
    cold[0] = 0.
    warm = np.tile(z,(4,1))
    warm[5:] += .35*noise[5:]
    np.savez_compressed(BANK,params=np.vstack([cold,warm,cold]),coef=coef)
    files = [Path(m.__file__) for m in (D,P,P.E,A,C,C.H,T,A.R)]
    files += [Path(__file__),BANK,T.DATA,T.ROOT/'summary.json',A.PLAN,A.ROOT/'summary.json',P.V.C.L.F.CPP]
    for srcmod in (C,C.H,D):
        files += [srcmod.PLAN,srcmod.DATA,srcmod.ROOT/'summary.json']
    _write(PLAN,dict(n=N,sources=[src['rows'][i]['launch'] for i in demo],
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='At +6 reissue ordinary and score three groups of 20 two-stage '
        'movements from the current public state. Cold Gaussian reference knots, '
        'five prior TT1550 solutions plus three perturbations each, and the same '
        'cold perturbations relative to a short extrapolation of the observed '
        'moving reference. Mirror base and roll. Do not use TT1507 in any '
        'comparison because it supplied the five seeds. Test effect on TT1430 '
        'and TT1502 and separately TT1543. Audit TT1546 +6 incremental alerts. '
        'Later decisions can use these training labels only after excluding '
        'the current launch and release. Hindsight action coverage is a teacher '
        'diagnostic only. Historical isolated follow-ups.',
        gate='Seek >=6 of 12 TT1543 faults with a legal alternative, >=4 of '
        'the eight flagged, and at least 2 more solutions for seeded versus '
        'cold on TT1543 with no decline on earlier faults.'))


def current(ticks,limits,z):
    t = ticks[6]
    x,ref = t['x'],np.asarray(t['ref'][:5])
    stride,lo,hi = limits[:,:5]
    dt = (-1.53-x[1])/x[4]
    eta = np.clip(round(60*dt),5,27)
    side = 1 if x[0]+x[3]*dt<0 else -1
    speed = (ref-np.array(ticks[3]['ref'][:5]))/3.
    # Extrapolate only the nearest part of the reference to avoid runaway.
    base = np.clip(ref+min(eta*.5,3.)*speed,lo,hi)
    scale = np.array([.13*side,.10,.14,.22,.16*side])
    final = base+z[:,:5]*scale
    start = final+z[:,5:]*scale
    rates = np.zeros((len(z),32,5))
    for j in range(eta+3):
        u = np.clip((j+1-.45*eta)/(.55*eta),0,1)
        target = np.clip((1-u)*start+u*final,lo,hi)
        rates[:,j] = np.clip((target-ref)/stride,-.8,.8)
        ref = ref+stride*rates[:,j]
    return rates


def moves(ticks,limits,coef,params):
    t = ticks[6]
    return np.concatenate([T.motion(t['x'],t['ref'],limits,coef,params[:2*N]),
                           current(ticks,limits,params[2*N:])])


def cases(m):
    for r,pt,w,c,latch in D.load(m,6):
        yield 'mixed',r,pt,w,c,latch
    for source in (C.H,C):
        for r,c in source.load(m):
            if r['panel']=='1507':
                continue
            pt = D.read(Path(r['f']))['points'][r['j']]
            yield r['panel'],r,pt,pt['windows'][r['k']],c,r['latch']


def stats(rr):
    y = np.array([r['legal'] for r in rr])
    wins = y[:,0]
    choices = y[:,1:].reshape(len(rr),3,N).any(2)
    warn = np.array([r['warn'] for r in rr],bool)
    return dict(n=len(rr),prior=int(sum(wins)),solved=choices[~wins].sum(0).tolist(),
        possible=int(choices[~wins].any(1).sum()),warned=int(sum(warn&~wins)),
        possible_warned=int(sum(warn&~wins&choices.any(1))),risked=int(sum(warn&wins)),
        best_single=int(y[:,1:].sum(0).max()))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim,m = P.cache._env(a).engine.predict,P.T.motor('prior')
    with np.load(BANK) as f:
        params,coef = f['params'],f['coef']
    alerts = {k:iter(v['rows']) for k,v in _read(A.ROOT/'summary.json')['results'].items()}
    seedfp = {A.R.finger(pt['shot']) for r,pt,w,c,latch in T.cases(m) if r['launch'] in p['sources']}
    rows,measurements = [],[]
    start = process_time()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for panel,r,pt,w,c,latch in cases(m):
            assert r['launch'] not in p['sources'] and A.R.finger(pt['shot']) not in seedfp
            trials = moves(w['ticks'][:7],m.limits,coef,params)
            tape = np.concatenate([D.tape(pt,w['t']+6)[None],trials])
            z = D.score(a,sim,c,latch,tape)
            assert z['legal'][0]==r['paid']
            if r['touched']:
                v = r['exit'] if panel!='mixed' else r['checks'][2]['exit']
                np.testing.assert_allclose(z['exit'][0,2:5],v,rtol=0.,atol=1.e-7)
            alarm = None
            if panel in alerts:
                pred = next(alerts[panel])
                assert pred['launch']==r['launch'] and pred['fault']==int(not r['paid'])
                alarm = pred['scores'][3]>.5
            features = A.case(pt,r['leg'],_read(A.PLAN)['center'])
            rows.append(dict(panel=panel,prefix=r['prefix'],warn=alarm,legal=z['legal'].tolist(),**features))
            measurements.append({k:z[k] for k in ('approach','exit','landing')})
            if len(rows)%10==0:
                print(len(rows),round(process_time()-start,1),flush=True)
    assert len(rows)==126 and all(next(alerts[k],None) is None for k in ('1502','1543'))
    np.savez_compressed(DATA,**{k:np.array([m[k] for m in measurements]) for k in measurements[0]})
    results = {k:stats([r for r in rows if r['panel']==k]) for k in ('mixed','1502','1543')}
    q = results['1543']
    x,y = np.sum([results[k]['solved'][:2] for k in ('mixed','1502')],0).tolist()
    ok = q['possible']>=6 and q['possible_warned']>=4 and q['solved'][1]>=q['solved'][0]+2 and y>=x
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=results,passed=ok,
        cpu=process_time()-start,data=_hash(DATA)))
    print(results,ok)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
