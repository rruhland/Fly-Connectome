"""Relearn small timed interventions with revised drive feedback at every trial."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1740_refresh as R, tt1730_approach_history as V
from .tt4_transfer_trial import _read,_write,_hash

P,T,D = R.P,R.T,R.D
ROOT = Path('artifacts/tt1741_servo_practice')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'practice.npz'
NAMES = T.NAMES + ['tuck','extend','flex','bend','raise','drop','in','out','pan_in','pan_out']


def design():
    ROOT.mkdir()
    assert _read(R.ROOT/'summary.json')['passed']
    files = [Path(m.__file__) for m in (R,T,V,T.T,V.R)]
    files += [Path(__file__),R.PLAN,R.ROOT/'summary.json',T.PLAN,T.ROOT/'summary.json',
              T.T.PLAN,T.T.ROOT/'summary.json',R.Z.PLAN,R.Z.ROOT/'options.json',V.R.MODEL]
    _write(PLAN,dict(names=NAMES,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='For each TT1702 and TT1706 fast wing measure direct signed increments '
        'with servo and refreshed +10 finish. Compare TT1702 fixed action reissue, '
        'and ten individual joint accelerations at projected clock minus six to '
        'minus three. Earlier 46 train and 39 later historical transfer. Compare '
        'all preassigned movements, ordinary stroke, and train-best with a penalty '
        'of one extra point per loss and tie by index. Check all original awards '
        'and all observed original departure speeds. No live or deployment claim.',
        gate='Train-best must add >=2 held with at most one loss, or stop unconditional '
        'use. At least 10 held faults with a solution to justify learning selection.'))


def moves(x):
    j = np.arange(6,38)-T.clock(x)
    s = 1 if D.B.family(x)=='left' else -1
    rows = np.zeros((10,32,5))
    for i,(k,amplitude) in enumerate(((2,-.27),(3,-.23),(1,.18),(4,.20*s),(0,-.26*s))):
        rows[2*i:2*i+2,(j>=-6)&(j<=-3),k] = np.array([[amplitude],[-amplitude]])
    return np.concatenate([T.pulses(x),rows])


def items(m):
    yield from T.T.items(m)
    for r,pt,w,c,l in R.Z.load(m,6):
        yield dict(r,panel='1703'),pt,w,c,l


def stats(y):
    return dict(n=len(y),legal=y.sum(0).tolist(),saved=(y&~y[:,:1]).sum(0).tolist(),
        lost=(~y&y[:,:1]).sum(0).tolist(),cover=int(sum(y.any(1)&~y[:,0])))


def report(old,servo,y):
    train,test = stats(y[:46]),stats(y[46:])
    best = int(np.argmax(np.subtract(train['legal'],train['lost'])))
    return dict(train=train,test=test,best=best,original=stats(old),refreshed=stats(y[:,:8]),
        servo=stats(servo),disagreements=(old!=y[:,:8]).sum(0).tolist(),
        changes=(servo!=y).sum(0).tolist(),support=test['cover']>=10,
        passed=test['legal'][best]>=test['legal'][0]+2 and test['lost'][best]<=1)


def run(slot):
    for plan in (PLAN,T.T.PLAN,R.PLAN):
        assert all(_hash(Path(f))==h for f,h in _read(plan)['pins'].items())
    prior = _read(T.ROOT/'summary.json')['rows']+_read(R.Z.ROOT/'options.json')['rows']
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim,arm = P.T.motor('prior'),P.cache._env(a).engine.predict,V.R.Arm()
    rows,feedback = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for item in items(m):
            r,pt,w,c,l = item
            ticks = w['ticks'][:7]
            x = ticks[0]['x']
            if D.B.family(x)=='other':
                continue
            assert r['prefix']==prior[len(rows)]['prefix']
            z,h,first = R.measure(a,sim,m,item,moves(x))
            k = r['k'] if 'k' in r else r['leg']
            check = R.check(pt,k,z,h,0) if r['touched'] else None
            if check:
                assert max(check['exit'],check['joints'])<1.e-7, (r['launch'],check)
            v = V.features(ticks,arm)
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],release=V.A.R.finger(pt['shot']),
                leg=k,panel=r['panel'],family=r['family'],history=v['history'].tolist(),
                snapshot=v['snapshot'].tolist(),check=check))
            feedback.append(dict(servo=first['legal'],legal=z['legal'],exit=z['exit'],approach=z['approach']))
            if len(rows)%10==0:
                print(len(rows),round(process_time()-start,1),flush=True)
    assert len(rows)==85
    for key in ('launch','release'):
        assert {r[key] for r in rows[:46]}.isdisjoint(r[key] for r in rows[46:])
    d = {k:np.array([r[k] for r in feedback]) for k in feedback[0]}
    old = np.array([r['legal'] for r in prior])
    np.savez_compressed(DATA,old=old,**d)
    s = report(old,d['servo'],d['legal'])
    _write(ROOT/'summary.json',dict(rows=rows,protocol=_hash(PLAN),data=_hash(DATA),
                                   cpu=process_time()-start,**s))
    print(s)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
