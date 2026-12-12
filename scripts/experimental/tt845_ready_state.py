"""How much authority remains in the twelve controls before the stroke cue?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np
from scipy.optimize import lsq_linear
from . import tt750_signed_height as T, tt809_early_intercept as E, tt830_low_sighting as L
from .tt4_transfer_trial import _read,_write,_hash

U,B,D = E.A.U,T.F.B,E.D
ROOT = Path('artifacts/tt845_ready_state')
PLAN = ROOT/'protocol.json'
WEIGHT = np.repeat([1.,4.,.65],5)
ROLES = ('original','goal','away')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (T,B,E,E.A,D,L,U,U.R,U.E,U.E.D.T.fast)]
    files += [Path(__file__),T.MODEL,D.PLAN,E.H.MODEL,L.PLAN,U.E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Exploratory diagnosis. Early yaw lag association in wide lateral '
        'shots. TT830 historical lateral first 30 per point, ordinary visible '
        '+10 with absolute projected x >28 cm. Census 22 faults among 150. '
        'Use TT653 differential dynamics to change 12 pre-cue commands toward '
        'median posture, velocity and lag of five closest successful +10 flights '
        'from other games. Compare original and reflected goal. All five axes. '
        'Replay nominal arm from two warmup ticks, standard rolling TT806 '
        'finish with empty timing memory. Grant future sight and achieved state '
        'to the diagnostic only. Score all eligible paid controls.',
        gate='For causal training require >=6 net rehearsal saves vs original, '
        '<=2 losses, beat reflected goal, >=85% original label agreement and '
        '>=25% reduction in median weighted goal error. Report native fault '
        'intersection. No claims about live play.'))


def collect():
    for n,group in enumerate(_read(L.PLAN)['sources']):
        for i,f in enumerate(group):
            for j,p in enumerate(_read(Path(f))['points']):
                if p['card']['exposure']!='lateral':
                    continue
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    e = c['eligibility']
                    if not e or e.get('slow') or k>=30:
                        continue
                    h = w['pre']+w['ticks'][:11]
                    key = L.view(h[-1]['x'])
                    if key is None or abs(key[1])<=.28:
                        continue
                    assert len(h)==25
                    u = np.array(p['actions'][w['t']-12:w['t']])
                    s = B.body(h[14]['q'],h[13]['q'],h[14]['ref'])
                    yield (n,i,j,k),h,u,c['legal'],s,key/[2.,.036,.055,.68,.52,1.]


def op(stride):
    with np.load(T.MODEL) as f:
        a,b = B.dynamics(f['w'])
    return np.hstack([np.linalg.matrix_power(a,j)@(b*stride[:5]) for j in reversed(range(12))])


def adjust(u,mat,delta):
    v = np.clip(u[:,:5].ravel(),-.8,.8)
    r = lsq_linear(np.vstack([mat*WEIGHT[:,None],.012*np.eye(60)]),
                   np.r_[delta*WEIGHT,np.zeros(60)],bounds=(-.8-v,.8-v),method='bvls')
    assert r.success
    return np.c_[(v+r.x).reshape(12,5),u[:,5]]


def grade(m,h,u,drives,goal):
    fast,g = U.E.D.T.fast,U.T.grader
    with patch.object(fast,'WARMUP',2):
        # Only the arm propagates here. TT639 needs a packet for initial
        # sync during camera gaps. Use the first sight for that call alone.
        warm = h[:3]
        if warm[2]['x'] is None:
            warm[2] = dict(warm[2],x=next(z['x'] for z in h if z['x'] is not None))
        fast.load_state(g,warm,2)
    e = g.engine
    stride,lo,hi = m.limits
    q,prev,ref = map(np.asarray,(h[2]['q'],h[1]['q'],h[2]['ref']))
    for j in range(2,24):
        if j==14:
            lag = np.linalg.norm((ref-q)[:5])
            velocity = np.linalg.norm((q-prev)[:5])
            error = np.linalg.norm(WEIGHT*(B.body(q,prev,ref)-goal))
        v = u[j-2] if j<14 else m.actor.act('optical',drives[j-14],q,prev,ref,m.limits)
        ref = np.clip(ref+stride*v,lo,hi)
        prev,q = q,U.R.propagate(e,ref)
        with patch.object(e,'propagate',lambda *_:None):
            y = h[j+1]['x']
            packet = None if y is None else fast.SimpleNamespace(time=(j+1)*e.twin.control_dt,bounced=False,
                                            advance=lambda _,x=np.array(y):(x[:3],x[3:]))
            e.observe(j+1,fast.SimpleNamespace(latest=packet),q,ref)
    assert e.sync()
    g.decision_tick = e.tick
    d = m.readout(D.C.Memory('carry'),h[-1]['x'],q,prev,ref,drives[10:])[0]
    y = U.E.grade(g,d[None],m.actor.gain,q,prev,ref,stride)[0]
    return [*y.tolist(),lag,velocity,error]



def stats(rows):
    y = np.array([v['out'] for v in rows])
    paid = np.array([r['paid'] for r in rows])
    hit = y[:,:,1].astype(bool)
    return dict(n=len(rows),actual=int(sum(paid)),agree=int(sum(paid==hit[:,0])),
        legal=hit.sum(0).tolist(),lost=(hit[:,:1]&~hit).sum(0).tolist(),
        saved=(~hit[:,:1]&hit).sum(0).tolist(),fixed=(~hit[:,:1]&hit&~paid[:,None]).sum(0).tolist(),
        error=np.median(y[:,:,5],0).tolist())


def run():
    for f in (PLAN,L.PLAN):
        assert all(_hash(Path(p))==v for p,v in _read(f)['pins'].items())
    U.E.F.compiled()
    U.init()
    start = process_time()
    m = D.Motor()
    mat = op(m.limits[0])
    cases = list(collect())
    rows = []
    for idx,h,u,paid,s,key in cases:
        near = sorted((np.linalg.norm(key-y),i) for i,(k,_,_,ok,_,y) in enumerate(cases)
                      if ok and k[:2]!=idx[:2])[:5]
        goal = np.median([cases[i][4] for _,i in near],axis=0)
        drives = E.A.drive(m,h)
        out = [grade(m,h,v,drives,goal) for v in (u,adjust(u,mat,goal-s),adjust(u,mat,s-goal))]
        rows.append(dict(idx=idx,paid=paid,out=out,neighbors=[cases[i][0] for _,i in near]))
    s = stats(rows)
    a,b,c = s['legal']
    ok = b>=a+6 and b>c and s['lost'][1]<=2 and s['agree']>=.85*s['n'] and s['error'][1]<=.75*s['error'][0]
    print(s,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=s,advance=ok,
                                   rows=rows,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
