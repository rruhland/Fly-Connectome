"""Calibrate 20-control public rehearsal for high arrivals and try repair in training."""
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt913_high_errors as X, tt666_active_demonstrations as A
from .tt4_transfer_trial import _read,_write,_hash

V,D = X.V,X.V.U.D
U,F = D.U,A.F
P = F.P
ROOT = Path('artifacts/tt915_high_rehearsal')
PLAN = ROOT/'protocol.json'
SEED = 915121226


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and not _read(X.ROOT/'summary.json')['advance']
    pins = _read(X.PLAN)['pins']
    files = [Path(m.__file__) for m in (A,F,F.native,P,D,D.F.B,U,D.U.R,D.U.E.D.T.fast,X)]
    files += [Path(__file__),F.CPP,V.ROOT/'summary.json',X.PLAN,X.ROOT/'summary.json']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,seed=SEED,
        method='Full twenty-control TT656 joint feedback rehearsal from '
        'public +10 camera and body for all TT910 paired high cues. '
        'Reconstruct a training anchor from actual controls and encoders. '
        'No actual simulator trajectory, spin or contact in the rehearsal. '
        'Compare with the original native legal awards. For each fault '
        'fit three low-frequency coefficients per joint using three rounds '
        'of 32 candidates in a separate nominal model. Challenge the top '
        'eight with TT666 observation offsets. Original outcomes and '
        'TT913 failures known. Neither anchor nor search deployable.',
        gate='Require >=16/19 agreement, >=5/7 correct faults and >=10/12 '
        'correct wins before search. Seek >=4 nominal recoveries across '
        'all three sensor settings to justify native demonstration trials. '
        'Stop after these settings.'))


@lru_cache(maxsize=1)
def compiled():
    # The same TT656 servo loop with parameters after 20x6 rather than 10x6.
    initial = F.INITIAL.replace('frames * 6 + 60','frames * 6 + 120')
    feedback = F.FEEDBACK.replace('t < 10','t < 20')
    assert initial!=F.INITIAL and feedback!=F.FEEDBACK
    with patch.multiple(F,INITIAL=initial,FEEDBACK=feedback):
        return F.compiled.__wrapped__()


def grade(grader,drives,gain,q,prev,ref,stride,trace=False):
    sim = grader.engine.predict
    n = len(drives)
    assert drives.shape==(n,20,5) and gain.shape==(5,15)
    params = np.r_[q[:5],prev[:5],ref[:5],stride[:5],gain.ravel()]
    frames = P.HORIZON+P.TAIL
    buf = np.zeros((n,frames,6))
    buf[:,:20,:5] = drives
    buf.reshape(n,-1)[:,120:120+len(params)] = params
    feedback = np.zeros((n,9))
    record = np.full((n,frames,17),np.nan) if trace else None
    with patch.object(sim,'trial',compiled()):
        _,y = sim.trajectories(buf,P.AIM,P.HORIZON*P.DT,feedback=feedback,traces=record)
    loss,ok = P.cost(y,feedback)
    assert np.isfinite(loss).all()
    return np.column_stack([loss,ok,np.where(ok,y[:,7]-abs(y[:,6]),0.)]),record


def samples():
    for i,k,paid in _read(V.ROOT/'summary.json')['results']['paired']['cues']:
        pt = _read(V.path('paired',i))['point']
        w = pt['windows'][k]
        yield dict(i=i,k=k,paid=paid),w,pt['actions'][w['t']+10:w['t']+30]


def prepare(m,w,tape):
    h = w['pre']+w['ticks'][:11]
    assert len(h)==25 and V.U.L.high(h[-1]['x'])
    U.E.D.T.fast.load_state(U.T.grader,h,24)
    q,prev,ref = map(np.array,(h[-1]['q'],h[-2]['q'],h[-1]['ref']))
    d = []
    for j,v in enumerate(w['ticks'][10:30],10):
        body = D.F.B.body(v['q'],w['ticks'][j-1]['q'],v['ref'])
        d.append(np.asarray(tape[j-10][:5])+m.actor.gain@body)
    return np.stack(d),(U.T.grader,m.actor.gain,q,prev,ref,m.limits[0])


def check_trace(m,d,args):
    grader,gain,q,prev,ref,stride = args
    grades,trace = grade(grader,d[None],gain,q,prev,ref,stride,True)
    _,lo,hi = m.limits
    count = 0
    for j,b in enumerate(trace[0,:20]):
        if not np.isfinite(b).all():
            break
        now = b[6:11] if j else q
        u = m.actor.act('optical',d[j],now,prev,ref,m.limits)
        ref = np.clip(ref+stride*u,lo,hi)
        np.testing.assert_allclose(ref,b[11:17],atol=1.e-9,rtol=0.)
        prev = now
        count += 1
    return grades[0],count


def search(d,args,rng):
    grader = args[0]
    def trial(drives):
        return grade(grader,drives,*args[1:])[0]
    basis = np.cos(np.outer((np.arange(20)+.5)*np.pi/20,np.arange(3)))
    center = np.zeros((3,5))
    spread = np.full_like(center,.09)
    record = []
    for _ in range(3):
        noise = rng.normal(size=(16,3,5))*spread
        z = center+np.vstack([noise,-noise])
        drives = d+basis@z
        scores = trial(drives)
        rank = A.rank(*scores.T)
        elite = z[np.argsort(rank)[:6]]
        center = elite.mean(axis=0)
        spread = np.maximum(.015,elite.std(axis=0))
        record.extend(zip(rank,drives))
    best = np.stack([d]+[v for _,v in sorted(record,key=lambda t:t[0])[:8]])
    grades = [trial(best)]
    twin = grader.engine.twin
    ball,vel = twin.ball.copy(),twin.velocity.copy()
    spin = twin.data.qvel[twin._ball_dof+3:twin._ball_dof+6]
    prior = spin.copy()
    try:
        for sign in (-1.,1.):
            twin.ball[:] = ball+sign*A.OFFSET[:3]
            twin.velocity[:] = vel+sign*A.OFFSET[3:]
            spin[:] = prior+[16.+17.*sign,0.,0.]
            grades.append(trial(best))
    finally:
        twin.ball[:],twin.velocity[:],spin[:] = ball,vel,prior
    scores = np.stack(grades)
    j = A.choose(scores)
    return dict(index=j,drive=best[j].tolist(),grades=scores.tolist(),
                robust=bool(j and np.all(scores[:,j,1])))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    compiled()
    U.init()
    now = process_time()
    m = V.motor('paired')
    rows = []
    for r,w,tape in samples():
        d,args = prepare(m,w,tape)
        g,n = check_trace(m,d,args)
        rows.append(dict(r,original=g.tolist(),agree=bool(g[1])==r['paid'],checked=n))
    good,bad = [sum(v['agree'] for v in rows if v['paid']==y) for y in (True,False)]
    print(good,bad,sum(v['checked'] for v in rows),flush=True)
    ok = good+bad>=16 and good>=10 and bad>=5
    if ok:
        for i,(r,w,tape) in enumerate(samples()):
            if not r['paid']:
                d,args = prepare(m,w,tape)
                z = rows[i]['repair'] = search(d,args,np.random.default_rng(SEED+i))
                print(i,z['robust'],round(process_time()-now,1),flush=True)
    saves = sum(r.get('repair',{}).get('robust',False) for r in rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,correct=[good,bad],
        saves=saves,advance=saves>=4,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
