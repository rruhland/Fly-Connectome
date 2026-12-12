"""Transfer between wings by learning a mirror transformation of feedback drives."""
from pathlib import Path
from multiprocessing import get_context
from time import process_time
import sys

import numpy as np
from scipy.optimize import least_squares
from . import tt807_achieved_offset as A, tt845_ready_state as R
from .tt4_transfer_trial import _read,_write,_hash

L,D,U,T,J = R.L,R.D,A.U,A.T,A.J
ROOT = Path('artifacts/tt846_wing_symmetry')
PLAN = ROOT/'protocol.json'
ROLES = ('original','mirror','projection','both')
SIGN = np.array([-1.,1.,1.,1.,-1.])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (L,L.V.W,D,A,A.R,T,T.Q,T.L,J,R.E.H.C.O,U.R)]
    files += [Path(__file__),L.PLAN,T.BANK,R.E.H.C.O.MAP,U.E.F.CPP,T.M.F.MODEL]
    files.extend(Path(g['file']) for g in T.M.F.check()['games'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT47 suggested yaw and roll sign. Relearn the offset using TT395 '
        'public optical paddle calibration and donor encoder traces. Mirror '
        'joint rates and body states before adding gains for the TT742 code. '
        'Double the donor set for ordinary local regression, or use projected '
        'ball coordinates with bounce handling, or both. Flag projected width '
        '>20 cm from first sighting. Historical TT830 ordinary first 30 per '
        'game, including compact controls. First 30 lateral counts by +10 '
        'width inspected. Same TT806 finish on every arm, nominal only.',
        gate='Require >=85% baseline agreement, >=6 net wins with <=3 lost '
        'including zero lost paid openings and >=4 real lateral failures '
        'recovered, positive in >=2 panels. Pick highest net then fewest '
        'losses. Claim symmetry advantage only beating matched unreflected '
        'control. No threshold or augmentation sweeps.'))


def calibrate(mapper,q):
    pts = q[::5,15]
    want = mapper.predict(pts)*[-1.,1.,1.,-1.,1.,1.]
    def diff(offset):
        y = mapper.predict(pts*SIGN+offset)
        y[:,3:] *= np.where((want[:,3:]*y[:,3:]).sum(1)>0,1.,-1.)[:,None]
        return y-want
    def objective(v):
        return (diff(np.array([v[0],0.,0.,0.,v[1]]))*[1,1,1,.10,.10,.10]).ravel()
    a,b = least_squares(objective,[0.,-1.44]).x
    shift = np.array([a,0.,0.,0.,b])
    x = q[1::5,15]
    e = mapper.predict(x*SIGN+shift)[:,:3]-mapper.predict(x)[:,:3]*[-1.,1.,1.]
    return shift,np.quantile(np.linalg.norm(e,axis=1),[.5,.9])


def bank(m):
    q,ref = [],[]
    for g in T.M.F.check()['games']:
        for h,t,*_ in T.M.F.D.E.T.examples(g):
            q.append([z['q'][:5] for z in h[t-11:t+10]])
            ref.append([z['ref'][:5] for z in h[t-10:t+11]])
    q,ref = np.array(q),np.array(ref)
    shift,err = calibrate(m.mapper,q)
    def encode(q,ref):
        body = np.concatenate([q[:,1:],np.diff(q,axis=1),ref[:,:-1]-q[:,1:]],axis=-1)
        return np.diff(ref,axis=1)/m.limits[0][:5]+body@m.actor.gain.T
    with np.load(T.BANK) as z:
        np.testing.assert_allclose(encode(q,ref),z['drives'],rtol=0,atol=1.e-10)
        y = T.Q.code(z['drives'])
        keys = z['x']
    yy = np.vstack([y,T.Q.code(encode(q*SIGN+shift,ref*SIGN+shift))])
    models = []
    for j,v in enumerate(keys.transpose(1,0,2)):
        raw = v*[.16,.31,.12,.88,.7,1.35]+[0,-1,.95,0,-3.7,0]
        proj = np.stack([L.V.W.key(x) for x in raw])
        models.append((J.Prior(np.vstack([v,v*[-1,1,1,-1,1,1]]),yy),J.Prior(proj,y),
                       J.Prior(np.vstack([proj,proj*[1,-1,1,-1,1,1]]),yy)))
    return models,shift,err


def cases():
    for n,group in enumerate(_read(L.PLAN)['sources']):
        for i,f in enumerate(group):
            for j,p in enumerate(_read(Path(f))['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    e = c['eligibility']
                    if not e or e.get('slow') or p['opening_count']+k>=30:
                        continue
                    h = w['pre']+w['ticks'][:11]
                    v = L.view(h[14]['x'])
                    if v is None or abs(v[1])<=.20:
                        continue
                    yield dict(panel=n,i=i,j=j,k=k,paid=c['legal'],first=p['opening_count']+k==0,
                               lateral=p['card']['exposure']=='lateral',width=float(v[1])),h


def moves(m,models,h):
    old = A.E.A.drive(m,h)
    out = []
    for j,(a,b,c) in enumerate(models):
        x = h[j+14]['x']
        z = L.V.W.key(x)
        d = T.Q.decode(np.stack([a.predict(T.L.key(x)),b.predict(z),c.predict(z)]))
        out.append(d[:,j:j+1 if j<10 else 20])
    return [old,*np.concatenate(out,axis=1)]


def grade(job):
    start = process_time()
    h,drives = job
    return [A.grade(motor,h,d) for d in drives],process_time()-start


def run():
    global motor
    for f in (PLAN,L.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    start = process_time()
    motor = D.Motor()
    models,shift,err = bank(motor)
    print(shift,err,flush=True)
    jobs = [(r,(h,moves(motor,models,h))) for r,h in cases()]
    prep = process_time()-start
    print(len(jobs),prep,flush=True)
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        scores = pool.map(grade,[v for r,v in jobs],chunksize=3)
    rows = [dict(r,grades=y) for (r,v),(y,_) in zip(jobs,scores,strict=True)]
    s = A.R.stats(rows)
    panels = [A.R.stats([r for r in rows if r['panel']==n]) for n in range(4)]
    def gate(i):
        return (s['agree']>=.85*s['n'] and s['legal'][i]>=s['legal'][0]+6 and s['lost'][i]<=3
                and s['lateral'][i]>=4 and not s['opening'][i]
                and sum(v['legal'][i]>v['legal'][0] for v in panels)>=2)
    ok = [i for i in range(1,4) if gate(i)]
    best = max(ok,key=lambda i:(s['legal'][i],-s['lost'][i])) if ok else None
    print(s,best)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=s,panels=panels,
        shift=shift.tolist(),error=err.tolist(),best=best,rows=rows,prep=prep,cpu=sum(t for y,t in scores)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
