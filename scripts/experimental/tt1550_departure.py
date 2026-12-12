"""Practice two-stage joint strokes on the six TT1508 gaps."""
from pathlib import Path
from time import process_time
import numpy as np

from . import tt1508_all_replies as H
from .tt4_transfer_trial import _hash, _read, _write

P,D = H.C.P,H.C.D
ROOT = Path("artifacts/tt1550_departure")
DATA = ROOT / "lessons.npz"


def motion(x, ref, limits, coef, z):
    """Two reference knots, timed by the onset stereo packet only."""
    dt = (-1.53-x[1])/x[4]
    side = x[0]+x[3]*dt
    sign = 1 if side < 0 else -1
    pan = np.arctan2(abs(side),1.53+coef[1,0])
    center = np.pi/2 - np.arctan2(*coef[-2:,1][::-1])
    stride,lo,hi = limits[:,:5]
    eta = np.clip(round(60*dt),7,28)
    z = np.atleast_2d(z)
    nominal = [sign*pan,lo[1],lo[2]+.09,1.,center-sign*pan*.8]
    final = nominal+z[:,:5]*[.22*sign,.16,.23,.34,.25*sign]
    start = final+z[:,5:]*[.33*sign,.19,.23,.36,.28*sign]
    rate = np.zeros((len(z),32,5))
    target = np.broadcast_to(ref[:5],start.shape).copy()
    for i in range(eta+3):
        f = np.clip((i+1-.52*eta)/(.48*eta),0.,1.)
        goal = np.clip((1-f)*start+f*final,lo,hi)
        rate[:,i] = np.clip((goal-target)/stride,-.8,.8)
        target += rate[:,i]*stride
    return rate


def cost(z):
    a,f = z['approach'],z['exit']
    gap = np.linalg.norm(a[:,1:4]-a[:,4:7],axis=1)
    vx,vy,vz = f[:,2:5].T
    dt = (vz+np.sqrt(np.maximum(.01,vz*vz+19.62*(f[:,7]-.78))))/9.81
    land = f[:,5:7]+f[:,2:4]*(dt/(1+.09*dt*np.maximum(0,vy)))[:,None]
    error = np.linalg.norm(land-[0.,.73],axis=1)
    quality = error + .12*abs(vy-4.)+10*np.maximum(0,gap-.062)
    return np.where(z['legal'],quality-20,np.where(f[:,1]>0,quality,6+28*gap))


def cases(m):
    s = _read(H.ROOT/'summary.json')
    assert _hash(H.DATA)==s['data'] and _hash(H.PLAN)==s['protocol']
    with np.load(H.DATA) as archive:
        for i,r in enumerate(s['rows']):
            pt = D.read(Path(r['f']))['points'][r['j']]
            w = pt['windows'][r['k']]
            c = P.cache._Cut(archive['state'][i],archive['received'][i],D.args(w,m,0))
            yield r,pt,w,c,r['latch']


def practice(score,rng):
    avg,cov = np.zeros(10),np.eye(10)
    elite=None
    trials=[]
    for j in range(9):
        sample = rng.multivariate_normal(avg,cov,40)
        if elite is None:
            sample[0]=0
        else:
            sample[:len(elite)]=elite
        result = score(sample)
        v = cost(result)
        ix = np.argsort(v)
        elite = sample[ix[:6]]
        avg = elite.mean(0)
        cov = .22*cov+.78*np.cov(elite.T)+.02**2*np.eye(10)
        trials.append([int(sum(result['approach'][:,18])),int(sum(result['legal'])),round(float(v.min()),3)])
        if trials[-1][1]>=8: break
    return elite, trials


def gap(r):
    return not (r['paid'] or any(r['sequence']) or any(map(any,r['laws'])))


def early(a,m,pt,w,r):
    i = next(i for i,t in enumerate(w['pre']) if t['x'] and t['x'][1]<-.10 and t['x'][4]<-1.)
    offset = i-len(w['pre'])
    with H.C.L.O.S.enabled(a):
        end = H.C.C.B.L.prefix(a,pt,r['k'],offset)
        c = P.cache._Cut.capture(a,D.args(w,m,offset))
    return w['pre'][i],c,P.V.table_contact(pt['events'],end),offset


def lesson(score,seed):
    elite,trials = practice(score,np.random.default_rng(seed))
    perturb = np.random.default_rng(seed+100000).normal(0,.04,(8,10))
    programs = np.vstack([z+np.vstack([np.zeros(10),perturb]) for z in elite])
    ok = score(programs)['legal'].reshape(len(elite),-1)
    j = int(np.argmax(10*ok[:,0]+ok[:,1:].sum(1)))
    # Independently drawn perturbations after selecting the most reliable elite.
    hold = np.random.default_rng(seed+200000).normal(0,.04,(16,10))
    test = score(elite[j]+np.vstack([np.zeros(10),hold]))
    assert test['legal'][0]==ok[j,0]
    report = dict(seed=seed,trials=trials,index=j,legal=bool(ok[j,0]),
                  jitter=int(test['legal'][1:].sum()),exit=test['exit'][0,2:5].tolist())
    return report,elite[0],elite[j]


def run():
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor("prior"), P.cache._env(a).engine.predict
    coef = H.C.S.R.Arm().coef
    rows,bank = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in cases(m):
            if not gap(r):
                continue
            t = w['ticks'][0]
            offset = 0
            for retry in range(2):
                if retry:
                    t,c,latch,offset = early(a,m,pt,w,r)
                H.C.C.check(a,sim,r,pt,dict(w,t=w['t']+offset),c,latch)
                def score(z):
                    return D.score(a,sim,c,latch,motion(t['x'],t['ref'],m.limits,coef,z))
                report,original,chosen = lesson(score,1550000+r['launch'])
                rows.append(dict(launch=r['launch'],k=r['k'],prefix=r['prefix'],offset=offset,
                                 prior=bool(r['paid']),**report))
                bank.append(dict(x=t['x'],ref=t['ref'],q=t['q'],original=original,chosen=chosen,
                                 drives=motion(t['x'],t['ref'],m.limits,coef,[original,chosen])))
                print(r['launch'],offset,round(process_time()-start,2),report,flush=True)
                if report['legal']:
                    break
    np.savez_compressed(DATA,coef=coef,limits=m.limits,**{k:np.array([v[k] for v in bank]) for k in bank[0]})
    files = [Path(__file__),H.PLAN,H.DATA,H.ROOT/'summary.json',H.C.S.R.MODEL,DATA]
    _write(ROOT/'summary.json',dict(rows=rows,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))


if __name__=='__main__':
    run()
