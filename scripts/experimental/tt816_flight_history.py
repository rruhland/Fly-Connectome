"""Forecast depth with the observed motion on both sides of the table bounce."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt815_actual_workspace as W, tt808_flight_margin as B, tt801_flight_classes as Y
from .tt4_transfer_trial import _read,_write,_hash

D = W.R.D
ROOT = Path('artifacts/tt816_flight_history')
PLAN = ROOT/'protocol.json'
ROLES = ('physical','instant','reset','paid','fault','lock','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = W.ROOT/'summary.json'
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
        for f in [src,Path(__file__),Path(B.__file__),Path(Y.__file__),Path(D.__file__),B.H.MODEL]},
        method='TT806 and TT811 historical ordinary drives in order. Previous '
        'outcomes inspected. Exclude forecast radius >=70 mm from depth test. '
        'Predict landing at +10. History includes camera change over fixed intervals '
        'through +10 around table bounce. Public target from earliest approaching-net '
        'departure, extrapolating with drag, clipped by success or failure. No update '
        'when outgoing not seen or deflected steeply downwards. Compare carried '
        'inverse covariance update, one-sided updates, reset, locked after TT775, '
        'same update without optical history, and physical estimate. Actual reason '
        'used only to assess directed depth errors. No deployment or fresh credit.',
        gate='On TT783/786/811 jointly top 2% by distance to center must direct '
        '>=40% of short and long errors, >=3 more than both physical and reset, '
        '>=2 more than instant to justify full history. Require lower visible MAE '
        'than reset and instant. Compare fixed threshold and separate TT811. '
        'Stop history if it fails.'))


def flight(x):
    vx,vy,vz = x[3:]
    t = (vz+np.sqrt(max(0.,vz*vz+19.62*(x[2]-.78))))/9.81
    return x[1]+vy*t/(1.+.055*vy*t)


def target(packets,paid):
    for _,x in packets:
        if -1.34<=x[1]<=-.25 and x[4]>1.75 and x[2]>.82 and x[5]>-.7:
            y = flight(x)
            if not paid:
                y = min(y,.05) if y<.7 else max(y,1.45)
            return float(np.clip(y,0. if paid else -.3,1.37 if paid else 1.8))


def optical(history):
    # Fixed camera differences expose velocity change at bounce and residual acceleration.
    now = np.asarray(history[-1])
    z = [(now-[0,-1.16,1.,0,-3.6,.65])/[.2,.1,.08,.7,.6,.7]]
    for j in (3,6,12,20,24):
        a = history[-1-j]
        if a is None or a[4]>=-.85:
            z.append(np.zeros(6))
            continue
        t = j/60.
        f = np.array(a[:3])+t*np.array(a[3:])-now[:3]
        f[2] -= 4.905*t*t
        r = np.array(a[3:])-now[3:]
        r[2] -= 9.81*t
        z.append(np.r_[f/[.015,.04,.1],r/[.1,.25,.8]])
    return np.clip(np.concatenate(z),-4,4)


class Readout:
    def __init__(self):
        self.inv = None

    def estimate(self,x):
        if self.inv is None:
            self.inv = np.eye(len(x))/24.
            self.inv[0,0] = .5
            self.w = np.zeros(len(x))
        return float(x@self.w)

    def learn(self,x,err,paid):
        p = self.inv@x
        k = p/((1. if paid else .25)+x@p)
        self.w += k*err
        self.inv -= np.outer(k,p)


def cases():
    m = D.Motor()
    models = {key:Readout() for key in ROLES[1:]}
    for name in W.NAMES:
        for i in range(24):
            _,g = W.R.source(name,i)
            models['reset'] = Readout()
            for j,p in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    e = c['eligibility']
                    if not e or e.get('slow'):
                        continue
                    a,b = w['ticks'][9:11]
                    x,body = b['x'],(b['q'],a['q'],b['ref'])
                    d,note = m.readout(D.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
                    assert note=={key:v for key,v in e.items() if key!='clock'}
                    t,path,off,_ = D.N.W.feature(m,x,*body,d)
                    if np.linalg.norm(off)>=.07:
                        continue
                    z = B.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
                    base,u = B.estimate(x,z)
                    v = optical([q['x'] for q in w['pre']+w['ticks'][:11]])
                    inst = np.r_[u,v[:6]]
                    full = np.r_[u,v]
                    pred = [base]
                    for key,r in models.items():
                        pred.append(base+r.estimate(inst if key=='instant' else full))
                    paid = c['legal']
                    visible = target(w.get('outgoing',[]),paid)
                    if visible is not None:
                        for h,(key,r) in enumerate(models.items(),1):
                            if key=='paid' and not paid or key=='fault' and paid or key=='lock' and name!=W.NAMES[0]:
                                continue
                            r.learn(inst if key=='instant' else full,visible-pred[h],paid)
                    yield dict(panel=name,i=i,j=j,k=k,actual=Y.diagnosis(p,w,paid),pred=pred,y=visible)


def stats(rows):
    pred = np.array([r['pred'] for r in rows])
    y = np.array([r['actual'] for r in rows])
    target = np.array([r['y'] if r['y'] is not None else np.nan for r in rows])
    s = dict(n=len(y),labels=np.bincount(y,minlength=4).tolist(),visible=int(sum(np.isfinite(target))))
    for j,key in enumerate(ROLES):
        x = pred[:,j]
        top = np.argsort(-abs(x-.77))[:round(.02*len(x))]
        good = np.where(x>.77,3,2)==y
        flag = (x<.23)|(x>1.31)
        s[key] = dict(directed=int(sum(good[top])),alerts=int(sum(flag)),right=int(sum(good&flag)),
                      mae=float(np.nanmean(abs(x-target))))
    return s


def run():
    for f in (PLAN,W.ROOT/'summary.json'):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    rows = list(cases())
    panels = {n:stats([r for r in rows if r['panel']==n]) for n in W.NAMES}
    s = stats([r for r in rows if r['panel']!=W.NAMES[0]])
    t = s['carry']
    ok = (t['directed']>=max(.4*sum(s['labels'][2:]),s['physical']['directed']+3,
        s['reset']['directed']+3,s['instant']['directed']+2) and t['mae']<min(s[k]['mae'] for k in ('reset','instant')))
    print(s,ok)
    _write(ROOT/'rows.json.gz',rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),held=s,panels=panels,advance=ok,
        digest=_hash(ROOT/'rows.json.gz'),cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
