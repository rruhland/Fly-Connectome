"""Learn how the flat-face velocity estimate maps to visible flight length."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt803_intercept_response as R, tt762_visual_consequence as V
from .tt4_transfer_trial import _read,_write,_hash

M,E,C,H,F = R.M,R.E,R.C,R.H,R.T.F
ROOT = Path('artifacts/tt808_flight_margin')
PLAN = ROOT/'protocol.json'
ROLES = ('range','flight','reset','paid','fault','locked','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (R,F,M,C,E,H,H.C,V)]
    files += [Path(__file__),E.PLAN,F.PLAN,F.ROOT/'summary.json',F.ROOT/'rows.json.gz']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT788 ordinary drives below 70 mm anticipated radius. '
        'Use predicted contact height and position, estimated velocity and coarse '
        'drag to predict length. Learn a residual toward later outgoing optical depth. '
        'Use native win or loss only as the public award. For misses add a weak '
        'signed constraint outside the table end or short of net, based on the '
        'original ballistic forecast. Shrink outliers. Compare one-sided updates, '
        'reset, frozen, raw distance and geometric estimate. Raw range distributions '
        'and TT801 error types inspected. Diagnostic labels and held ranks never in '
        'learner. Seek useful depth warnings on ordinary strokes outside rim alerts.',
        gate='On TT783 plus TT786 seek >=9 correct depth faults among top 2% risk, '
        '>=2 above original range and reset, cheaper visible MAE than reset and '
        'no fewer correct flags than wins alone. Also >=6 correct among all predictions '
        'outside [.23,1.31], >=10% precision there. If fails stop before replay.'))


def estimate(x,z):
    # First-order horizontal range loss grows with flight length.
    t = z[0]
    y = x[1]+x[4]*t
    height = x[2]+x[5]*t-4.905*t*t
    vx,vy,vz = z[18:21]
    time = (vz+np.sqrt(max(0.,vz*vz+19.62*(height-.78))))/9.81
    distance = vy*time
    flight = y+distance/(1.+.055*max(0.,distance))
    f = np.r_[(x[2]-1.)/.1,(height-1.)/.1,(y+1.53)/.1,(t-.1)/.04,
              z[1:4]/.05,z[4]/.05,z[5],z[7],z[8:11]*.2,z[11:14],vx,vy-4.,vz-3.]
    u = np.clip(np.r_[1.,f,f*f],-4.,4.)
    return float(flight),u


class Margin:
    def __init__(self):
        self.a = self.b = None

    def read(self,base,u):
        return base if self.a is None else float(base+u@np.linalg.solve(self.a,self.b))

    def update(self,base,u,y,paid):
        if paid and y is None:
            return
        if self.a is None:
            self.a = np.eye(len(u))*15.
            self.a[0,0] = 2.
            self.b = np.zeros(len(u))
        if not paid:
            edge = 1.55 if base>.70 else -.05
            if y is None:
                y = edge
            else:
                y = max(y,edge) if base>.70 else min(y,edge)
        w = 1. if paid else 3.
        self.a += w*np.outer(u,u)
        self.b += w*u*np.clip(y-base,-.7,.7)


def stream():
    models = {k:Margin() for k in ROLES}
    m = M.Motor()
    old = iter(_read(F.ROOT/'rows.json.gz'))
    for name in E.PANELS:
        for i in range(24):
            models['reset'] = Margin()
            z,g = E.game(name,i)
            for j,p in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if c['eligibility'].get('slow'):
                        continue
                    r = next(old)
                    assert (name,i,j,k)==tuple(r[v] for v in ('panel','i','j','k'))
                    if r['x'][0]>=70:
                        continue
                    a,b = w['ticks'][9:11]
                    x,body = b['x'],(b['q'],a['q'],b['ref'])
                    d,e = m.readout(C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
                    _,_,path = m.predict(x,*body,d)
                    hit = H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
                    base,u = estimate(x,hit)
                    pred = [.8*r['x'][2]-1.45]+[models[key].read(base,u) for key in ROLES[1:]]
                    target = V.target(w.get('outgoing',[]))
                    y = None if target is None else float(target[1])
                    paid = c['legal']
                    for key,s in models.items():
                        if key in ROLES[:2] or key=='locked' and name!=E.PANELS[0]:
                            continue
                        if (key=='paid' and not paid) or (key=='fault' and paid):
                            continue
                        s.update(base,u,y,paid)
                    yield dict(panel=name,i=i,j=j,k=k,actual=r['actual'],pred=pred,y=y,first=r['first'])
    assert next(old,None) is None


def stats(rows):
    p = np.array([r['pred'] for r in rows])
    y = np.array([r['actual'] for r in rows])
    target = np.array([r['y'] if r['y'] is not None else np.nan for r in rows])
    out = dict(n=len(y),labels=np.bincount(y,minlength=4).tolist(),visible=int(sum(np.isfinite(target))))
    for j,key in enumerate(ROLES):
        d = p[:,j]
        correct = np.where(d>.77,3,2)==y
        risk = abs(d-.77)
        active = risk>.54
        top = np.argsort(-risk)[:round(.02*len(y))]
        out[key] = dict(mae=float(np.nanmean(abs(d-target))),top=int(sum(correct[top])),
                        n=int(sum(active)),correct=int(sum(correct&active)),
                        short=int(sum(correct&(y==2)&active)),long=int(sum(correct&(y==3)&active)))
    return out


def run():
    for f in (E.PLAN,PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    rows = list(stream())
    s = stats([r for r in rows if r['panel']!=E.PANELS[0]])
    panels = {k:stats([r for r in rows if r['panel']==k]) for k in E.PANELS}
    a = s['carry']
    advance = (a['top']>=max(9,s['range']['top']+2,s['reset']['top']+2,s['paid']['top'])
        and a['mae']<s['reset']['mae'] and a['correct']>=max(6,.10*a['n']))
    print(s,advance)
    _write(ROOT/'rows.json.gz',rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),held=s,panels=panels,
          rows=_hash(ROOT/'rows.json.gz'),advance=advance,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
