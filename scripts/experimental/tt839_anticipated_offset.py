"""Anticipate where the later strike will cross from its earlier public errors."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt838_affine_bias as A, tt809_early_intercept as E
from .tt4_transfer_trial import _read,_write,_hash

L,T,D = A.L,A.T,A.D
ROOT = Path('artifacts/tt839_anticipated_offset')
PLAN = ROOT/'protocol.json'
ROLES = ('raw','reset','wins','faults','locked','no_bias','carry')
THRESH = .070


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(A.ROOT/'summary.json')
    assert s['choice'] is None
    files = [Path(m.__file__) for m in (A,L,T,D,E,E.E,E.H.C,E.R.T)]
    files += [Path(__file__),A.PLAN,A.ROOT/'summary.json',L.PLAN,T.BANK,E.H.MODEL]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT838 shift was common even on successful shots. No hard bias '
        'trigger. Instead train sequentially to anticipate the signed error '
        'of a full rolling stroke. Use the +6 sighting, the current encoder '
        'and stroke forecast, and TT838 readout bias as features. At +10 '
        'measure the predicted tangential error after all ordinary direct '
        'adjustments. Update after award. No future sighting or native '
        'state in the prediction. First 30 attempts per historical game. '
        'Compare TT809 geometric forecast, reset, one-sided, locked and '
        'same model without bias. Pre-existing TT802 threshold of 70 mm.',
        gate='On the three later rosters, carry must flag at least ten '
        'actual mistakes including >=5 lateral and a majority of failures '
        'with +10 radius >=70 mm. Require <=60 alerts, mean vector error '
        'below reset and geometric, positive error direction on >=80% of '
        'flagged failures. For incremental bias credit require lower error '
        'than no_bias on failures. No changes to TT838 threshold.'))


class Learn:
    def __init__(self):
        self.a = None

    def predict(self,x,off):
        if self.a is None:
            self.a = np.eye(len(x))/6.
            self.a[0,0] = 1.
            self.b = np.zeros((len(x),3))
        return off+x@self.b

    def update(self,x,residual,paid):
        v = self.a@x
        g = v/((1. if paid else .25)+v@x)
        self.b += np.outer(g,np.clip(residual,-.075,.075))
        self.a -= np.outer(g,v)


def forecast(m,donors,x,q,prev,ref):
    _,_,z,off,_ = E.preview(m,x,q,prev,ref)
    k = L.view(x)
    bias = A.bias(m.policy.policy[6],donors,x)
    a = np.r_[off/.05,(k-[10.,0,1.06,0,-3.7,0])/[3.,.2,.07,.8,.5,.7],
              z[5],z[7],z[11:14]]
    b = np.r_[1.,a,a*a,np.linalg.norm(off)/.05]
    u = np.r_[bias/.03,bias*abs(bias)/.0009]
    return off,np.clip(np.r_[b,u],-4.,4.)


def stream():
    m = D.Motor()
    donors = A.donors(6)
    models = {key:Learn() for key in ROLES[1:]}
    for n,group in enumerate(_read(L.PLAN)['sources']):
        for i,f in enumerate(group):
            models['reset'] = Learn()
            for j,p in enumerate(_read(Path(f))['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    e = c['eligibility']
                    if not e or e.get('slow') or p['opening_count']+k>=30:
                        continue
                    h = w['ticks']
                    if any(L.view(h[b]['x']) is None for b in (6,10)):
                        continue
                    a,b = h[5:7]
                    off,u = forecast(m,donors,b['x'],b['q'],a['q'],b['ref'])
                    pred = [off]
                    for key,model in models.items():
                        pred.append(model.predict(u[:-4] if key=='no_bias' else u,off))
                    a,b = h[9:11]
                    x,body = b['x'],(b['q'],a['q'],b['ref'])
                    d,note = m.readout(D.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
                    assert note=={k:v for k,v in e.items() if k!='clock'}
                    target = D.N.W.feature(m,x,*body,d)[2]
                    paid = c['legal']
                    for idx,(key,model) in enumerate(models.items(),1):
                        if key=='wins' and not paid or key=='faults' and paid or key=='locked' and n:
                            continue
                        model.update(u[:-4] if key=='no_bias' else u,target-pred[idx],paid)
                    yield dict(n=n,i=i,j=j,k=k,first=k+p['opening_count']==0,lateral=p['card']['exposure']=='lateral',
                        paid=paid,pred=np.stack(pred).tolist(),target=target.tolist())


def stats(rows):
    s = {}
    y = np.array([v['target'] for v in rows])
    fault = np.array([not v['paid'] for v in rows])
    risk = (np.linalg.norm(y,axis=1)>=THRESH)&fault
    lat = np.array([v['lateral'] for v in rows])
    for i,role in enumerate(ROLES):
        z = np.array([v['pred'][i] for v in rows])
        err = np.linalg.norm(y-z,axis=1)
        alert = np.linalg.norm(z,axis=1)>=THRESH
        same = np.sum(y*z,axis=1)>0
        s[role] = dict(n=int(sum(alert)),miss=int(sum(alert&fault)),edge=int(sum(alert&risk)),
            lat=int(sum(alert&lat&fault)),same=int(sum(alert&fault&same)),error=float(err.mean()),
            failed=float(err[fault].mean()))
    return dict(scores=s,n=len(y),miss=int(sum(fault)),risk=int(sum(risk)))


def run():
    for f in (PLAN,L.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    rows = list(stream())
    held = stats([r for r in rows if r['n']])
    s = held['scores']
    a = s['carry']
    ok = (a['n']<=60 and a['miss']>=10 and a['lat']>=5 and a['edge']*2>held['risk']
          and a['same']>=.8*a['miss'] and a['error']<min(s[k]['error'] for k in ('raw','reset')))
    print(held,ok)
    _write(ROOT/'rows.json.gz',rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=_hash(ROOT/'rows.json.gz'),held=held,
        n=len(rows),advance=ok,bias=a['failed']<s['no_bias']['failed'],cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
