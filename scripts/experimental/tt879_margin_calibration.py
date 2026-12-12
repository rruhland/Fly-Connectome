"""Calibrate the most restrictive apparent stroke margin from actual awards."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.special import ndtr
from . import tt876_high_departure as F, tt801_flight_classes as K
from .tt4_transfer_trial import _read,_write,_hash

D,H,X = F.D,F.H,F.D.X
ROOT = Path('artifacts/tt879_margin_calibration')
PLAN = ROOT/'protocol.json'
ROLES = ('physical','prior','reset','cold','wins','faults','locked','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    train = [X.M.path(n,i,'trio') for n in range(4) for i in X.M.indices(4)]
    train += [X.path(n,i,'trio') for n in range(2) for i in range(12)]
    p = _read(D.PLAN)
    test = [D.path(n,i) for n in range(4) for i in D.INDICES]
    files = [Path(m.__file__) for m in (D,X,X.M,H,H.B,H.B.H.C,H.D.N.W,K)]
    files += [Path(__file__),D.PLAN,D.ROOT/'summary.json',X.PLAN,X.M.PLAN,H.B.H.MODEL,*train,*test]
    files += [Path(p['groups'][n][i]) for n in range(4) for i in D.INDICES]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,files=list(map(str,train+test)),n=len(train),
        method='At +10, estimate the narrowest of radial contact, net clearance '
        'and long or short landing margins scaled by 10 mm, 120 mm and 200 mm '
        'respectively. Calibrate binary arm failures using every ordinary public '
        'award, including invisible departures. Separate risk tables for the '
        'three implied correction directions. Train TT848 then TT850. Continue '
        'through TT865 in order. Actuation fixed. Frozen, cold, reset, positive '
        'and negative controls. Compare physical and original TT801 classifier. '
        'Native causes only for scoring, never feedback. Historical outcomes '
        'and some diagnostics on these games already known.',
        gate='On TT865 through return 30, for learning require lower log loss '
        'than reset, both one-sided, prior and physical. In the 5% most risky '
        'require >=2 more correctly directed faults than physical and reset, '
        'and >=1 more than TT801. For native response with any rule require '
        '>=8 correctly directed early faults at risk >=.25 with >=25% '
        'precision and at most 1 paid opening alerted. No tuning.'))


def predict(m,w,e):
    if not e or e.get('slow') or (e.get('route') or {}).get('use'):
        return
    m.policy.read(0,w['ticks'][0]['x'])
    a,b = w['ticks'][9:11]
    x,body = b['x'],(b['q'],a['q'],b['ref'])
    d,note = m.readout(D.J.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
    assert note=={k:v for k,v in e.items() if k not in ('route','clock')}
    _,path,off,rng = H.D.N.W.feature(m,x,*body,d)
    z = H.B.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
    net,depth = H.forecast(x,z),H.B.estimate(x,z)[0]
    width = x[0]+x[3]*(-1.53-x[1])/x[4]
    radius = np.linalg.norm(off)
    u = np.array([radius*1000,off[2]*1000,rng,abs(width),z[19],z[20]])
    margins = [(radius-.08)/.01,max((.9325-net)/.12,-depth/.20),(depth-1.37)/.20]
    return u,margins


class Risk:
    def __init__(self):
        self.centers = np.arange(-4.,4.01,.25)
        self.count = np.zeros((3,len(self.centers),2))

    def read(self,values):
        a = int(np.argmax(values))
        z = np.clip(values[a],-4,4)
        p = float(np.clip(ndtr(z),.001,.999))
        c = np.exp(-.5*((z-self.centers)/.5)**2)@self.count[a]
        return a+1,p,float((c[0]+3*p)/(c.sum()+3))

    def update(self,values,legal):
        a = int(np.argmax(values))
        b = int(np.argmin(np.abs(values[a]-self.centers)))
        self.count[a,b,int(legal)] += 1


def stream(p):
    old = _read(D.PLAN)
    m = X.M.Motor()
    baseline = K.Classes()
    tables = {k:Risk() for k in ROLES[2:]}
    for idx,file in enumerate(p['files']):
        t = idx-p['n']
        g = _read(Path(file))
        if t>=0:
            n,i = t//8,D.INDICES[t%8]
            g = g['physical'] or _read(Path(old['groups'][n][i]))
        elif 'live' in g:
            g = g['live']
        tables['reset'] = Risk()
        for j,pt in enumerate(g['points']):
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                result = predict(m,w,c['eligibility'])
                if result is None:
                    continue
                u,v = result
                labels = baseline.predict(u)
                action,raw,_ = tables['carry'].read(v)
                risk = dict(physical=raw,prior=float(1-labels[0]))
                for name,table in tables.items():
                    risk[name] = table.read(v)[2]
                y = c['legal']
                yield dict(game=t,j=j,k=k,position=pt['opening_count']+k,legal=y,
                    cause=K.diagnosis(pt,w,y),margins=v,action=action,prior=int(labels[1:].argmax()+1),risk=risk)
                for name,table in tables.items():
                    if ((t<0 and name in ('reset','cold')) or (t>=0 and name=='locked')
                        or (name=='wins' and not y) or (name=='faults' and y)):
                        continue
                    table.update(v,y)


def score(rows,role):
    p = np.array([r['risk'][role] for r in rows])
    y = np.array([not r['legal'] for r in rows])
    correct = np.array([r['cause']==r['prior' if role=='prior' else 'action'] for r in rows])
    openings = np.array([r['position']==0 for r in rows])
    alert = p>=.25
    top = np.argsort(-p,kind='stable')[:round(.05*len(p))]
    loss = -np.log(np.maximum(np.where(y,p,1-p),1.e-8)).mean()
    ok = (correct[alert].sum()>=max(8,.25*alert.sum()) and (alert&openings&~y).sum()<=1)
    return dict(n=len(p),faults=int(y.sum()),loss=float(loss),top=int(correct[top].sum()),
        found=int(y[top].sum()),alert=int(alert.sum()),directed=int(correct[alert].sum()),
        paid_open=int((alert&openings&~y).sum()),response=bool(ok))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    now = process_time()
    all_rows = list(stream(p))
    test = [r for r in all_rows if r['game']>=0 and r['position']<30]
    s = {k:score(test,k) for k in ROLES}
    for k,a in s.items():
        print(k,a,flush=True)
    a = s['carry']
    learned = (all(a['loss']<s[k]['loss'] for k in ('reset','wins','faults','prior','physical'))
               and a['top']>=2+max(s[k]['top'] for k in ('reset','physical')) and a['top']>s['prior']['top'])
    f = ROOT/'rows.json.gz'
    _write(f,all_rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=_hash(f),total=len(all_rows),
        results=s,learned=learned,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
