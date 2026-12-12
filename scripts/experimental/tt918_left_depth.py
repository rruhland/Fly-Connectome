"""Learn a depth residual from earlier visible departures across left motor choices."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt911_left_feedback as Z, tt876_high_departure as A
from .tt4_transfer_trial import _read,_write,_hash

H,Q = A.H,Z.Q
ROOT = Path('artifacts/tt918_left_depth')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(Z.PLAN)
    files = [Path(__file__),ROOT/'first-protocol.json',Z.PLAN,Path(A.__file__),Path(H.__file__),Path(H.B.__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='All ordinary or TT822 left selection opportunities, '
        'excluding slow. Project signed active movement at +10 with TT808 '
        'using body and camera. Predict optical depth from previous '
        'first pre-net outgoing packets. Learn clipped residual by '
        'unit-ridge sequential least squares on normalized TT808 features, '
        'skill indicator and interactions. Fit from TT859 then TT864. '
        'Assess on TT877 prior and TT873 using only earlier lessons. '
        'Contrast physical estimate, locked prior, empty and continued. '
        'No contact or game facts enter predictions. Native failure labels '
        'are evaluation only. Historical terminal classes known.',
        gate='Favor continued adjustment for native trial only if >=5 '
        'long faults predicted beyond 1.37 m for <=3 paid alerts, plus '
        'lower absolute optical error than physical and cold. Report '
        'unchanged physical and frozen performance. No threshold scan.')
    _write(PLAN,p)


def target(w):
    for _,x in w.get('outgoing',[]):
        if x[1]<0 and x[4]>.85:
            t = (x[5]+np.sqrt(max(0.,x[5]**2+19.62*(x[2]-.78))))/9.81
            s = x[4]*t
            return float(x[1]+s/(1+.055*s))


def samples(groups):
    for n,group in enumerate(groups):
        for i,f in enumerate(group):
            z = _read(Path(f))
            for j,pt in enumerate(z.get('points',[z.get('point')])):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    e = c['eligibility'] or {}
                    if not e.get('route') or e.get('slow'):
                        continue
                    wing = bool(e['route']['use'])
                    fault = None if c['legal'] else pt['events'][-1].get('reason')
                    yield dict(n=n,i=i,j=j,k=k,paid=c['legal'],fault=fault,wing=wing),w


def feature(m,w,wing):
    a,b = w['ticks'][9:11]
    x = b['x']
    q,prev,ref = map(np.array,(b['q'],a['q'],b['ref']))
    if wing:
        d = m.wing.read(10,x)[:10]
    else:
        d,_ = m.readout(Q.E.J.C.Memory('carry'),x,q,prev,ref,m.policy.read(10,x)[0][10:])
    _,path,_,_ = Q.W.feature(m,x,q,prev,ref,d)
    z = H.B.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
    depth,f = H.B.estimate(x,z)
    f = f/np.linalg.norm(f)
    return depth,np.r_[1.,f,float(wing),f*int(wing)]


class Residual:
    def __init__(self):
        self.a = None

    def predict(self,d,f):
        if self.a is None:
            return d
        return float(d+f@np.linalg.solve(self.a,self.b))

    def add(self,d,f,y):
        if y is None:
            return
        if self.a is None:
            self.a = np.eye(len(f))
            self.b = np.zeros(len(f))
        self.a += np.outer(f,f)
        self.b += f*np.clip(y-d,-.5,.5)


def stats(rows):
    out = {}
    for name in ('physical','locked','cold','carry'):
        alarms = [r for r in rows if r[name]>1.37]
        out[name] = dict(long=sum(r['fault']=='long_past_endline' for r in alarms),
            paid=sum(r['paid'] for r in alarms),alerts=len(alarms),
            mae=float(np.mean([abs(r[name]-r['target']) for r in rows if r['target'] is not None])))
    a = out['carry']
    return dict(n=len(rows),visible=sum(r['target'] is not None for r in rows),
        long=sum(r['fault']=='long_past_endline' for r in rows),models=out,
        advance=a['long']>=5 and a['paid']<=3 and a['mae']<min(out[v]['mae'] for v in ('cold','physical')))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    now = process_time()
    m = Q.E.motor('carry')
    locked,cold,carry = Residual(),Residual(),Residual()
    rows = []
    for r,w in samples(p['groups']):
        d,f = feature(m,w,r['wing'])
        r.update(physical=d,locked=locked.predict(d,f),cold=cold.predict(d,f),carry=carry.predict(d,f))
        y = target(w)
        carry.add(d,f,y)
        (locked if r['n']<2 else cold).add(d,f,y)
        rows.append(dict(r,target=y))
    s = stats([r for r in rows if r['n']>=2])
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=s,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
