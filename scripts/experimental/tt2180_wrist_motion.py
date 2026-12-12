"""Test transfer of a differential table motor model to the unannounced wrist drops."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2120_wrist_response as R
from .tt4_transfer_trial import _read,_write,_hash

T,E = R.T,R.E
ROOT = Path('artifacts/tt2180_wrist_motion')
PLAN = ROOT/'protocol.json'
ROLES = ('table','online','cold')
HORIZON = 4


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(T.__file__),Path(E.__file__),Path(R.__file__),T.MODEL,T.PLAN,E.PLAN,
             R.ROOT/'summary.json',T.F.ROOT/'survey.json',T.F.ROOT/'wrist.npz']
    files.extend(E.ROOT/f'{k}-carry.json.gz' for _,k in E.JOBS)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Public wrist-only TT2060 carrier histories with unannounced dynamics. '
        'Evaluate TT1970 encoder transfer before each transition and update by '
        'recursive least squares after observing the next joint readings. '
        'Initialize anew at each release. Compare frozen table, online from '
        'table, and same update from zero. Measure error predicting vertical '
        'blade speed from encoders at wrist reversals one and four commands out. '
        'Four-step response uses recorded commands as inputs and holds weights '
        'fixed from before the first command. No subsequent encoder input. '
        'Prediction only. No game or bounce survival credit.',
        gate='Require 20 percent lower median four-step absolute speed error '
        'vs frozen on reversals after the first two, with improvements on '
        'at least three of four releases. Test benefit of table experience by '
        'first two reversals vs cold at the same horizon.'))


class Response:
    def __init__(self,prior):
        self.w = prior.copy()
        self.p = np.diag(1/np.repeat([.15,.016,.03,.022],5)**2)
        self.start = None
        self.last = None

    def observe(self,q,ref,u):
        if self.start is None:
            self.start,self.last = q.copy(),q.copy()
        else:
            k = self.p@self.x
            gain = k/(1.+self.x@k)
            self.w += np.outer(gain,q-self.last-self.x@self.w)
            self.p -= np.outer(gain,k)
        self.x = np.r_[q-self.start,q-self.last,ref-q,u]
        self.last = q.copy()

    def predict(self,ref,commands,arm,w):
        q = self.last
        delta = self.x[5:10]
        for u in commands:
            delta = np.r_[q-self.start,delta,ref-q,u]@w
            prev,q = q,q+delta
            ref = ref+u
        return float(60*(arm.pose(q)[0,2]-arm.pose(prev)[0,2]))


def evaluate(d,nominal,lens):
    model,_ = R.replay(d,nominal,lens)
    arm = model.arm
    q = np.array([row[1][:5] for row in d['history']])
    r = np.array([row[2][:5] for row in d['history']])
    u = np.array(d['limits'])[0,:5]*np.array(d['trial']['actions'])[:,:5]
    np.testing.assert_allclose(np.diff(r,axis=0),u[:-1],atol=1.e-10)
    prior = arm.motion
    warm,cold = Response(prior),Response(prior*0)
    speed = 60*np.diff(np.array(model.memory)[:,2])
    hits = {int(h[0]):j for j,h in enumerate(model.hits,1)}
    out = []
    for i in range(len(q)-1):
        for est in (warm,cold):
            est.observe(q[i],r[i],u[i])
        for horizon in (1,HORIZON):
            end = i+horizon
            if end not in hits:
                continue
            pred = [warm.predict(r[i],u[i:end],arm,w) for w in (prior,warm.w,cold.w)]
            out.append(dict(tick=end,flight=hits[end],horizon=horizon,measured=float(speed[end-1]),
                            predicted=dict(zip(ROLES,pred,strict=True))))
    assert len(out)==2*len(hits)
    return out


def report():
    nominal = T.F.audit.survey(_read(T.F.ROOT/'survey.json'))
    lens = T.F.calibrate()['checkpoint']
    data = {k:evaluate(_read(E.ROOT/f'{k}-carry.json.gz'),nominal,lens) for _,k in E.JOBS}
    def error(rows,n,first):
        subset = [r for r in rows if r['horizon']==n and (r['flight']<=2)==first]
        return dict(n=len(subset),**{m:float(np.median([abs(r['predicted'][m]-r['measured'])
            for r in subset])) for m in ROLES})
    stats = {}
    for key,rows in [('all',sum(data.values(),[])),*data.items()]:
        stats[key] = {str(n):dict(early=error(rows,n,True),late=error(rows,n,False)) for n in (1,HORIZON)}
    early,late = (stats['all'][str(HORIZON)][k] for k in ('early','late'))
    improved = [k for k in data if (s:=stats[k][str(HORIZON)]['late'])['online']<s['table']]
    return dict(plan=_hash(PLAN),stats=stats,improved=improved,rows=data,
                passed=late['online']<=.8*late['table'] and len(improved)>=3,
                prior=early['online']<early['cold'])


if __name__=='__main__':
    design()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats']['all'],s['improved'],s['passed'],s['prior'])
