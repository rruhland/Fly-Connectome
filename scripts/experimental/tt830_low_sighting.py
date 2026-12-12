"""Learn a future camera projection before having to commit the stroke."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt825_wing_retention as V
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt830_low_sighting')
PLAN = ROOT/'protocol.json'
TICKS = (0,3,6)
ROLES = ('physical','reset','wins','mistakes','locked','carry')
CUT = 1.01


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (V,V.W,V.W.B,V.W.B.B.Q,V.R)]
    files += [Path(__file__),V.R.D.PLAN,V.M.J.PLAN]
    groups = []
    for name in V.NAMES:
        group = []
        for i in range(24):
            f,_ = V.R.source(name,i)
            files.append(f)
            group.append(str(f))
        groups.append(group)
    _write(PLAN,dict(sources=groups,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT806 and TT811. An exploratory scan of +10 crossing '
        'height at y=-1.53 found 25 native faults and 22 wins below 1.01 m. '
        'Learn to anticipate this later public camera projection at cue and +3, +6. '
        'Use bounce-aware gravity and fit a residual with fixed random features '
        'and recursive ridge, after each award. Compare reset, one-sided updates, '
        'fixed formula, locked after TT775. Models independent per tick. '
        'No record identity, assignment or native state enters the features. '
        'Targets seen and action outcomes already inspected. No motor claims.',
        gate='Advance earliest tick on later three rosters with >=60% low recall, '
        '>=40% precision, lower all-height absolute error than physical and reset, '
        'and at least eight actual faults across >=2 panels in flagged group. '
        'Report comparison to wins-only and any opening failures. Otherwise '
        'use the latest actual low cue as a training diagnostic only.'))


def view(x):
    if x is None or x[4]>=-.85:
        return
    return V.W.key(x)*np.array([2.,.036,.055,.68,.52,1.])


def features(x):
    k = view(x)
    if k is None:
        return None
    u = np.clip((np.array(x)-[0,-.7,.9,0,-3.8,0])/[.22,.35,.1,.8,.6,2.4],-4,4)
    v = np.clip((k-[14.,0,1.065,0,-3.6,0])/[4.,.22,.075,.8,.6,.8],-4,4)
    z = np.r_[u,v,float(V.W.B.descending(x))]
    return k[2],np.r_[1.,z,np.tanh(z@A+b)]


rng = np.random.default_rng(830)
A = rng.normal(size=(13,64))*.30
b = rng.normal(size=64)*.6


class Height:
    def __init__(self):
        self.a = np.eye(78)*.5
        self.w = np.zeros(78)

    def predict(self,x):
        d,z = x
        return float(d+z@self.w)

    def learn(self,x,y,paid):
        p = self.predict(x)
        _,z = x
        u = self.a@z
        k = u/((1. if paid else .25)+z@u)
        self.w += k*np.clip(y-p,-.1,.1)
        self.a -= np.outer(k,u)


def stream(p):
    bank = [{k:Height() for k in ROLES[1:]} for t in TICKS]
    for n,group in enumerate(p['sources']):
        for i,f in enumerate(group):
            for h in bank:
                h['reset'] = Height()
            for j,q in enumerate(_read(Path(f))['points']):
                for k,(w,c) in enumerate(zip(q['windows'],q['credit'],strict=True)):
                    t = w['ticks']
                    goal = view(t[10]['x']) if len(t)>10 else None
                    paid = c['legal']
                    y = None if goal is None else float(goal[2])
                    saved = []
                    for time,models in zip(TICKS,bank,strict=True):
                        v = features(t[time]['x']) if len(t)>time else None
                        if v is None:
                            saved.append(None)
                            continue
                        pred = [float(v[0])]+[m.predict(v) for m in models.values()]
                        saved.append(pred)
                        if y is not None:
                            for key,m in models.items():
                                if key=='wins' and not paid or key=='mistakes' and paid or key=='locked' and n>0:
                                    continue
                                m.learn(v,y,paid)
                    yield dict(panel=n,i=i,j=j,k=k,paid=paid,first=q['opening_count']+k==0,
                               time=w['t'],target=y,pred=saved)


def stats(rows,h):
    visible = [r for r in rows if r['target'] is not None]
    n = sum(r['target']<CUT for r in visible)
    a = [r for r in visible if r['pred'][h] is not None]
    scores = {}
    for j,role in enumerate(ROLES):
        alert = [r for r in a if r['pred'][h][j]<CUT]
        faults = [r for r in alert if not r['paid']]
        actual = sum(r['target']<CUT for r in alert)
        scores[role] = dict(mae=float(np.mean([abs(r['target']-r['pred'][h][j]) for r in a])),
            n=len(alert),low=actual,precision=actual/max(len(alert),1),recall=actual/max(n,1),
            faults=len(faults),panels=len(set(r['panel'] for r in faults)),opening=sum(r['first'] for r in faults))
    c = scores['carry']
    ok = (c['recall']>=.6 and c['precision']>=.4 and c['faults']>=8 and c['panels']>=2 and
          c['mae']<min(scores[k]['mae'] for k in ('physical','reset')))
    return dict(n=len(rows),visible=len(a),low=n,scores=scores,advance=ok)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    rows = list(stream(p))
    held = [stats([r for r in rows if r['panel']>0],j) for j in range(3)]
    choice = next((v for v,r in zip(TICKS,held,strict=True) if r['advance']),None)
    print(len(rows),choice,[(r['low'],r['scores']['carry']) for r in held])
    _write(ROOT/'rows.json.gz',rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=_hash(ROOT/'rows.json.gz'),
        n=len(rows),choice=choice,held=held,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
