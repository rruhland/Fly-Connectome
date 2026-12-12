"""Learn to distinguish a deflection from a depth error with online class statistics."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.special import softmax
from . import tt800_action_matrix as B
from .tt4_transfer_trial import _read,_write,_hash

E,M,C = B.E,B.M,B.C
ROOT = Path('artifacts/tt801_flight_classes')
PLAN = ROOT/'protocol.json'
ROLES = ('prior','reset','paid','fault','lock','carry')
LABELS = ('legal','edge','short','long')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (E,M,C,M.W,E.H,E.H.C,B)]
    files += [Path(__file__),E.PLAN,B.PLAN,B.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT788 ordinary shots. Predict four failure or success classes via '
        'Gaussian discriminants with a geometric prior and diagonal shrinkage. Use camera, '
        'encoders and one issued movement forecast at +10. Learn after each award, using '
        'gravity projection from first outgoing sight to separate long, short and deflected '
        'faults. Unseen outgoing flight is ambiguous, skip negative updates there. Preserve '
        'positive updates. No use of native events for learning. Grade choices against '
        'native separation and end reason after decisions, all shots including missing flights. '
        'Historical failures, forecasts and representative outgoing packets already inspected.',
        gate='First panel for acquisition. On TT783 plus TT786 seek at least half of '
        'faults flagged in correct direction among 5% highest risk overall, more than '
        'reset and prior, and lower Bernoulli log loss than reset and either label alone. '
        'For action trial preassign .20 risk cutoff, seek >=6 correct with >=20% precision '
        'and more correct than reversed in each selected class. No action or live claim.'))


def features(m,x,q,prev,ref,d):
    t,path,off,rng = M.W.feature(m,x,q,prev,ref,d)
    z = E.H.C.strike(np.asarray(x)[None],m.mapper.predict(path)[None])[0]
    width = x[0]+x[3]*(-1.53-x[1])/x[4]
    return np.array([np.linalg.norm(off)*1000,off[2]*1000,rng,abs(width),z[19],z[20]])


def label(legal,packets):
    if legal:
        return 0
    for _,x in packets:
        if not x[4]>.85 or x[2]<.78:
            continue
        t = (x[5]+np.sqrt(x[5]**2+19.62*(x[2]-.78)))/9.81
        y = x[1]+t*x[4]
        return 3 if y>1. else 2 if y>-.65 and x[5]>0. else 1
    return None


class Classes:
    def __init__(self):
        self.mu = np.array([[38,-27,2.65,.14,4.,3.],[78,-57,2.55,.22,4.,2.9],
                            [42,-30,2.,.14,3.4,2.5],[40,-15,3.45,.22,4.6,3.6]])
        self.sd = np.array([[18,23,.39,.10,.65,.65],[13,32,.55,.12,.8,.8],
                            [18,24,.24,.10,.65,.65],[20,23,.29,.12,.65,.65]])
        self.n = np.array([96.,2.,1.,1.])
        self.sum = self.mu*self.n[:,None]
        self.sq = (self.mu**2+self.sd**2)*self.n[:,None]

    def predict(self,x):
        mu = self.sum/self.n[:,None]
        var = self.sq/self.n[:,None]-mu**2
        var = .8*var+.2*self.sd**2
        # Secondary features correlate with radius and ballistic range.
        value = ((x-mu)**2/var+np.log(var))@[1.,.25,1.,.4,.25,.25]
        return softmax(np.log(self.n)-.5*value)

    def update(self,x,y):
        if y is None:
            return
        x = np.clip(x,self.mu[y]-3*self.sd[y],self.mu[y]+3*self.sd[y])
        self.sum[y] += x
        self.sq[y] += x*x
        self.n[y] += 1


def diagnosis(p,w,paid):
    if paid:
        return 0
    if p['events'][-1]['reason']=='long_past_endline':
        return 3
    sep = next((e for e in p['events'] if e['step']>w['t'] and e['kind']=='separation'
                and e.get('collider')=='learner_racket'),None)
    if sep and sep['velocity'][2]>1. and p['events'][-1]['reason']=='own_half':
        return 2
    return 1


def records():
    m = M.Motor()
    learners = {k:Classes() for k in ROLES}
    for panel in E.PANELS:
        for i in range(24):
            learners['reset'] = Classes()
            z,g = E.game(panel,i)
            for j,p in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if c['eligibility'].get('slow'):
                        continue
                    a,b = w['ticks'][9:11]
                    x,body = b['x'],(b['q'],a['q'],b['ref'])
                    d,e = m.readout(C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
                    assert e=={key:v for key,v in c['eligibility'].items() if key!='clock'}
                    u = features(m,x,*body,d)
                    pred = [v.predict(u).tolist() for v in learners.values()]
                    y = label(c['legal'],w.get('outgoing',[]))
                    for key,v in learners.items():
                        if key=='prior' or (key=='paid' and y!=0) or (key=='fault' and y==0):
                            continue
                        if key=='lock' and panel!=E.PANELS[0]:
                            continue
                        v.update(u,y)
                    yield dict(panel=panel,i=i,j=j,k=k,x=u.tolist(),pred=pred,y=y,
                               actual=diagnosis(p,w,c['legal']),first=k==0 and not p['opening_count'])
        print(panel,learners['carry'].n,flush=True)


def stats(rows):
    y = np.array([v['actual'] for v in rows])
    result = dict(n=len(y),counts=np.bincount(y,minlength=4).tolist(),
                  missing=sum(v['y'] is None for v in rows))
    for idx,key in enumerate(ROLES):
        p = np.array([v['pred'][idx] for v in rows])
        risk = 1.-p[:,0]
        guess = 1+p[:,1:].argmax(1)
        top = np.argsort(-risk)[:round(.05*len(y))]
        flagged = risk>=.20
        tab = np.zeros((4,4),int)
        np.add.at(tab,(guess[flagged],y[flagged]),1)
        result[key] = dict(loss=float(-np.log(np.maximum(1.e-9,np.where(y>0,risk,1-risk))).mean()),
            captured=int(sum(y[top]>0)),directed=int(sum(y[top]==guess[top])),
            triggers=int(sum(flagged)),correct=int(tab.trace()),matrix=tab.tolist())
    return result


def run():
    for f in (PLAN,E.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    rows = list(records())
    held = stats([v for v in rows if v['panel']!=E.PANELS[0]])
    panels = {k:stats([v for v in rows if v['panel']==k]) for k in E.PANELS}
    s = held['carry']
    advance = (2*s['directed']>=sum(held['counts'][1:]) and
               s['directed']>max(held[k]['directed'] for k in ('reset','prior')) and
               s['loss']<min(held[k]['loss'] for k in ('reset','paid','fault')) and
               s['correct']>=max(6,.2*s['triggers']))
    print(held,advance)
    _write(ROOT/'rows.json.gz',rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),held=held,panels=panels,advance=advance,
        rows=_hash(ROOT/'rows.json.gz'),seconds=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
