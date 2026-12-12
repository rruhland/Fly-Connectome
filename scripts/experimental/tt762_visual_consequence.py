"""Learn the sensory consequence of an issued drive from public outgoing flights."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt761_lateral_play as G
from .tt4_transfer_trial import _read,_write,_hash

P = G.P
ROOT = Path('artifacts/tt762_visual_consequence')
PLAN = ROOT/'protocol.json'
ROLES = ('constant','incoming','reset','wins','carry','locked')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(G.__file__),Path(G.W.__file__),G.PLAN,P.H.MODEL,
             Path(P.H.C.__file__),P.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT761 original 12 closing then 12 replication lateral games in index order. '
        'No edits to native controls. On each +10, use predicted contact of the single issued '
        'drive and incoming camera features to predict future public placement. Target is '
        'gravity intercept at table height from first outgoing reading at y in [-.55,-.2], '
        'before net. No privileged labels in training. Cumulative regularized least squares, '
        'predict before updating. Compare constant center, incoming alone, reset every streak, '
        'carry wins only, all, and locked after first cohort. No assessment on missing targets. '
        'Recheck block A after B. Native landing for diagnostic evaluation only. Historical.',
        gate='Seek >=10% lower mean Euclidean error vs reset, constant and incoming on second '
        'block, lower vs reset on first five per game pooled in B and <=10% rise in A error '
        'after B. Require carry better than wins alone for evidence on fault updates. No '
        'inference of motor benefit or consequence of unexecuted alternative actions.'))


def target(packets):
    for _,x in packets:
        if -.55<=x[1]<=-.2 and x[4]>.85 and x[2]>.78:
            t = (x[5]+np.sqrt(x[5]**2+19.62*(x[2]-.78)))/9.81
            return np.array(x[:2])+t*np.array(x[3:5])


def features(m,w):
    a,b = w['ticks'][9:11]
    x,q,prev,ref = b['x'],b['q'],a['q'],b['ref']
    d,e = m.readout(P.Memory('frozen'),x,q,prev,ref,m.policy.read(10,x)[0][10:])
    _,_,path = m.predict(x,q,prev,ref,d)
    z = P.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
    k = (np.array(x)-[0,-1.16,1.04,0,-3.7,.65])/[.2,.1,.06,.7,.6,.7]
    u = np.r_[1.,k,k*k]
    v = np.r_[z[1:4]/.05,z[4]/.07,z[5],z[7],z[11:14],(z[-4:-1]-[0,4,3])]
    return u,np.clip(np.r_[u,v,v*v],-4.,4.),e


class Learner:
    def __init__(self):
        self.a,self.b = None,None

    def predict(self,x):
        if self.a is None:
            return np.zeros(2)
        return x@np.linalg.solve(self.a,self.b)

    def update(self,x,y):
        if self.a is None:
            self.a = np.eye(len(x))*12.
            self.a[0,0] = 1.
            self.b = np.zeros((len(x),2))
        self.a += np.outer(x,x)
        self.b += np.outer(x,y)


def measure(rows):
    y = np.array([r['target'] for r in rows])
    p = np.array([r['pred'] for r in rows])
    err = np.linalg.norm(p-y[:,None],axis=2)
    return dict(n=len(rows),mae=err.mean(0).tolist(),x=abs(p[:,:,0]-y[:,0:1]).mean(0).tolist(),
                y=abs(p[:,:,1]-y[:,1:2]).mean(0).tolist(),faults=sum(not r['legal'] for r in rows))


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    G.check()
    report = G.ROOT/'summary.json'
    r = _read(report)
    assert r['protocol']==_hash(G.PLAN)
    start = process_time()
    m = G.Motor()
    models = {name:Learner() for name in ROLES}
    rows,old,missed = [],[],[]
    ref = np.array([0.,.75])
    for g,row in enumerate(r['rows']):
        f = G.path(row['case'])
        assert _hash(f)==row['file']
        assert row['case']['name']==('closing' if g<12 else 'replication')
        models['reset'] = Learner()
        i = 0
        for pt in _read(f)['points']:
            land = [e['location'][:2] for e in pt['events'] if e['kind']=='legal_return' and e['side']==1][1:]
            for j,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                u,x,choice = features(m,w)
                assert choice==c['eligibility']
                keys = [u if name=='incoming' else x for name in ROLES]
                pred = [ref+models[name].predict(a) for name,a in zip(ROLES,keys)]
                y = target(w.get('outgoing',[]))
                i += 1
                if y is None:
                    missed.append([g,i,c['legal']])
                    continue
                if g<12:
                    old.append((x,y-ref))
                for name,a in zip(ROLES,keys):
                    if name=='constant' or (name=='wins' and not c['legal']) or (name=='locked' and g>=12):
                        continue
                    models[name].update(a,y-ref)
                rows.append(dict(game=g,i=i,legal=c['legal'],target=y.tolist(),pred=np.stack(pred).tolist(),
                                 landing=land[j] if c['legal'] else None))
    a,b = [[v for v in rows if (v['game']<12)==k] for k in (True,False)]
    early = [v for v in b if v['i']<=5]
    retain = [float(np.mean([np.linalg.norm(models[k].predict(x)-y) for x,y in old])) for k in ('locked','carry')]
    stats = dict(A=measure(a),B=measure(b),early=measure(early),retain=retain)
    x,y = stats['B']['mae'],stats['early']['mae']
    stats['advance'] = x[4]<=.9*min(x[:3]) and y[4]<y[2] and retain[1]<=1.1*retain[0]
    stats['fault_benefit'] = x[4]<x[3]
    gaps = [np.linalg.norm(np.subtract(v['target'],v['landing'])) for v in rows if v['landing'] is not None]
    stats['target_vs_landing'] = np.quantile(gaps,[.5,.9]).tolist()
    print(stats,len(missed))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),source=_hash(report),roles=ROLES,
        stats=stats,rows=rows,missing=missed,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
