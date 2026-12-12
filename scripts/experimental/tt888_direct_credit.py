"""Compile the trained adjustment into a direct single-movement readout."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt886_intervention_credit as K
from .tt4_transfer_trial import _read,_write,_hash

A,H,W,N,E = K.A,K.A.H,K.W,K.N,K.E
ROOT = Path('artifacts/tt888_direct_credit')
PLAN = ROOT/'protocol.json'
PRIOR = K.ROOT/'summary.json'


def margins(m,x,path,off):
    z = H.B.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
    net,depth = H.forecast(x,z),H.B.estimate(x,z)[0]
    radius = np.linalg.norm(off)
    return [(radius-.08)/.01,max((.9325-net)/.12,-depth/.20),(depth-1.37)/.20]


class Motor(K.D.X.M.Motor):
    def __init__(self,rule):
        super().__init__()
        self.wing = E.W.Wing(self)
        self.rule = list(rule)

    def readout(self,memory,x,q,prev,ref,d):
        d,e = super().readout(memory,x,q,prev,ref,d)
        t,path,off,_ = W.feature(self,x,q,prev,ref,d)
        v = margins(self,x,path,off)
        if max(v)<-1.:
            return d,e
        group = int(np.argmax(v))+1
        action = self.rule[group]
        if action==1:
            scale = 1./max(1.e-10,float(np.linalg.norm(off)))
            u = W.response(self,t,path,off*scale,0.)[1]
        elif action==2:
            u = N.response(self,x,q,prev,ref,d)[0]
        elif action==3:
            u = W.response(self,t,path,np.zeros(3),4.)[1]
        else:
            assert action==0
            u = 0.
        return d+u,dict(e,adjust=dict(group=group,action=action,margins=v))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(PRIOR)['advance']
    files = [Path(m.__file__) for m in (A,H,H.B,H.B.H.C,W,W.L,N,N.R,E,E.X.M,K,K.D)]
    files += [Path(__file__),PRIOR,K.PLAN,K.K.B.AUDIT]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Use TT886 fitted preferences. From public input and one '
        'ordinary feedback movement compute margins and just the learned '
        'adjustment, with no comparison to candidate actions. On TT886 '
        'training approaches compare all activations and first issued '
        'commands to the selected native tape. Compare each nonactivation '
        'to the existing command. No feedback or game scoring after changes.',
        gate='Require exact recovery of decisions, margins and first '
        'commands, no extra activations. Wait for TT887 before live use.'))


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    s = _read(PRIOR)
    t = process_time()
    roster = {}
    for name,digest in s['files'].items():
        f = K.ROOT/name
        assert _hash(f)==digest
        z = _read(f)
        src = z['source']
        for k,r in zip(src['legs'],z['rows'],strict=True):
            roster[src['parent'],src['point'],k] = r
    m = Motor(s['rule'])
    counts = np.zeros(4,int)
    with E.context('carry'):
        for i,_,g in K.cases(m):
            mem = E.memory('carry',g['start'])
            for j,pt in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    if pt['opening_count']+k>=30:
                        break
                    e = c['eligibility']
                    if not e or e.get('slow') or (e.get('route') or {}).get('use'):
                        continue
                    m.policy.read(0,w['ticks'][0]['x'])
                    a,b = w['ticks'][9:11]
                    x = b['x']
                    body = tuple(np.array(v) for v in (b['q'],a['q'],b['ref']))
                    d,note = m.readout(mem,x,*body,m.policy.read(10,x)[0][10:])
                    u = m.actor.act('optical',d[0],*body,m.limits)
                    q = note.pop('adjust',None)
                    assert note=={key:v for key,v in e.items() if key not in ('clock','route')}
                    if q:
                        r = roster.pop((i,j,k))
                        assert (q['group'],q['margins'])==(r['role'],r['margins'])
                        assert u.tolist()==r['results'][q['action']]['tape'][0]
                        counts[q['action']] += 1
                    else:
                        assert u.tolist()==pt['actions'][w['t']+10]
                        counts[0] += 1
    assert not roster and counts[1:].sum()==s['n']
    print(counts)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),counts=counts.tolist(),cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]]()
