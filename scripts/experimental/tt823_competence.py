"""Live selection between a prior skill and nine induced movements on extended left play."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from contextlib import contextmanager
import sys
import numpy as np

from . import tt822_left_transfer as W
from .tt4_transfer_trial import _read,_write,_hash

P,L,S = W.P,W.L,W.S
J = L.J
ROOT = Path('artifacts/tt823_competence')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','cold','locked','imitate')
Motion = J.C.Motion


def prior():
    items = []
    for i in range(12):
        p = _read(P.record_path(i))['point']
        for w,c in zip(p['windows'],p['credit'],strict=True):
            x = w['ticks'][0]['x']
            if W.cue(x):
                items.append([W.key(x).tolist(),0,int(c['legal'])])
    return items


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = L.check()
    assert _read(W.ROOT/'summary.json')['imitate']
    files = [Path(v.__file__) for v in (W,P,J,J.F,J.C,J.G,J.T)]
    files += [Path(__file__),W.PLAN,W.ROOT/'summary.json',L.PLAN,L.ROOT/'summary.json',
              *[P.record_path(i) for i in range(12)]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        start=p['start'],lessons=prior(),roles=ROLES,cases=p['cases'],
        design='Uninterrupted TT821 left practice points. Carry warm timing for all. '
        'Nine TT820 successful teaching movements available to all arms. At first '
        'cue left of -30 cm, compare weighted legal frequency of old skill versus '
        'new with equal Beta(2,1) starts, Gaussian similarity in TT822 camera '
        'coordinates. Prefer old on tie. Carry begins with actual earlier TT817 '
        'left receipts and adds one observation after each selected public award. '
        'Cold omits these earlier receipts. Locked keeps earlier receipts only. '
        'Imitate always chooses new on left cues. Compare TT821 without new skill. '
        'All 18 historical points each role, including undelivered and opponent '
        'misses. Public inputs only, direct motor, no rehearsal or teacher in play. '
        'Matched intervention scores already seen. No streak or fresh claims.',
        gate='For transfer require more total, higher median and more left returns '
        'than old player with no new opening losses and >=.98 answers. For online '
        'selection require same transfer gate, more total than both locked and '
        'cold, >= imitation and earlier first nine total above cold. Report first '
        'changed shots independently from subsequent play. No selection tuning.'))


class Memory(J.F.Clock):
    def __init__(self,role,state):
        super().__init__(role,state)
        self.lessons = list(state['lessons'])

    def state(self):
        return dict(super().state(),lessons=self.lessons.copy())

    def choose(self,key):
        counts = np.array([[1.,2.],[1.,2.]])
        for k,i,y in self.lessons:
            delta = key-np.array(k)
            counts[i,y] += np.exp(-.5*(delta@delta))
        p = counts[:,1]/counts.sum(axis=1)
        return dict(key=key.tolist(),rate=p.tolist(),use=bool(self.role=='imitate' or p[1]>p[0]))

    def update(self,e,legal):
        if e and e.get('route') and self.role in ('cold','carry'):
            r = e['route']
            self.lessons.append([r['key'],int(r['use']),int(legal)])
        # The timing clock learns under all four routing conditions.
        if e and e['clock']:
            v = e['clock']
            J.C.H.Clock.update(self,v['x'],v['target'],legal)


class Select(Motion):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            self.route = self.mem.choose(W.key(x)) if W.cue(x) else None
        if not self.route or not self.route['use']:
            u = super().step(j,x,q,prev,ref,limits)
            if self.route and self.choice:
                self.choice['route'] = self.route
            return u
        if j==6 and x is not None and x[4]<-.85:
            pred,use = self.mem.predict(x)
            self.clock = dict(x=list(x),pred=pred,use=use,target=None)
        if self.clock is not None and self.clock['target'] is None:
            y = J.C.H.target(j,x)
            if y is not None:
                self.clock['target'] = float(y)
        self.choice = dict(route=self.route,clock=self.clock)
        if j<=10 and x is not None and x[4]<-.85:
            self.start,self.block = j,self.m.wing.read(j,x)
        t = j-self.start
        if t>=len(self.block):
            return np.zeros(6)
        return self.m.actor.act('optical',self.block[t],q,prev,ref,limits)


@contextmanager
def context():
    with (J.context(),patch.object(P,'family',L.family),patch.object(S.M.C.core,'draw',P.draw),
          patch.object(J.C,'Memory',Memory),patch.object(J.C,'Motion',Select),
          patch.object(J.G,'Movement',Select)):
        yield


def check():
    p = _read(PLAN)
    W.check()
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    return p


def path(role,i):
    return ROOT/f'{role}-{i:02}.json.gz'


def initial(p,role):
    return Memory(role,dict(p['start'],lessons=[] if role=='cold' else p['lessons']))


def run(role):
    p = check()
    S.C.worker([ROLES.index(role)])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = J.D.Motor()
    m.wing = W.Wing(m)
    mem = initial(p,role)
    with context(),P.broadened(a),S.C.NEAR.local.partner.enabled([]):
        for i,c in enumerate(p['cases']):
            f = path(role,i)
            start = mem.state()
            if f.exists():
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['start']==start and z['role']==role
                mem = Memory(role,z['end'])
                continue
            now = process_time()
            pt = J.T.point(c['card'],c['shot'],0,0,m,mem)
            assert pt['reason']!='timeout'
            test,trace = J.verify(dict(points=[pt]),m,Memory(role,start),True)
            assert test.state()==mem.state()
            _write(f,dict(protocol=_hash(PLAN),i=i,role=role,point=pt,trace=trace,start=start,
                          end=mem.state(),cpu=process_time()-now))
            print(i,pt['closing_count'],len(mem.lessons),flush=True)


if __name__=='__main__':
    arg = sys.argv[1]
    design() if arg=='design' else run(arg)
