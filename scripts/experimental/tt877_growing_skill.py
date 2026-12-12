"""Grow a third movement when the two practiced movements both have poor support."""
from pathlib import Path
from contextlib import contextmanager
from copy import copy
from unittest.mock import patch
import sys
import numpy as np
from . import tt875_wide_faults as B, tt864_transfer_course as T
from .tt4_transfer_trial import _read,_write,_hash

X,M,W,A = B.X,T.M,T.W,T.A
ROOT = Path('artifacts/tt877_growing_skill')
PLAN = ROOT/'protocol.json'
ROLES = ('prior','carry')
LAST = X.path(X.N-1)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert 'left' in _read(B.ROOT/'summary.json')['sides']
    p = _read(T.PLAN)
    deck = _read(X.PLAN)['deck']
    cases = [dict(card=c,shot=deck['shots'][str(c['id'])]) for c in deck['assessment'][12:24]]
    assert len(cases)==12
    state = _read(LAST)['end']
    files = [Path(__file__),Path(B.__file__),Path(X.__file__),T.PLAN,X.PLAN,LAST,B.PLAN,
             X.ROOT/'summary.json',B.ROOT/'summary.json',*[B.path(i) for i in range(X.N)]]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(cases=cases,roles=ROLES,lessons=state['lessons'],counts=[len(state['lessons'])],
        start={k:v for k,v in state.items() if k!='lessons'},
        design='Continue after TT873. Disjoint second 12 TT783 historical launches. '
        'Every earned reply requests left with ordinary fallback as in TT864. '
        'Complete native points. Compare TT859 with one additional skill on '
        'left derived from the seven TT875 teacher recoveries. No teacher '
        'outcome counted as a player win. Same TT823 Beta estimates for '
        'each skill, old wins ties. Continue both memories on both arms, '
        'training chosen movement only. No streak credit.',
        gate='Require >=5 extra legal returns and higher left paid count, '
        'positive after removing best point, no immediate losses, >=98% '
        'answers and >=3 actual uses of the new skill. Otherwise stop adding '
        'skills by this rule. No tuning.')
    _write(PLAN,p)


class Bank(W.Wing):
    def __init__(self,m):
        plan = _read(B.PLAN)
        cases = [i for i,c in enumerate(plan['cases']) if c['projected']<-.30]
        def load(f):
            if f==B.PLAN:
                return dict(cases=cases)
            return _read(f)
        with (patch.multiple(W.C,PLAN=B.PLAN,path=lambda i:B.path(cases[i])),
              patch.object(W,'_read',load)):
            super().__init__(m)
        assert len(self.views)==7


class Motor(T.X.M.Motor):
    def __init__(self):
        super().__init__()
        self.repair = Bank(self)


class Memory(M.Memory):
    def choose(self,key):
        counts = np.tile([1.,2.],(2 if self.role=='prior' else 3,1))
        for k,i,y in self.lessons:
            delta = key-np.array(k)
            counts[i,y] += np.exp(-.5*(delta@delta))
        p = counts[:,1]/counts.sum(axis=1)
        return dict(key=key.tolist(),rate=p.tolist(),use=int(np.argmax(p)))

    def update(self,e,legal):
        if self.role=='prior' and e and e.get('route'):
            r = e['route']
            self.lessons.append([r['key'],int(r['use']),int(legal)])
        super().update(e,legal)


class Select(M.Select):
    def step(self,j,x,*args):
        if not j and W.cue(x) and self.mem.choose(W.key(x))['use']==2:
            self.m = copy(self.m)
            self.m.wing = self.m.repair
        return super().step(j,x,*args)


@contextmanager
def context():
    with (patch.multiple(M,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,Memory=Memory,Select=Select),
          patch.object(M.J.D,'Motor',Motor)):
        yield


def report():
    p = M.check()
    m = Motor()
    m.wing = W.Wing(m)
    with M.context():
        data = {k:A.audit(k,p,m) for k in ROLES}
    s = {k:v[0] for k,v in data.items()}
    for name,r in s.items():
        route = np.zeros((3,2),int)
        for pt in data[name][1]:
            for c in pt['credit']:
                v = (c['eligibility'] or {}).get('route')
                if v:
                    route[v['use'],int(c['legal'])] += 1
        assert route.sum()==r['left'] and sum(route[:,1])==r['left_paid']
        r['movements'] = route.tolist()
        del r['wing'],r['wing_paid'],r['first']
        print(name,r['scores'],r['total'],r['movements'])
    a,b = s['carry'],s['prior']
    paired = A.compare(data['carry'][1],data['prior'][1])
    dif = np.subtract(a['scores'],b['scores'])
    ok = (dif.sum()>=5 and dif.sum()>dif.max() and a['left_paid']>b['left_paid'] and
          not paired['opening_loss'] and a['coverage']['reply_rate']>=.98 and sum(a['movements'][2])>=3)
    print(bool(ok),paired)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=s,paired=paired,advance=bool(ok)))


if __name__=='__main__':
    arg = sys.argv[1]
    with context():
        globals()[arg]() if arg in ('design','report') else M.run(ROLES[int(arg)])
