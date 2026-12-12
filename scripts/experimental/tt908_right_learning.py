"""Right course with live outcome-dependent choice of an expanded movement memory."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt907_right_choice as Y
from .tt4_transfer_trial import _read,_write,_hash

G,R,W = Y.G,Y.R,Y.W
M,S = G.M,G.S
ROOT = Path('artifacts/tt908_right_learning')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','cold','locked')


def training(cases):
    ids = {c['card']['id'] for c in cases}
    return [[k.tolist(),i,y] for idx,k,i,y in [*Y.previous(),*Y.paired()] if idx not in ids]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(Y.ROOT/'summary.json')['stats']['original']['advance']
    p = G.check()
    files = [Path(__file__),Path(Y.__file__),Path(G.__file__),Path(M.__file__),
             Path(R.A.__file__),G.PLAN,G.ROOT/'summary.json',Y.PLAN,Y.ROOT/'summary.json']
    files += [G.path(role,i) for role in ('base','paired') for i in range(12)]
    pins = _read(Y.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,roles=ROLES,lessons=training(p['cases']),start=p['start'],cases=p['cases'],
        method='Use TT823 local outcome memory with TT907 prior on TT899 '
        'historical practice roster, all earlier outcomes from these launch '
        'ids excluded. Keep TT848 and its TT896 variant. At first right '
        'cue select one regression and retain selection. Continue timing '
        'in all conditions. Carry and cold update selected movement credit '
        'after each actual right attempt. Locked holds the prior. Compare '
        'to existing TT899 base and automatic right insertion. First six '
        'and all twelve. Historical practice only, no TT892 data.',
        gate='Require carry to earn >=5 more than TT899 base with positive '
        'gain after removing largest point, more right wins, no lost '
        'opening and >=99% answers. For online advantage require beating '
        'locked and cold in total and cold over first six. Record comparison '
        'to automatic insertion. No hyperparameter search.'))


class Policy(G.Policy):
    def read(self,j,x):
        return (self.extended if self.active else self.base).read(j,x)


class Select(M.Motion):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            self.route = self.mem.choose(W.key(x)) if R.right(x) else None
            self.m.policy.active = bool(self.route and self.route['use'])
        u = super().step(j,x,q,prev,ref,limits)
        if self.route and self.choice:
            self.choice['route'] = self.route
        return u


def motor():
    m = R.T.X.M.Motor()
    m.policy = Policy(m,False)
    return m


@contextmanager
def context():
    with (patch.multiple(M,ROOT=ROOT,PLAN=PLAN,Select=Select),
          patch.object(W.L,'family',R.family),patch.object(W,'cue',R.right),M.context()):
        yield


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


def run(role,slot):
    assert role in ROLES
    p = check()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = motor()
    with context(),W.P.broadened(a),S.C.NEAR.local.partner.enabled([]):
        mem = M.initial(p,role)
        for i,c in enumerate(p['cases']):
            f = M.path(role,i)
            start = mem.state()
            if f.exists():
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['start']==start and z['role']==role
                mem = M.Memory(role,z['end'])
                continue
            now = process_time()
            pt = M.J.T.point(c['card'],c['shot'],0,0,m,mem)
            assert pt['reason']!='timeout'
            test,trace = M.J.verify(dict(points=[pt]),m,M.Memory(role,start),True)
            assert test.state()==mem.state()
            _write(f,dict(protocol=_hash(PLAN),i=i,role=role,point=pt,trace=trace,
                          start=start,end=mem.state(),cpu=process_time()-now))
            print(role,i,pt['closing_count'],len(mem.lessons),flush=True)


def report():
    p = check()
    s,points = {},{}
    with context():
        for role in ROLES:
            z,points[role] = R.A.audit(role,p,motor())
            z['right'],z['paid'] = z.pop('left'),z.pop('left_paid')
            s[role] = z
    for role in ('base','paired'):
        s[role] = _read(G.ROOT/'summary.json')['results'][role]
        points[role] = [_read(G.path(role,i))['point'] for i in range(12)]
    for k,z in s.items():
        z['halves'] = [sum(z['scores'][k:k+6]) for k in (0,6)]
        print(k,z['total'],z['halves'],z['paid'],z['right'],z['coverage']['reply_rate'])
    diff = {k:R.A.compare(points['carry'],v) for k,v in points.items() if k!='carry'}
    a,b = s['carry'],s['base']
    gain = [x-y for x,y in zip(a['scores'],b['scores'],strict=True)]
    ok = (sum(gain)>=5 and sum(gain)>max(gain) and a['paid']>b['paid'] and
          not diff['base']['opening_loss'] and a['coverage']['reply_rate']>=.99)
    online = (ok and a['total']>max(s['locked']['total'],s['cold']['total'])
              and a['halves'][0]>s['cold']['halves'][0])
    print(ok,online)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=s,first=diff,advance=ok,online=online))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(cmd,int(sys.argv[2]))
