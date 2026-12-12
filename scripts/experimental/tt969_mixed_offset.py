"""New paired mixed practice after learning TT968 contact-offset corrections."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt968_offset_credit as U
from .tt4_transfer_trial import _read,_write,_hash

V = U.V
Y,G,F,D = V.Y,V.Y.G,V.F,V.F.D
ROOT = Path('artifacts/tt969_mixed_offset')
PLAN = ROOT/'protocol.json'
ROLES = ('prior','offset')
SEED = 969121226
N = 24


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(U.ROOT/'summary.json')
    assert s['advance']
    last = F.ROOT/'early-23.json.gz'
    assert _hash(last)==_read(F.ROOT/'early.json')['files'][-1]
    with patch.multiple(D,ROOT=ROOT,N=N,SEED=SEED):
        deck,count = D.allocate()
    for src in (D,D.C,F):
        assert not set(deck['fingerprints'].values()).intersection(_read(src.PLAN)['deck']['fingerprints'].values())
    pins = _read(U.PLAN)['pins']
    files = [Path(__file__),last,U.PLAN,U.ROOT/'summary.json',F.ROOT/'early.json',F.PLAN,Path(D.__file__)]
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,deck=deck,allocator_files=count,start=_read(last)['end'],
        seed=SEED,indices=list(range(N)),roles=ROLES,policy=s['policy'],
        method='Mixed TT817 on 24 new assignments starting from TT957 '
        'endpoint. Compare unchanged TT934 early and same with TT968 '
        'learned limits for vertical contact offset. On a regular or '
        'left ten-drive block update it once with the selected bounded '
        'joint adjustment. Use camera and body only. No alternative '
        'trials or planner. Continue learning timing and skills in both '
        'roles with separate public histories. Complete every assignment '
        'to arm failure. No practice after enrollment, no early censoring.',
        gate='To keep correction require at least 3 net matched first '
        'saves without a lost opening, higher median, higher total and '
        'no more immediate failures. Check actual coverage and >=99% '
        'replies before broader advancement. Developmental comparison '
        'separate from standard confirmation.'))
    print(_hash(PLAN),count,flush=True)


class Select(Y.Select):
    def step(self,j,x,q,prev,ref,limits):
        u = super().step(j,x,q,prev,ref,limits)
        m = self.m
        if j==0:
            self.initial = x
        if j!=10:
            return u
        h = dict(ticks=[dict(x=self.initial)]+[None]*9+[dict(x=x)])
        sample = V.P.public_sample(h)
        if sample is None or self.slow or (self.choice or {}).get('early'):
            return u
        d = self.block if self.route and self.route['use'] else self.d[10:]
        if len(d)!=10:
            return u
        _,_,path = m.predict(x,q,prev,ref,d)
        z = V.K.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
        decision = U.act(m.credit,float(z[3]))
        if not decision:
            return u
        component = 3 if decision==1 else 2
        delta = -V.P.effects_to_joints(m.mapper,m.impulse,q,prev,sample,np.eye(4)[component])
        if self.route and self.route['use']:
            self.block = d+delta
        else:
            self.d = self.d.copy()
            self.d[10:] = d+delta
        self.choice['edit'] = dict(action=decision,offset=float(z[3]))
        self.edit = self.choice['edit']
        return m.actor.act('optical',d[0]+delta[0],q,prev,ref,limits)


def motor(role):
    m = Y.motor('early')
    m.credit = _read(PLAN)['policy'] if role=='offset' else []
    with np.load(V.P.RESPONSE) as data:
        m.impulse = data['response']
    return m


@contextmanager
def course(a):
    with Y.course(a),patch.object(Y.J.C,'Motion',Select),patch.object(Y.J.G,'Movement',Select):
        yield


def run(role,slot):
    with patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,INDICES=list(range(N)),motor=motor,context=course):
        G.run(role,slot)


def report():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    stats = [_read(ROOT/f'{r}.json') for r in ROLES]
    changes = []
    for i in range(N):
        games = []
        for role,s in zip(ROLES,stats,strict=True):
            f = ROOT/f'{role}-{i:02}.json.gz'
            assert _hash(f)==s['files'][i] and s['protocol']==_hash(PLAN)
            games.append(_read(f))
        for j,(a,b) in enumerate(zip(*[g['points'] for g in games])):
            t = next((t for t,(u,v) in enumerate(zip(a['actions'],b['actions'])) if u!=v),None)
            if t is None:
                continue
            k = next(k for k,w in enumerate(a['windows']) if w['t']+len(w['ticks'])>t)
            u,v = a['windows'][k],b['windows'][k]
            step = t-u['t']
            assert u['t']==v['t'] and u['ticks'][:step+1]==v['ticks'][:step+1]
            arrival = V.A.J.K.B.W.A.receipts.arrival
            match = [arrival(pt['events'],pt['placements']['delivered'][k]) for pt in (a,b)]
            assert match[0]==match[1]
            changes.append(dict(i=i,j=j,k=k,step=step,opening=not k,paid=[pt['credit'][k]['legal'] for pt in (a,b)]))
            break
    direct = [v for v in changes if v['step']==10]
    net = sum(v['paid'][1]-v['paid'][0] for v in direct)
    lost = sum(v['opening'] and v['paid']==[True,False] for v in changes)
    a,b = [s['stats'] for s in stats]
    ok = net>=3 and not lost and b['total']>a['total'] and b['median']>a['median'] and b['zeros']<=a['zeros']
    print(a,b,net,lost,[s['coverage']['reply_rate'] for s in stats],ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results={r:_hash(ROOT/f'{r}.json') for r in ROLES},
        changes=changes,net=net,lost=lost,retain=ok,advance=ok and stats[1]['coverage']['reply_rate']>=.99))


if __name__=='__main__':
    if sys.argv[1] in ROLES:
        run(sys.argv[1],int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
