"""Fresh paired full mixed games with the teacher-calibrated direct exit reflex."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
import numpy as np
from . import tt1001_exit_reflex as E,tt1014_gate as Gate,tt976_phase_learning as U
from .tt4_transfer_trial import _read,_write,_hash

B,D,Y,G = U.B,U.B.D,U.Y,U.G
ROOT = Path('artifacts/tt994_mixed_reflex')
PLAN = ROOT/'protocol.json'
N = 24
SEED = 994121226
ROLES = ('prior','unusual','risk')
Parent = G.Memory


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(Gate.R.ROOT/'summary.json')['stats']['unusual']['net']==4
    with patch.multiple(D,ROOT=ROOT,N=N,SEED=SEED):
        deck,count = D.allocate()
    for src in (D,D.C,B,B.F):
        assert not set(deck['fingerprints'].values()).intersection(_read(src.PLAN)['deck']['fingerprints'].values())
    last = B.ROOT/'prior-23.json.gz'
    assert _hash(last)==_read(B.ROOT/'prior.json')['files'][-1]
    files = [Path(__file__),Path(E.__file__),Path(E.B.__file__),Path(Gate.__file__),
        Path(Gate.R.__file__),Path(U.H.__file__),Path(U.R.__file__),Path(D.__file__),last,
        E.MODEL,Gate.BANK,Gate.CHECKPOINT,B.ROOT/'prior.json',E.ROOT/'summary.json',Gate.R.ROOT/'summary.json']
    pins = {}
    for mod in (D,B,E,E.B,Gate,Gate.R):
        pins.update(_read(mod.PLAN)['pins'])
        files.append(mod.PLAN)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,seed=SEED,deck=deck,allocator_files=count,roles=ROLES,indices=list(range(N)),
        start=dict(_read(last)['end'],risk=Gate.state(Gate.load())),
        method='24 newly assigned TT817 mixed starts after TT969 prior. '
        'Three online roles carry timing and skill memory separately. '
        'All start with the same TT1014 training checkpoint. Prior leaves '
        'the ordinary TT934 motor alone. Unusual uses the TT1001 '
        'correction at +10 only when the +6 public key is outside '
        'the TT988 standard support cutoff. Risk uses the TT1013 '
        'online predicted reduction in failure risk instead. TT1000 '
        'training teacher calibrated motor response on paired simulator '
        'measurements from TT957. TT1014 learned from practice awards. '
        'In play the fixed reflex sees only public optical and encoder '
        'history and the one ongoing drive. No rollouts. Each role updates '
        'its own risk estimates from only the executed action and public '
        'outcome. Opponent misses preserve count through replacement '
        'serves. Terminate only at actual arm failure. Check public '
        'commands and memory for all games. No changes of rules or '
        'fitting after enrollment outside the specified online updates.',
        decision='Primary comparison unusual vs prior based on net 4 '
        'historical rescues. Risk is a separate exploratory role '
        'with net 3. For progress seek higher median and total with '
        'no more immediate losses and at least two net first matched '
        'saves. Require >=99% replies and high and lateral touches '
        'to advance. Report first-shot and complete scores separately. '
        'Broad development, not qualification.'))
    print(_hash(PLAN),count)


class Memory(Parent):
    def __init__(self,role,state):
        super().__init__(role,state)
        self.risk = Gate.restore(state['risk'])

    def state(self):
        return dict(super().state(),risk=Gate.state(self.risk))

    def update(self,e,legal):
        super().update(e,legal)
        if e and 'reflex' in e:
            r = e['reflex']
            self.risk.observe(np.array(r['feature']),r['action'],1-int(legal))


class Select(Y.Select):
    def step(self,j,x,q,prev,ref,limits):
        u = super().step(j,x,q,prev,ref,limits)
        m = self.m
        if j==6:
            key = U.H.view(x)
            self.ratio = None if key is None else m.distance(key/U.R.SCALE[:6])
        if j!=10 or self.ratio is None:
            return u
        p = E.B.gesture(m,self,x,q,prev,ref)
        if p is None:
            return u
        coeff,note = E.target(p,m.models)
        offered = bool(np.any(coeff))
        feature = Gate.R.feature(p,self.ratio)
        action = offered and ((m.mode=='unusual' and self.ratio>1.) or
                   (m.mode=='risk' and self.mem.risk.choose(feature,offered)))
        self.choice['reflex'] = dict(feature=feature.tolist(),action=int(action),
            offered=offered,ratio=float(self.ratio),coeff=coeff.tolist())
        if not action:
            return u
        edited = np.array(p['drive'])+np.einsum('i,ijk->jk',coeff,p['basis'])
        if self.route and self.route['use']:
            self.block = edited
        else:
            self.d = self.d.copy()
            self.d[10:] = edited
        return m.actor.act('optical',edited[0],q,prev,ref,limits)


def motor(role):
    m = Y.motor('early')
    m.mode = role
    m.distance = Gate.support()
    with np.load(E.MODEL) as data:
        m.models = data['bias'],data['response']
    return m


@contextmanager
def course(a):
    with Y.course(a),patch.object(Y.J.C,'Motion',Select),patch.object(Y.J.G,'Movement',Select):
        yield


def run(role,slot):
    with patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,INDICES=list(range(N)),motor=motor,Memory=Memory,context=course):
        G.run(role,slot)


def read(role):
    s = _read(ROOT/f'{role}.json')
    p = _read(PLAN)
    state = p['start']
    games = []
    visits = []
    for i,h in zip(p['indices'],s['files'],strict=True):
        f = ROOT/f'{role}-{i:02}.json.gz'
        assert _hash(f)==h
        g = _read(f)
        assert g['protocol']==_hash(PLAN) and g['start']==state
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        state = g['end']
        games.append(g)
        for pt in g['points']:
            for c in pt['credit']:
                note = (c['eligibility'] or {}).get('reflex')
                if note:
                    visits.append([note['offered'],note['action'],c['legal']])
    v = np.array(visits,int)
    return games,dict(stats=s['stats'],cpu=s['cpu'],rate=s['coverage']['reply_rate'],
         coverage=s['coverage']['actual'],visits=len(v),offered=int(v[:,0].sum()),
         edits=int(v[:,1].sum()),paid=int(v[:,1]@v[:,2]),digest=_hash(ROOT/f'{role}.json'))


def first(i,pair):
    for j,(a,b) in enumerate(zip(*[g['points'] for g in pair])):
        t = next((t for t,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None)
        if t is None:
            assert a['events']==b['events']
            continue
        k = next(k for k,w in enumerate(a['windows']) if w['t']+len(w['ticks'])>t)
        wa,wb = [u['windows'][k] for u in (a,b)]
        step = t-wa['t']
        assert wa['t']==wb['t'] and wa['ticks'][:step+1]==wb['ticks'][:step+1]
        arrival = B.V.A.J.K.B.W.A.receipts.arrival
        r = [arrival(pt['events'],pt['placements']['delivered'][k]) for pt in (a,b)]
        return dict(i=i,j=j,k=k,step=step,matched=r[0]==r[1],paid=[u['credit'][k]['legal'] for u in (a,b)])
    assert pair[0]['returns']==pair[1]['returns']


def report():
    games,result = {},{}
    for role in ROLES:
        games[role],s = read(role)
        result[role] = s
        if role!='prior':
            rows = [first(i,pair) for i,pair in enumerate(zip(games['prior'],games[role]))]
            s['changes'] = [r for r in rows if r]
            s['net'] = sum(r['paid'][1]-r['paid'][0] for r in s['changes'] if r['matched'] and r['step']==10)
        print(role,s['stats'],s['rate'],s['edits'],s.get('net'),s['coverage'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),result=result))


if __name__=='__main__':
    if sys.argv[1] in ROLES:
        run(sys.argv[1],int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
