"""Transfer teacher rate changes to live feedback through a learned body response."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt857_lesson_exchange as E, tt668_native_crossover as N
from . import tt850_mixed_consensus as X, tt750_signed_height as T
from .tt4_transfer_trial import _read,_write,_hash

S,A,O = N.S,N.A,N.O
ROOT = Path('artifacts/tt858_feedback_exchange')
PLAN = ROOT/'protocol.json'
MODES = ['add','trace']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(E.ROOT/'summary.json')['choice']==10
    files = [Path(v.__file__) for v in (N,X,T,E,O,S,X.M,T.F.B)]
    cases = [(0,i) for i in [1,4,0,2,3,5,6,7,8,9,10,11]]+[(1,11)]
    files += [X.path(n,i,'trio') for n,i in cases]
    files += [Path(__file__),T.MODEL,E.PLAN,E.ROOT/'summary.json',X.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=cases,method='TT850 first deliveries. Two previously coached misses, '
        'ten paid from same deck and unseen-by-coach failure from other deck. '
        'Check baseline and all seven TT857 additive lessons from +10 for '
        'ten ticks, with or without feedback compensation. Trace only the '
        'incremental effect of our past commands on the body. Use no future '
        'recorded observations or actions. Reissue each native suffix.',
        gate='Does transfer in both directions persist on causal control? '
        'Seek a single common rescue of both training misses without damage '
        'on all ten controls. Test third miss separately. No selection by '
        'third miss. Report as a training probe, no online credit.'))


class Actor:
    def __init__(self,gain,delta,dynamics,mode):
        self.gain,self.delta,self.mode = gain,delta,mode
        self.a,self.b = dynamics
        self.diff = np.zeros(15)
        self.j = 0

    def act(self,kind,value,q,prev,ref,limits):
        assert kind=='optical'
        v = np.clip(value-self.gain@(T.F.B.body(q,prev,ref)-self.diff),-.8,.8)
        out = np.clip(v+self.delta[self.j],-.8,.8)
        self.j += 1
        if self.mode=='trace':
            stride,lo,hi = (z[:5] for z in limits)
            def step(r,u):
                return np.clip(r+stride*u,lo,hi)-r
            r = ref[:5]-self.diff[:5]-self.diff[10:]
            self.diff = self.a@self.diff+self.b@(step(ref[:5],out)-step(r,v))
        return np.r_[out,0.]


def trial(n,i,m,lessons,ab):
    p = next(p for p in _read(X.path(n,i,'trio'))['points'] if p['credit'])
    w = p['windows'][0]
    h = w['ticks'][:11]
    a,b = h[9:]
    m.policy.read(0,h[0]['x'])
    d = m.policy.read(10,b['x'])[0][10:]
    d,e = m.readout(X.J.C.Memory('carry'),b['x'],b['q'],a['q'],b['ref'],d)
    assert e=={k:v for k,v in p['credit'][0]['eligibility'].items() if k!='clock'}
    robot = S.M.WORLD[0][0]
    t = w['t']+10
    robot.launch(p['shot'],card=p['card'])
    robot.partner.reset(seed=p['card']['seed'])
    for u in p['actions'][:t]:
        end,cap,_ = O.advance(robot,u)
        assert not end and not cap
    assert robot.joints.tolist()==b['q']
    state = O.save(robot)
    c = dict(leg=0,arrival=A.receipts.arrival(p['events'],p['placements']['delivered'][0]))
    def execute(actor):
        return N.execute(c,state,h,d,actor,True)
    base = execute(m.actor)
    assert base['legal']==p['credit'][0]['legal']
    # TT668 grades the ten commands even if the prior returns to
    # ready after an early visible departure. Check all active commands.
    active = min(len(w['ticks'])-10,len(base['tape']))
    assert active>0 and base['tape'][:active]==p['actions'][t:t+active]
    if active<len(base['tape']):
        assert w['outgoing'][0][0]==t+active and w['outgoing'][0][1][4]>.85
    base['active'] = active
    results = {mode:[execute(Actor(m.actor.gain,v,ab,mode)) for v in lessons] for mode in MODES}
    return dict(n=n,i=i,base=base,results=results,arrival=c['arrival'])


def repair():
    p = _read(PLAN)
    f = str(Path(__file__).resolve().relative_to(Path.cwd()))
    assert _hash(Path(f))!=p['pins'][f]
    _write(ROOT/'resume.json',dict(protocol=_hash(PLAN),source=f,digest=_hash(Path(f)),
        change='TT614 #10 returned to ready at +16 on visible departure. '
        'Check equality to every active command. Same TT668 ten-command '
        'probe, same awards and same replay. First ten rows seen. Rerun all.'))


def run():
    p = _read(PLAN)
    fix = _read(ROOT/'resume.json')
    assert fix['protocol']==_hash(PLAN)
    p['pins'][fix['source']] = fix['digest']
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    t = process_time()
    lessons = [v[18:28,:5] for i in (2,3) for v,_ in E.bank(i)[2]]
    assert len(lessons)==7
    with np.load(T.MODEL) as f:
        ab = T.F.B.dynamics(f['w'])
    rows = []
    S.C.worker([0])
    S.M.WORLD[0][0].max_steps = 1000000
    with X.J.context(),patch.object(S.M.C.core,'draw',A.DRAW):
        m = X.M.Motor()
        for n,i in p['cases']:
            with S.C.NEAR.local.partner.enabled([]):
                r = trial(n,i,m,lessons,ab)
            rows.append(r)
            print(n,i,r['base']['legal'],[[int(z['legal']) for z in v] for v in r['results'].values()],flush=True)
    f = ROOT/'rows.json.gz'
    _write(f,rows)
    assert [int(r['base']['legal']) for r in rows]==[0,0]+[1]*10+[0]
    results = {}
    for mode in MODES:
        a = np.array([[int(z['legal']) for z in r['results'][mode]] for r in rows])
        results[mode] = dict(train=a[:2].tolist(),cross=[int(a[0,3:].sum()),int(a[1,:3].sum())],
                             spoils=(10-a[2:12].sum(0)).tolist(),common=np.flatnonzero(a[:12].all(0)).tolist(),
                             held=a[12].tolist())
    print(results)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=_hash(f),repair=_hash(ROOT/'resume.json'),results=results,cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]]()
