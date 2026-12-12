"""Native test of a learned joint response to predicted signed lower-edge error."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt747_rolling_games as G, tt711_optical_reach as V
from .tt4_transfer_trial import _read,_write,_hash

M,C,F = G.M,G.M.C,G.M.F
A,O,S = V.A,V.O,V.S
ROOT = Path('artifacts/tt750_signed_height')
PLAN = ROOT/'protocol.json'
MODEL = ROOT/'response.npz'
CUT = -.055


def impulse(w,stride,gain):
    # Open drive to closed-loop joint displacement over ten ticks.
    a,b = F.B.dynamics(w)
    b = b*stride[:5]
    history = [np.zeros((15,50))]
    for i in range(10):
        u = (a-b@gain)@history[-1]
        u[:,5*i:5*i+5] += b
        history.append(u)
    return np.stack(history)[:,:5]


class Height:
    def __init__(self):
        self.policy = G.model()
        self.actor = F.Policy()
        self.limits = M.D.prior.limits()
        with np.load(C.S.MODEL) as f:
            self.motor = f['a'],f['b'],f['readout']
        self.mapper = C.O.BodyMap()
        with np.load(MODEL) as f:
            self.impulse = f['response']

    def predict(self,x,q,prev,ref,d):
        s = F.B.body(q,prev,ref)[None]
        path = C.anticipate(s,d.reshape(1,-1),self.limits,self.actor.gain,self.motor)[0]
        pose = self.mapper.predict(path)
        z = C.strike(np.array(x)[None],pose[None])
        offset = V.G.tangent(z)[0]
        return offset[2],z[0,0]*60,path

    def unit(self,t,path):
        # Translate down 25 mm along the face over three ticks, constraining
        # the orientation via optical calibration of the five arm joints.
        op,target = [],[]
        for i in range(int(np.rint(t))-1,int(np.rint(t))+2):
            if i<1 or i>10:
                continue
            q = path[i]
            diff = np.eye(5)*.001
            p = self.mapper.predict(np.vstack([q,q+diff,q-diff]))
            j = (p[1:6]-p[6:]).T/.002
            n = p[0,3:]
            dz = -.025*(np.array([0.,0.,1.])-n[2]*n)
            op.append(j@self.impulse[i]*np.repeat([1.,.18],3)[:,None])
            target.append(np.r_[dz,np.zeros(3)])
        mat = np.vstack(op)
        u = np.linalg.solve(mat.T@mat+.003**2*np.eye(50),mat.T@np.concatenate(target))
        return u.reshape(10,5)/max(1.,abs(u).max()/.4)

    def action(self,w):
        a,b = w['ticks'][9:11]
        d = self.policy.read(10,b['x'])[0][10:]
        h,t,q = self.predict(b['x'],b['q'],a['q'],b['ref'],d)
        return h,t,d,self.unit(t,q) if h<=CUT else None


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    start = process_time()
    plan = F.check()
    train,_ = F.B.data(dict(use=plan['use'],held=[]))
    w = F.B.learn(train)
    stride = M.D.prior.limits()[0]
    with np.load(F.MODEL) as z:
        gain = z['gain']
    np.testing.assert_allclose(F.B.compile_gain(w,stride),gain,atol=1.e-10,rtol=0.)
    np.savez_compressed(MODEL,response=impulse(w,stride,gain),w=w)
    model = Height()
    cases = []
    meta = _read(G.ROOT/'summary.json')['result']
    files = [Path(__file__),Path(V.__file__),Path(V.N.__file__),Path(O.__file__),Path(C.__file__),
             C.S.MODEL,C.O.MAP,F.PLAN,F.MODEL,G.B.BANK,G.PLAN,G.ROOT/'summary.json',MODEL]
    for i,h in enumerate(meta['files']):
        f = G.ROOT/f'rolling-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(_read(f)['points']):
            legs = [k for k,a in enumerate(pt['windows']) if model.action(a)[0]<=CUT]
            if legs:
                cases.append(dict(parent=i,point=j,legs=legs,file=str(f),
                             cost=pt['windows'][legs[-1]]['t']+300*len(legs)))
    assert sum(len(c['legs']) for c in cases)==26
    _write(PLAN,dict(jobs=V.assign(cases),cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Exploratory TT747 census: 16 faults including four openings and ten wins '
        'flagged at +10 by TT697 signed vertical face offset <= -55 mm. Test native identical '
        'incoming branches with original rolling movement, 25 mm downward face translation '
        'and reversed sign. Use learned closed-loop joint impulse response from TT655 training '
        'and the TT395 optical paddle map to hold position shift and orientation across the '
        'three predicted impact samples. No action search. Reissue all three tapes. Audit '
        'signed native displacement and landing depth minus absolute width separately.',
        gate='Require lowering to repair >=6, lose <=1, improve openings, beat opposite by >=3 '
        'and lift median native relative contact height >=10 mm among paired hits. This '
        'would only justify a separate transfer test with an adaptive gain.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


def height(events,t):
    hit = next((e for e in events if e['step']>=t and e['kind']=='contact' and e.get('side')==1),None)
    return float(hit['location'][2]-hit['racket'][2]) if hit else None


def branch(model,pt,leg):
    a = S.M.WORLD[0][0]
    w,c = pt['windows'][leg],pt['credit'][leg]
    t = w['t']+10
    d = pt['placements']['delivered'][leg]
    case = dict(leg=leg,arrival=A.receipts.arrival(pt['events'],d))
    h,z,drive,delta = model.action(w)
    assert h<=CUT
    state = O.save(a)
    results = []
    for sign in [0,1,-1]:
        rec = V.N.execute(case,state,w['ticks'][9:11],drive+sign*delta,model.actor,True)
        rec['height'] = height(a.events,t)
        if not sign:
            n = min(len(w['ticks'])-10,len(rec['tape']))
            assert n>0 and rec['tape'][:n]==pt['actions'][t:t+n]
            assert rec['legal']==c['legal'] and rec['height']==height(pt['events'],t)
            if c['legal']:
                assert list(rec['landing'])==[e['location'] for e in pt['events']
                    if e['kind']=='legal_return' and e['side']==1][leg+1]
        results.append(rec)
    O.load(a,state)
    return dict(case,first=leg==0 and pt['opening_count']==0,h=h,time=z,delta=delta.tolist(),results=results)


def path(c):
    return ROOT/f"point-{c['parent']:02}-{c['point']}.json.gz"


def run(part):
    p = check()
    S.C.worker([part])
    model = Height()
    for c in p['jobs'][part]:
        f = path(c)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        pt = _read(Path(c['file']))['points'][c['point']]
        a,(_,_,stride,lo,hi) = S.M.WORLD[0]
        rows,ticks = [],0
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
            a.launch(pt['shot'],card=pt['card'])
            a.partner.reset(seed=pt['card']['seed'])
            ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
            for leg in c['legs']:
                w = pt['windows'][leg]
                t = w['t']+10
                assert t>ticks
                for u in pt['actions'][ticks:t]:
                    prev = a.joints.copy()
                    end,cap,_ = O.advance(a,u)
                    assert not end and not cap
                    ref = np.clip(ref+stride*u,lo,hi)
                r = w['ticks']
                assert (a.joints.tolist(),prev.tolist(),ref.tolist())==(r[10]['q'],r[9]['q'],r[10]['ref'])
                rows.append(branch(model,pt,leg))
                ticks = t
        _write(f,dict(protocol=_hash(PLAN),source=c,rows=rows,ticks=ticks,cpu=process_time()-start))
        print(c['parent'],len(rows),flush=True)


def report():
    p = check()
    chunks = [_read(path(c)) for c in sum(p['jobs'],[])]
    assert all(z['protocol']==_hash(PLAN) for z in chunks)
    rows = sum((z['rows'] for z in chunks),[])
    paid = np.array([[a['legal'] for a in r['results']] for r in rows])
    z = np.array([[a['height'] for a in r['results']] for r in rows],float)
    landing = np.array([[a['landing'][1]-abs(a['landing'][0]) if a['legal'] else np.nan
                         for a in r['results']] for r in rows])
    first = np.array([r['first'] for r in rows])
    saves = (~paid[:,:1]&paid).sum(0)
    lost = (paid[:,:1]&~paid).sum(0)
    lift = np.nanmedian(z-z[:,:1],axis=0)
    wins = paid.sum(0)
    opening = paid[first].sum(0)
    shared = paid[:,:2].all(1)
    stats = dict(legal=wins.tolist(),saves=saves.tolist(),lost=lost.tolist(),opening=opening.tolist(),
        lift=lift.tolist(),hits=np.isfinite(z).sum(0).tolist(),paired=int(shared.sum()),
        landing=landing[shared,:2].mean(0).tolist(),cpu=sum(a['cpu'] for a in chunks),
        advance=bool(saves[1]>=6 and lost[1]<=1 and opening[1]>opening[0] and wins[1]>=wins[2]+3 and lift[1]>=.01))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,
        files={path(c).name:_hash(path(c)) for c in sum(p['jobs'],[])}))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
