"""Retake a real optical reading after waiting for slow arrivals on the reset archive."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt754_tolerance_course as P, tt732_stroke_clock as K
from .tt4_transfer_trial import _read,_write,_hash

V,O,S,A = K.R,K.O,K.S,K.A
ROOT = Path('artifacts/tt755_slow_sight')
PLAN = ROOT/'protocol.json'
ROLES = ('original','transport','observed','relative')


def learned_time():
    # TT476's 960 earlier successful strokes, inverse TT607 scaling at +10.
    x = P.G.B.Policy().keys[:,10]
    y = x[:,1]*.31-1.
    speed = x[:,4]*.7-3.7
    return float(np.median(60.*(-1.53-y)/speed))


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__),Path(P.__file__),P.PLAN,Path(K.__file__),P.G.B.BANK,P.H.MODEL]
    cases = []
    target = learned_time()
    for i in range(24):
        f = P.ROOT/f'reset-{i:02}.json.gz'
        z = _read(f)
        assert z['complete'] and z['protocol']==_hash(P.PLAN) and z['role']=='reset'
        files.append(f)
        for j,pt in enumerate(z['points']):
            legs = [k for k,w in enumerate(pt['windows']) if K.remaining(w['ticks'][10]['x'])>8.5]
            if legs:
                cases.append(dict(file=str(f),parent=i,point=j,legs=legs,
                    cost=pt['windows'][legs[-1]]['t']+len(legs)*450))
    assert sum(len(c['legs']) for c in cases)==11
    _write(PLAN,dict(target=target,cases=sorted(cases,key=lambda c:-c['cost']),
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Exploratory reset census: 11 forecasts >8.5 controls at +10, eight actual '
        'faults, all three descending forecasts faulty. Native paired reissue at that decision. '
        'Keep TT754 cutoff before this award. Compare actual commands, wait with TT732 '
        'gravity transport, the same wait with the archived public observation at issue time, '
        'and holding until observed remaining time is <= median successful TT476 time plus '
        'half a tick, maximum eight. All alternatives include TT754 at the actual new posture. '
        'Use archived incoming optics during the wait. This is an isolated intervention, '
        'not evidence that a changed posture produces identical later pixels.',
        gate='Prioritize measured phase for separate live testing if >=5 saves with zero '
        'loss, >=2 of the three descending misses repaired and more legal than transport. '
        'Report all trials without tuning wait or switching per receipt.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


def wait(ticks,target):
    for i in range(1,9):
        x = ticks[10+i]['x']
        assert x is not None and x[4]<-.85
        if K.remaining(x)<=target+.5:
            return i
    return 8


def branch(model,pt,leg,target):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    w,c = pt['windows'][leg],pt['credit'][leg]
    ticks = w['ticks']
    case = dict(leg=leg,arrival=A.receipts.arrival(pt['events'],pt['placements']['delivered'][leg]))
    x = ticks[10]['x']
    n = K.delay(x)
    m = wait(ticks,target)
    state = O.save(a)
    rows = []
    for delay,obs in [(0,x),(n,K.transport(x,n)),(n,ticks[10+n]['x']),(m,ticks[10+m]['x'])]:
        O.load(a,state)
        prev,ref = np.array(ticks[9]['q']),np.array(ticks[10]['ref'])
        tape = []
        for j in range(170):
            q = a.joints.copy()
            k = j-delay
            if k==0:
                base = model.policy.read(10,obs)[0][10:]
                drive,e = model.readout(Cut(c['eligibility']['cutoff']),obs,q,prev,ref,base)
            u = (model.actor.act('optical',drive[k],q,prev,ref,(stride,lo,hi))
                 if 0<=k<10 else np.zeros(6))
            if k<10:
                tape.append(u.tolist())
            end,cap,info = O.advance(a,u)
            assert not cap
            prev,ref = q,np.clip(ref+stride*u,lo,hi)
            if end or any(ev['kind']=='legal_return' and ev['side']==1 for ev in info['events']):
                break
        digest = V.digest_json(a.events)
        legal = O.rally_outcomes(a.events)[leg]['legal']
        replay = O.branch(case,state,np.array(tape))
        assert (replay['legal'],replay['events'],replay['ticks'])==(legal,digest,j+1)
        if not delay:
            t = w['t']+10
            assert tape==pt['actions'][t:t+10] and legal==c['legal'] and e==c['eligibility']
        rows.append(dict(replay,tape=tape,sight=np.asarray(obs).tolist(),delay=delay,decision=e))
    O.load(a,state)
    return dict(case,remaining=K.remaining(x),descending=x[5]<0,results=rows)


class Cut:
    def __init__(self,value):
        self.value = value

    def cutoff(self):
        return self.value


def run(part):
    p = check()
    S.C.worker([part+2])
    model = P.Motor()
    for c in p['cases'][part::2]:
        f = ROOT/V.path(c).name
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        pt = _read(Path(c['file']))['points'][c['point']]
        a,(_,_,stride,lo,hi) = S.M.WORLD[0]
        rows,cursor = [],0
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
            a.launch(pt['shot'],card=pt['card'])
            a.partner.reset(seed=pt['card']['seed'])
            ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
            for leg in c['legs']:
                w = pt['windows'][leg]
                t = w['t']+10
                for u in pt['actions'][cursor:t]:
                    prev = a.joints.copy()
                    end,cap,_ = O.advance(a,u)
                    assert not end and not cap
                    ref = np.clip(ref+stride*u,lo,hi)
                r = w['ticks']
                assert (a.joints.tolist(),prev.tolist(),ref.tolist())==(r[10]['q'],r[9]['q'],r[10]['ref'])
                rows.append(branch(model,pt,leg,p['target']))
                cursor = t
        _write(f,dict(protocol=_hash(PLAN),source=c,rows=rows,cpu=process_time()-start))
        print(c['parent'],len(rows),flush=True)


def report():
    p = check()
    files = [ROOT/V.path(c).name for c in p['cases']]
    trials = [_read(f) for f in files]
    assert all(t['protocol']==_hash(PLAN) for t in trials)
    rows = sum((t['rows'] for t in trials),[])
    s = K.stats(rows)
    cold = K.stats([r for r in rows if r['descending']])
    s['advance'] = [j>=2 and s['save'][j]>=5 and s['loss'][j]==0 and
        cold['save'][j]>=2 and s['legal'][j]>s['legal'][1] for j in range(4)]
    print(s,cold)
    cold.pop('advance')
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=s,descending=cold,
        cpu=sum(t['cpu'] for t in trials),files={f.name:_hash(f) for f in files}))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
