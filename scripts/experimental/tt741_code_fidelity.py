"""Native fidelity and prediction tolerance of the compact full-stroke feedback code."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt740_movement_code as P, tt669_terminal_feedback as L
from .tt4_transfer_trial import _read,_write,_hash

C,M,S,A,O = P.C,P.M,P.C.S,P.C.A,P.C.O
ROOT = Path('artifacts/tt741_code_fidelity')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'earlier.npz'
WEIGHTS = (0.,.25,.5,1.)


def code(y):
    return P.dct(y.reshape(-1,2,10,5),axis=2,norm='ortho')[:,:,:4].reshape(-1,40)


def decode(c):
    return P.idct(c.reshape(-1,2,4,5),n=10,axis=2,norm='ortho').reshape(-1,20,5)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    P.check()
    prev = P.ROOT/'summary.json'
    assert _read(prev)['stats']['choice']=='cosine40'
    with np.load(M.F.MODEL) as z:
        y = P.lessons(z['gain'])
    with np.load(L.BANK) as bank:
        x = bank['x'][:,0]
    assert len(x)==len(y)==960
    np.savez_compressed(BANK,x=x,y=code(y))
    files = [Path(__file__),Path(P.__file__),Path(C.__file__),Path(O.__file__),Path(L.__file__),
             P.PLAN,prev,M.F.MODEL,L.BANK,BANK,C.PLAN,C.ROOT/'summary.json',*[C.path(i) for i in range(44)]]
    _write(PLAN,dict(jobs=C.check()['jobs'],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        weights=WEIGHTS,method='TT738 all 44 native interventions from identical onset. Supply the '
        'TT740 cosine40 code for each, then substitute 25%, 50%, or 100% of a local affine prediction '
        'trained on 960 TT476 codes, queried from the incoming camera at the first cue alone. '
        'Only the last arm is causal. Real joint feedback with TT655 gain for twenty controls. '
        'No new optical input. Hold until actual score. Check incoming identity, exact teacher '
        'tape and every intervention on native reissue. Use first ball of every game plus all '
        'later actual TT708 terminal faults, never estimate streaks from this.',
        gate='Require exact code to retain >=16/18 real rescues and >=19/20 controls, with '
        'at least 13 rescues retained and >=18/20 controls at 25% substitution to pursue code '
        'learning. Report the full prediction without extrapolating from supplied codes.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    return p


def path(i):
    return ROOT/f'trial-{i:02}.json.gz'


def issue(state,lesson,drive,actor):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    O.load(a,state)
    ref,prev = np.array(lesson['history'][14]['ref']),np.array(lesson['history'][13]['q'])
    tape = []
    for j in range(170):
        q = a.joints.copy()
        u = (actor.act('optical',drive[j],q,prev,ref,(stride,lo,hi)) if j<20 else np.zeros(6))
        if j<20:
            tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    events = C.digest_json(a.events)
    legal = O.rally_outcomes(a.events)[lesson['case']['leg']]['legal']
    v = O.branch(lesson['case'],state,np.array(tape))
    assert (v['events'],v['ticks'],v['legal'])==(events,j+1,legal)
    return dict(v,tape=tape)


def play(lesson,actor,prior):
    c = lesson['case']
    pt = _read(Path(c['origin']))['points'][c['point']]
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    prefix = pt['actions'][:lesson['onset']]
    assert C.digest_json(prefix)==lesson['prefix']
    for u in prefix:
        prev = a.joints.copy()
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    h = lesson['history']
    assert (a.joints.tolist(),prev.tolist(),ref.tolist())==(h[14]['q'],h[13]['q'],h[14]['ref'])
    state = O.save(a)
    assert O.branch(c,state,np.array(lesson['tape']))==lesson['replay']
    y = P.encode(h[13:34],lesson['tape'],actor.gain)
    target = code(y)[0]
    pred = prior.predict(L.key(h[14]['x']))
    full = decode(np.stack([target*(1-w)+pred*w for w in WEIGHTS]))
    result = [issue(state,lesson,d,actor) for d in full]
    return dict(results=result,target=target.tolist(),pred=pred.tolist(),case=c,
                teacher=lesson['replay']['legal'],i=lesson['i'])


def run(part):
    p = check()
    S.C.worker([part])
    actor = M.F.Policy()
    with np.load(BANK) as z:
        prior = M.F.D.E.T.J.Prior(z['x'],z['y'])
    for t in p['jobs'][part]:
        i = t['i']
        f = path(i)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
            r = play(_read(C.path(i)),actor,prior)
        _write(f,dict(protocol=_hash(PLAN),cpu=process_time()-start,**r))
        print(i,r['teacher'],[v['legal'] for v in r['results']],flush=True)


def stats(data):
    old = np.array([r['case']['paid'] for r in data])
    teacher = np.array([r['teacher'] for r in data])
    y = np.array([[v['legal'] for v in r['results']] for r in data])
    save = (y&(~old&teacher)[:,None]).sum(0)
    kept = (y&old[:,None]).sum(0)
    return dict(legal=y.sum(0).tolist(),retained=save.tolist(),kept=kept.tolist(),
                others=(y&(~old&~teacher)[:,None]).sum(0).tolist(),
                advance=bool(save[0]>=16 and kept[0]>=19 and save[1]>=13 and kept[1]>=18))


def report():
    p = check()
    data = [_read(path(i)) for i in range(44)]
    for t in sum(p['jobs'],[]):
        r = data[t['i']]
        assert r['protocol']==_hash(PLAN) and r['case']==t['case'] and len(r['results'])==len(WEIGHTS)
    a = stats(data)
    a['cpu'] = sum(r['cpu'] for r in data)
    print(a)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=a,files=[_hash(path(i)) for i in range(44)]))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
