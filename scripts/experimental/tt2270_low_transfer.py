"""Learn a common low-ball adjustment by comparing movements across contexts."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2264_response_bank as B
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2270_low_transfer')
PLAN = ROOT/'protocol.json'
L,F,D = B.L,B.F,B.D
W,T,K = L.W,L.T,L.K
ROLES = ['carry','wins','restart','local']
SEED = 22701213
SCALES = [.60,.45,.33,.24,.17]
LIMIT = 1.04


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (B,L,F,F.Q,F.Q.S,L.G,L.A,B.E,D,W,W.V,T,K,T.C.F.B)]
    files += [Path(__file__),B.PLAN,B.RESULT,B.ROOT/'summary.json',B.ROOT/'effects.json',
              F.BANK,L.PLAN,L.DATA,F.Q.S.PLAN,F.Q.S.DATA,L.G.PLAN,K.DATA]+L.A.paths()
    _write(PLAN,dict(pins=W.T.G.B.A.pins(files),seed=SEED,roles=ROLES,scales=SCALES,limit=LIMIT,
        method='Historical. Practice using TT1730 onset projected height <=1.04 m on '
        'the earlier 204 TT2050 cases. Select a shared ten-coordinate motor offset '
        'by ranking 17 whole corrections per round across all eligible cases. '
        'Count actual awards, break ties by graded misses. Use same perturbations '
        'for ungraded misses, restart from original stroke 40, and local TT2051 '
        'readout fit. Retain TT2051 for higher trajectories. Report later 142 '
        'separately from 25 TT2260 arrivals whose faults motivated this cutoff. '
        'No training or parameter selection on either test group. Compare '
        'TT2051 and ordinary as recorded. All score probes remain in training or '
        'isolated evaluation. The player only predicts one joint stroke.',
        gate='Seek at least three net gains over TT2051 on later eligible cases, '
        'greater than ordinary there and positive net on TT2260. Credit sharing, '
        'graded errors and reuse separately only if carry beats each respective '
        'control on later cases without losing on TT2260. No live promotion.'))


def data(m):
    rows,x,y,n = L.G.load()
    assert n==204
    extra = {}
    for slot in range(4):
        with B.E.study(slot):
            for item in D.load(m,0):
                extra[item[0]['prefix']] = item
    old = [r for g in W.GROUPS[:3] for r in g.load(m,0)]
    old.extend(extra[r['prefix']] for r in rows[len(old):n])
    later = list(F.Q.S.samples(m))
    assert len(old)==204 and len(later)==142
    assert [a[0]['prefix'] for a in old+later]==[r['prefix'] for r in rows]
    with B.study():
        live = list(D.load(m,0))
    assert len(live)==25
    assert len({a[0]['prefix'] for a in old+later+live})==371
    batches = [old,later,live]
    assert not set(a[0]['launch'] for a in old)&set(a[0]['launch'] for a in later+live)
    out = []
    optics = B.E.bank()[2]
    for g,batch in enumerate(batches):
        for i,(r,p,w,c,latch) in enumerate(batch):
            t = w['ticks'][0]
            z = W.V.flight(t['x'])[1]
            if z<=LIMIT:
                out.append((g,i,r['prefix'],c,latch,t['ref'],*K.predict(t['x'],optics),
                            W.key([t],None,0),z))
    return out


def fit(role,x,base,measure):
    rng = np.random.default_rng(SEED)
    center = base.copy()
    records,offsets,choices = [],[],[]
    target = np.zeros_like(base)
    for i,s in enumerate(SCALES):
        delta = rng.normal(0,s,(8,10))
        changes = np.vstack([np.zeros(10),delta,-delta])
        noise = np.broadcast_to(changes,(len(x),17,10))
        obs = measure(center[:,None]+noise)
        awards = obs[:,0].sum(0)
        cost = np.where(obs[:,0]>0,0.,np.clip(obs[:,1],0.,10.)).mean(0)
        if role=='wins':
            cost[:] = 0.
        k = int(np.lexsort((np.arange(17),cost,-awards))[0])
        if role=='local':
            target = L.update(center,noise,obs)-base
            center = base+L.infer(x,L.fit(x,target))
        else:
            target = target+changes[k]
            center = base+target
        records.append(obs)
        offsets.append(target)
        choices.append(k)
        print(i,len(x),awards[0],awards[k],flush=True)
    return dict(records=records,offsets=offsets,choices=choices)


def run(role):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(ROLES.index(role))
    items = data(m)
    groups,ids,prefix = map(np.array,zip(*(t[:3] for t in items)))
    x = np.stack([t[8] for t in items])
    height = np.array([t[9] for t in items])
    n = int(sum(groups==0))
    prior = L.infer(x,F.Q.S.models()[0])
    initial = np.broadcast_to(L.get_base()[1],prior.shape)
    base = initial if role=='restart' else prior
    def measure(z):
        out = []
        for item,proposals in zip(items,z):
            c,latch,ref,q,eta = item[3:8]
            s = D.score(a,sim,c,latch,T.motion(ref,m.limits,q,eta,proposals))
            out.append([s['legal'],T.C.F.B.cost(s),s['approach'][:,18]])
        return np.array(out)
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        history = fit(role,x[:n],base[:n],measure)
        target = history['offsets'][-1]
        shift = L.infer(x,L.fit(x[:n],target)) if role=='local' else target[0]
        moves = base+shift
        result = measure(np.stack([prior,initial,moves],axis=1))
    f = ROOT/f'{role}.npz'
    np.savez_compressed(f,**history,groups=groups,ids=ids,prefix=prefix,x=x,height=height,
                        moves=moves,result=result)
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))
    print(role,[result[groups==g,0].sum(0) for g in range(3)])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
