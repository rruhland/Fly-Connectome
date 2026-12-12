"""Test transfer of individual protected rescue corrections on the actual flagged set."""
from pathlib import Path
from multiprocessing import get_context
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt794_protected_cues as H
from .tt4_transfer_trial import _read,_hash,_write

A,F,C,X = H.A,H.F,H.C,H.X
D,U = C.G.L.D,A.U
ROOT = Path('artifacts/tt795_rescue_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = H.ROOT/'summary.json'
    r = _read(src)
    assert r['advance']
    files = [Path(v.__file__) for v in (A,F,H,C,D,U.R)]
    files += [Path(__file__),src,A.PLAN,H.PLAN,U.E.F.CPP,D.BANK]
    perm = np.random.default_rng(795).permutation(r['ids']).tolist()
    shuffle = dict(zip(perm,perm[1:]+perm[:1]))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        shuffle=shuffle,method='Continue TT794 with all triggered receipts. At the cue use '
        'the selected individual TT779 teacher residual at half strength times activation. '
        'Ordinary TT754 height readout uses propagated posture at +10 before finish change. '
        'On slow decision stop intervention from +6 onward and execute TT766 as usual. '
        'Match the earned TT775 clock trigger on each archived incoming sequence. Compare '
        'unaltered and random cyclic permutation of rescue identities. Rehearse under '
        'TT670 from cue including slow releases. No awards or future observations in '
        'action. All assignments historical, no counterfactual later exposure credit.',
        gate='For native checks require >=3 nominal rescues among actual lateral failures, '
        'no modeled win spoiled, higher legal count than shuffled, agreement >=85%.'))


def tasks(r,p):
    model = [np.array(v) for v in r['model']]
    residual = {v['i']:delta for v,h,d,y,delta in A.samples() if v['won']}
    for panel,z in r['results'].items():
        cache = {}
        for c in z['flags']:
            i,j,k = c['i'],c['j'],c['k']
            if i not in cache:
                cache[i] = X.origin(_read(X.path('transfer',i))) if panel=='TT783' else F.resolve('carry',i)[1]
            point = cache[i]['points'][j]
            w = point['windows'][k]
            ix,s = H.choose(H.cue(w),*model)
            lesson = r['ids'][ix]
            assert lesson==c['lesson'] and s==c['activation']
            t = D.release(w) if c['slow'] else 10
            h = w['pre']+w['ticks'][:t+1]
            y = np.stack([np.zeros((20,5)),residual[lesson],residual[p['shuffle'][str(lesson)]]])
            yield dict(c,panel=panel), (h,.5*s*y,c['slow'])


def trial(task):
    start = process_time()
    h,residual,slow = task
    m,g,fast = A.motor,U.T.grader,U.E.D.T.fast
    d = A.drive(m,h)
    stride,lo,hi = m.limits
    out = []
    for delta in residual:
        def action(j,x,q,prev,ref):
            u = m.free(x)[0] if slow and j>=6 else d[j]+delta[j]
            return m.actor.act('optical',u,q,prev,ref,m.limits)
        q,prev,ref = U.R.prepare(g,h[:25],m.limits,action)
        e = g.engine
        for j in range(10,len(h)-15):
            u = action(j,h[j+14]['x'],q,prev,ref)
            ref = np.clip(ref+stride*u,lo,hi)
            prev,q = q,U.R.propagate(e,ref)
            with patch.object(e,'propagate',lambda *_:None):
                x = np.array(h[j+15]['x'])
                packet = fast.SimpleNamespace(time=(j+15)*e.twin.control_dt,bounced=False,
                                               advance=lambda _,x=x:(x[:3],x[3:]))
                e.observe(j+15,fast.SimpleNamespace(latest=packet),q,ref)
        if slow:
            assert e.sync()
            g.decision_tick = e.tick
        body = (q,prev,ref)
        x = h[-1]['x']
        finish = m.finish(x,*body) if slow else A.finish(m,d[10:],x,body)+delta[10:]
        out.append(A.grades(body,[finish])[0])
    return np.stack(out).tolist(),process_time()-start


def stats(rows):
    s = D.stats(rows)
    y = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    hit = np.array([r['lateral'] and not r['paid'] for r in rows])
    s['lateral_rescue'] = (hit[:,None]&~y[:,:1]&y).sum(0).tolist()
    return s


def run():
    p = _read(PLAN)
    for z in (p,_read(H.PLAN)):
        assert all(_hash(Path(k))==v for k,v in z['pins'].items())
    start = process_time()
    r = _read(H.ROOT/'summary.json')
    data = list(tasks(r,p))
    prep = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(3,initializer=A.init) as pool:
        results = pool.map(trial,[v for c,v in data],chunksize=3)
    rows = [dict(c,grades=v) for (c,_),(v,t) in zip(data,results,strict=True)]
    panels = {k:stats([c for c in rows if c['panel']==k]) for k in r['results']}
    z = stats(rows)
    ok = z['lateral_rescue'][1]>=3 and not z['loss'][1] and z['wins'][1]>z['wins'][2] and z['agree']>=.85*z['n']
    print(panels,z,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=['hold','matched','shuffle'],panels=panels,
          all=z,advance=ok,rows=rows,prep=prep,cpu=sum(t for v,t in results)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
