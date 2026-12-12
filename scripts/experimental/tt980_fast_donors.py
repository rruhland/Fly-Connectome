"""Can past success supply a feedforward movement where searching from a failure could not?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt979_common_stroke as H
from .tt4_transfer_trial import _read,_write,_hash

T,A,S,U = H.T,H.A,H.S,H.U
ROOT = Path('artifacts/tt980_fast_donors')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    files = [Path(__file__),H.PLAN,H.ROOT/'summary.json',T.PLAN]
    donors = []
    for b in _read(T.PLAN)['jobs']:
        for c in b['cases']:
            if c['paid'] and c['key'][1]*1.6<=17:
                donors.append(dict(job=b['job'],c=c))
    ids = [A.episode(b['job'])['card']['id'] for b in donors]
    assert len(set(ids))==2 and not any(A.episode(b['job'])['card']['id'] in ids for b in p['jobs'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(donors=donors,
        method='The TT979 search did not produce a single legal reward. '
        'Use both earlier paid TT956 arrivals at the same fast cue. '
        'From the first public cue, transfer their absolute reference '
        'sequence or their body feedback drive. Compare direct reuse '
        'and shifting progress by the difference in camera estimated '
        'travel times. Test all eight transfers on all nine cases, '
        'including four wins and five known stubborn misses. Report '
        'ceiling and nearest-time readout. No tuning the selection.',
        gate='If at least three of five fixable, check native transfer '
        'before any selection fit. If any one readout saves at least '
        'two with no lost wins, challenge on a separate set. Stop '
        'otherwise. Count transfer to the two TT979 training cases '
        'separately.')
    _write(PLAN,p)


def reference(m,pt,c,gain):
    k,n = c['k'],c['lead']
    w = pt['windows'][k]
    h = w['pre'][-n:]+w['ticks']
    stride,lo,hi = m.limits
    ref = np.array(h[0]['ref'])
    seq = []
    for j,v in enumerate(h[:32]):
        assert np.allclose(ref,v['ref'])
        ref = np.clip(ref+stride*np.array(pt['actions'][w['t']-n+j]),lo,hi)
        seq.append(ref[:5]/stride[:5])
    return np.array(seq+[seq[-1]]*(32-len(seq)))


def transfer(d,offset):
    j = np.arange(len(d))
    return np.stack([np.interp(j+offset,j,v) for v in d.T],axis=1)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    T.C.compiled()
    S.C.worker([1])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    gain = m.actor.gain
    diag = np.diag(1./m.limits[0][:5])
    absolute = np.c_[diag,diag*0,diag]
    labels = [b['c']['key'][1]*1.6 for b in p['donors']]
    drives,refs = [],[]
    for b in p['donors']:
        pt,c = A.episode(b['job']),b['c']
        drives.append(T.Q.block(m,pt,c['k'],c['lead'])[0])
        refs.append(reference(m,pt,c,absolute))
    start = process_time()
    rows = []
    for b in p['jobs']:
        with U.Y.course(a),S.C.NEAR.local.partner.enabled([]):
            _,assess = H.scene(a,m,b)
        time = b['c']['key'][1]*1.6
        offset = np.array(labels)-time
        near = int(np.argmin(abs(offset)))
        paid = []
        for data,g in [(drives,gain.copy()),(refs,absolute)]:
            # The live feedback law is a parameter of this training evaluator.
            old = gain.copy()
            try:
                gain[:] = g
                seq = data+[transfer(d,t) for d,t in zip(data,offset)]
                paid.extend(assess(np.array(seq))[0].tolist())
            finally:
                gain[:] = old
        print(b['i'],b['c']['paid'],list(map(int,paid)),flush=True)
        rows.append(dict(i=b['i'],old=b['c']['paid'],near=near,paid=paid))
    y = np.array([r['paid'] for r in rows])
    old = np.array([r['old'] for r in rows])
    z = np.array([r['paid'][r['near']::2] for r in rows])
    saved,lost = z[~old].sum(0),(~z[old]).sum(0)
    can = int(y[~old].any(1).sum())
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,saved=saved.tolist(),lost=lost.tolist(),
        repairable=can,train=int(y[:2].any(1).sum()),cpu=process_time()-start))
    print(can,saved,lost,round(process_time()-start,1))


if __name__=='__main__':
    globals()[sys.argv[1]]()
