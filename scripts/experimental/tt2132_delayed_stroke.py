"""How long can a player postpone the onset of a known winning joint program?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2131_response_window as R, tt2091_deep_native as V
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2132_delayed_stroke')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'delay.npz'
H,L,W,K,T,D = R.H,R.L,R.W,R.K,R.T,R.D
OFFSETS = [0,2,4,6,8,10,12]
MODES = ['reference','rates']


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(R.__file__),R.PLAN,R.DATA,R.ROOT/'summary.json',H.U.P.DATA,
             V.ROOT/'summary.json',V.H.ROOT/'summary.json',H.U.P.PLAN]
    paths.extend(H.U.P.ROOT/f'part-{j}.json' for j in range(3))
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),modes=MODES,offsets=OFFSETS,
        method='Use the 23 TT2105 practice wins and six TT2090 camera teacher '
        'wins only. Keep the zero-offset camera stroke through the selected '
        'prefix length. Then copy winning future rates or pursue the winning '
        'reference sequence with saturation. Include every loss and check '
        'every public prefix. Examine whether late sensing could recover the '
        'teacher trajectory. No use of these labels for policy assessment.',
        gate='Consider whole stroke feedback at the latest nonzero offset retaining '
        'at least 75 percent of earlier winners and four of the six later ones.'))


def switch(base,teacher,ref,limits,j):
    # The reference is available from the player. Recover the sequence of
    # reference goals implied by the known program, respecting joint stops.
    stride,lo,hi = limits[:,:5]
    goals = []
    q = np.array(ref[:5])
    for rate in teacher:
        q = np.clip(q+stride*rate,lo,hi)
        goals.append(q)
    current = np.array(ref[:5])
    out = base.copy()
    for i in range(len(base)):
        if i>=j:
            out[i] = np.clip((goals[i]-current)/stride,-.8,.8)
        current = np.clip(current+stride*out[i],lo,hi)
    return out


def run():
    design()
    a,m,sim = L.setup(2)
    train,test = R.B.packets(m)
    teach = [(r,train[r['i']],r['z']) for r in H.U.P.lessons() if r['paid']]
    teach.extend((r,v,r['optical']['z']) for r,v in zip(
        _read(V.H.ROOT/'summary.json')['rows'][15:],test[-6:],strict=True))
    optics = R.B.Z.E.bank()[2]
    out = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for r,(src,p,w,c,latch),z in teach:
            assert src['prefix']==r['prefix']
            t = w['ticks'][0]
            q,eta = K.predict(t['x'],optics)
            base,teacher = T.motion(t['ref'],m.limits,q,eta,np.stack([np.zeros(10),z]))
            moves = [base]
            for j in OFFSETS:
                moves.extend([switch(base,teacher,t['ref'],m.limits,j),np.vstack([base[:j],teacher[j:]])])
            s,tr = R.trial(a,sim,c,latch,np.stack(moves))
            assert s['legal'][1:3].all()
            for i,j in enumerate(OFFSETS):
                np.testing.assert_allclose(tr[1+i*2:3+i*2,:j+1,6:11]-tr[:1,:j+1,6:11],0.,atol=1.e-9)
            out.append(dict(legal=s['legal'],approach=s['approach'],exit=s['exit'],launch=src['launch']))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in out]) for k in out[0]})
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)


def report():
    with np.load(DATA) as f:
        y = f['legal'].astype(bool)
    z = y[:,1:].reshape(29,len(OFFSETS),2)
    assert z[:,0].all()
    stats = {}
    for j,name in enumerate(MODES):
        early,late = z[:23,:,j].sum(0),z[23:,:,j].sum(0)
        stats[name] = dict(early=early.tolist(),late=late.tolist(),
            latest=max(k for k,a,b in zip(OFFSETS,early,late,strict=True) if a>=.75*23 and b>=4))
    return dict(plan=_hash(PLAN),data=_hash(DATA),base=int(y[:,0].sum()),stats=stats)


if __name__=='__main__':
    run()
