"""Can the arm react once it knows how a deep bounce has changed?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2218_bounce_phase as E
from .tt4_transfer_trial import _hash,_read,_write

U = E.B.U
C,P,L,R,W = U.C,U.P,U.L,U.C.R,U.W
ROOT = Path('artifacts/tt2230_postbounce_authority')
PLAN = ROOT/'protocol.json'
DELAYS = [-3,0,1]
PULSES = [-.42,-.14,.14,.42]


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(R.__file__),Path(E.__file__),E.PLAN,E.DATA,E.B.DATA,E.B.PLAN,
             U.PLAN,C.PLAN,C.P.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(U.PLAN)['pins'],**W.T.G.B.A.pins(files)},delays=DELAYS,pulses=PULSES,
        method='Historical diagnostic only. Start from TT2133 delayed winners. '
        'Change only ball height at onset by +1 or -1 mm. Run native trajectories '
        'with identical commands. Locate first control with upward true ball '
        'velocity. At that tick, one later, or three earlier test 20 signed '
        'one-axis pulses of three ticks, clipped to usual limits. Count any '
        'rescue among failed uncorrected trials and preserve unmodified wins. '
        'Privileged timing and hindsight are intentionally optimistic. No '
        'player sees a simulator signal. No adjusted trial is a live award.',
        gate='Try a public reversal reflex only if immediate pulses can '
        'recover at least half of displaced returns, and at least a quarter '
        'are still recoverable one control later.'))


def shifted(a,c,dz):
    c.restore(a)
    a.ball[2] += dz
    return type(c).capture(a,c.args)


def variants(u,j):
    h = np.broadcast_to(u,(len(DELAYS),5,len(PULSES),32,5)).copy()
    for k,offset in enumerate(DELAYS):
        start = j+offset
        assert 0<=start<30
        for axis in range(5):
            h[k,axis,:,start:start+3,axis] += np.array(PULSES)[:,None]
    return np.vstack([u[None],np.clip(h.reshape(-1,32,5),-.8,.8)])


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    old = C.load()
    a,m,sim = L.setup(slot)
    train,test = R.B.packets(m)
    rows = []
    with np.load(E.B.DATA) as f:
        states = f['s']
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in np.flatnonzero(old['legal'][:,96])[slot::4]:
            r,p,w,c,latch = (train+test)[i]
            t = w['ticks'][0]
            u = P.motion(t,m.limits,old['q'][i],old['eta'][i],old['z'][i,96],C.A.J)
            base,tr = R.trial(a,sim,c,latch,u)
            assert base['legal'][0]
            np.testing.assert_allclose(base['exit'][0],old['exit'][i,96],atol=1.e-10)
            for sign in (-1,1):
                changed = shifted(a,c,sign*.001)
                control,reference = R.trial(a,sim,changed,latch,u)
                z = reference[0]
                np.testing.assert_allclose(z[0,:6]-states[i,:6],[0,0,sign*.001,0,0,0],atol=1.e-12)
                j = int(np.flatnonzero(z[:,5]>0)[0])
                assert j>3 and z[j,2]<.87
                moves = variants(u[0],j)
                s,h = R.trial(a,sim,changed,latch,moves)
                for k in ('legal','approach','exit'):
                    np.testing.assert_allclose(s[k][0],control[k][0],atol=1.e-10)
                for k,offset in enumerate(DELAYS):
                    prefix = h[1+20*k:21+20*k,:j+offset+1,:11]
                    np.testing.assert_allclose(prefix-z[None,:j+offset+1,:11],0.,atol=1.e-10)
                rows.append(dict(i=i,sign=sign,j=j,legal=s['legal'],approach=s['approach'],
                                 exit=s['exit'],original=base['approach'][0,0],trace=z[:20,:11]))
            print(i,flush=True)
    path = ROOT/f'part-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(path.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(path)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
