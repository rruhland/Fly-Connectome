"""Two public motor adjustments after an identical eight-command approach."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2191_contact_steps as H,tt2163_inverse_contact as I
from .tt4_transfer_trial import _hash,_read,_write

C,R,L,W,B = H.C,H.R,H.L,H.W,H.B
ROOT = Path('artifacts/tt2192_rim_window')
PLAN = ROOT/'protocol.json'
J = 8
SHIFT = np.arange(-5,6)*.35
PAN = np.arange(-4,5)*.015
CENTER = 49
SRC = I.ROOT/'effects.npz'


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (H,C,I,B,C.T)]
    files += [Path(__file__),SRC,I.PLAN,I.ROOT/'summary.json',H.ROOT/'summary.json',C.H.DATA]
    _write(PLAN,dict(pins={**_read(H.ROOT/'summary.json')['pins'],**W.T.G.B.A.pins(files)},
        shift=SHIFT.tolist(),pan=PAN.tolist(),prefix=J,
        method='Begin with the actual TT2163 rim inverse including touched errors. '
        'Use the same eight commands on each case. Change only timing of the '
        'remaining ramp and pan offset. Record contact and exit, encoder '
        'prefix and outcome on each point of the grid. Preserve center results '
        'exactly. Look for reproducible areas of legal returns, separately from '
        'isolated points. Original TT2163 training examples in-sample. Both '
        'held sets are historical. This is teacher access only.',
        gate='Proceed to direct learning if the grid covers ten held shots '
        'and six have at least three consecutive successes along either axis.'))


def move(t,limits,q,eta,z,shift,pan):
    # Shift activates from J, leaving TT2133 preparation and two inverse
    # commands untouched. Restart the same reference ramp from current goals.
    base = I.P.motion(t,limits,q,eta,z,C.A.J)[0]
    ref = np.array(t['ref'][:5])
    stride,lo,hi = limits[:,:5]
    for rate in base[:J]:
        ref = np.clip(ref+stride*rate,lo,hi)
    adj = np.tile(z,(len(shift),1))
    adj[:,0] += pan/.095
    arm = 1. if q[0]>0 else -1.
    center = np.array(q)+adj[:,:5]*[arm*.095,.055,.055,.125,arm*.16]
    ramp = np.clip(np.array([.046,.059,.059,.055,-.02])+adj[:,5:]*[.032,.034,.034,.04,.035],
                   -.069,.069)*[arm,1.,1.,1.,arm]
    center[:,1:3] += .065
    out = np.broadcast_to(base,(len(adj),32,5)).copy()
    target = np.tile(ref,(len(adj),1))
    for j in range(J,32):
        phase = np.clip((j+1-eta-shift[:,None])+[2.,2.4,2.4,2.,1.6],-5,5)
        goal = np.clip(center+phase*ramp,lo,hi)
        out[:,j] = np.clip((goal-target)/stride,-.8,.8)
        target += out[:,j]*stride
    return out


def grid():
    return np.stack(np.meshgrid(SHIFT,PAN,indexing='ij'),axis=-1).reshape(-1,2)


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(slot)
    train,test = R.B.packets(m)
    optics = R.B.Z.E.bank()[2]
    fits = I.models(C.load())
    rows = []
    with np.load(SRC) as src,L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,49,4):
            r,p,w,c,latch = (train+test)[i]
            t = w['ticks'][0]
            q,eta = C.K.predict(t['x'],optics)
            z = I.predict(I.key(t,q,eta),fits[0])
            u = move(t,m.limits,q,eta,z,*grid().T)
            np.testing.assert_allclose(u[CENTER],src['moves'][i,1],atol=1.e-12)
            s,tr = R.trial(a,sim,c,latch,u)
            np.testing.assert_allclose(tr[:,:J+1,6:11]-tr[:1,:J+1,6:11],0.,atol=1.e-9)
            np.testing.assert_allclose(s['exit'][CENTER],src['exit'][i,1],atol=1.e-8)
            obs,motion = C.trial(a,sim,c,latch,u)
            np.testing.assert_array_equal(s['legal'],obs['legal'])
            rows.append(dict(i=i,legal=s['legal'],approach=s['approach'],exit=s['exit'],motion=motion,
                            prefix=tr[0,:J+1,6:16],q=q,eta=eta,z=z))
            print(i,int(s['legal'].sum()),flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(f.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(f)))


def load():
    parts = []
    for j in range(4):
        f = ROOT/f'part-{j}.npz'
        assert _read(f.with_suffix('.json'))==dict(plan=_hash(PLAN),data=_hash(f))
        with np.load(f) as d:
            parts.append(dict(d))
    ids = np.argsort(np.concatenate([d['i'] for d in parts]))
    d = {k:np.concatenate([u[k] for u in parts])[ids] for k in parts[0]}
    np.testing.assert_array_equal(d['i'],np.arange(49))
    return d


def report():
    d = load()
    files = [PLAN]+[ROOT/f'part-{j}.{ext}' for j in range(4) for ext in ('json','npz')]
    with np.load(SRC) as s:
        np.testing.assert_array_equal(d['legal'][:,CENTER],s['legal'][:,1])
    f = B.features(d['approach'],d['motion'])
    def counts(sl):
        y = d['legal'][sl].astype(bool)
        a = y.reshape(-1,len(SHIFT),len(PAN))
        time = (a[:,:-2]&a[:,1:-1]&a[:,2:]).any((1,2))
        pan = (a[:,:,:-2]&a[:,:,1:-1]&a[:,:,2:]).any((1,2))
        return dict(n=len(a),base=int(y[:,CENTER].sum()),covered=int(y.any(1).sum()),
            best=int(y.sum(0).max()),phase=int(a[:,:,4].any(1).sum()),pan=int(a[:,5].any(1).sum()),
            stable=int((time|pan).sum()),face=int((y&f['face'][sl]).any(1).sum()),
            rim=int((y&f['rim'][sl]).any(1).sum()),paid=int(y.sum()))
    stats = dict(train=counts(slice(31)),fourth=counts(slice(31,43)),varied=counts(slice(43,49)),
                 held=counts(slice(31,49)))
    return dict(pins=W.T.G.B.A.pins(files),stats=stats,
        passed=stats['held']['covered']>=10 and stats['held']['stable']>=6)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'],s['passed'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
