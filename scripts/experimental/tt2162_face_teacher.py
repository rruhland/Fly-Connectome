"""Matched delayed practice with a face-impact objective for the teacher only."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2161_face_audit as B
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2162_face_teacher')
PLAN = ROOT/'protocol.json'
C = B.C
R,P,T,K,L,W = C.R,C.P,C.T,C.K,C.L,C.W


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(B.__file__),Path(C.__file__),B.ROOT/'summary.json',C.PLAN,P.PLAN]
    _write(PLAN,dict(pins={**_read(C.PLAN)['pins'],**W.T.G.B.A.pins(files)},
        method='Same TT2133 six-command rise, random draws and four batches of 24. '
        'Keep five elites. Use pre-impact teacher measurements to predict '
        'the exit for a face contact even on misses and rim hits. Favor an '
        'inward face hit, sufficient forward drive and a high arc. Give '
        'priority to awarded face returns only. Measure 16 perturbations per '
        'selection. The approximate restitution and slip were informed by '
        'TT2160 training cases. No probes from the held shots may train a player.',
        gate='Continue with face demonstrations for at least twelve training '
        'face winners, six stable and at least three face successes on held. '
        'Compare all awards separately. No policy promotion from teacher outcomes.'))


def cost(a,m,legal,v,z):
    f = B.features(a,m)
    predicted = m[:,3:6]+1.935*f['closing'][:,None]*f['normal']+[0.,.25,-.27]
    out = np.where(f['face'][:,None],v,predicted)
    target = np.broadcast_to([0.,2.65,4.73],out.shape).copy()
    target[:,0] = -m[:,0]
    error = np.linalg.norm((out-target)/[.70,.57,.95],axis=1)
    gap = np.maximum(0.,f['radial']-.061)
    bad = np.maximum(0.,.018-f['height'])
    loss = error+gap*80+bad*45+.30*(~f['face'])+.05*np.linalg.norm(z,axis=1)
    return np.where(f['face']&legal,-10.+np.minimum(9.,loss),loss)


def practice(a,m,sim,row,i,optics):
    r,p,w,c,latch = row
    t = w['ticks'][0]
    q,eta = K.predict(t['x'],optics)
    noise,verify = P.innovations(i)
    avg,cov = np.zeros(10),np.eye(10)
    samples = []
    for j in range(5):
        if j==4:
            z = verify+elite[0]
        else:
            z = avg+noise[j]@np.linalg.cholesky(cov).T
            if j:
                z[:5] = elite
            else:
                z[0] = 0
        moves = P.motion(t,m.limits,q,eta,z,C.A.J)
        s,motion = C.trial(a,sim,c,latch,moves)
        loss = cost(s['approach'],motion,s['legal'],s['exit'][:,2:5],z)
        samples.append(dict(z=z,motion=motion,loss=loss,legal=s['legal'],approach=s['approach'],exit=s['exit']))
        if j<4:
            elite = z[np.argsort(loss,kind='stable')[:5]]
            avg = elite.mean(0)
            cov = .22*cov+.78*np.cov(elite.T)+.001*np.eye(10)
    return dict(i=i,**{k:np.concatenate([s[k] for s in samples]) for k in samples[0]})


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(slot)
    train,test = R.B.packets(m)
    optics = R.B.Z.E.bank()[2]
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,49,4):
            d = practice(a,m,sim,(train+test)[i],i,optics)
            rows.append(d)
            print(i,d['legal'][96],d['loss'][96],flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(f.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(f)))


def load():
    from unittest.mock import patch
    with patch.multiple(C,ROOT=ROOT,PLAN=PLAN):
        return C.load()


def report():
    d = load()
    old = C.load()
    files = [PLAN]+[ROOT/f'part-{i}.{k}' for i in range(4) for k in ('npz','json')]
    for k in ('z','motion','approach','legal','exit'):
        np.testing.assert_array_equal(d[k][:,:24],old[k][:,:24])
    for i in range(49):
        loss = cost(d['approach'][i],d['motion'][i],d['legal'][i],d['exit'][i,:,2:5],d['z'][i])
        np.testing.assert_allclose(loss,d['loss'][i])
        assert abs(loss[:96].min()-loss[96])<1.e-9
    f = B.features(d['approach'],d['motion'])
    y = d['legal'].astype(bool)
    face = f['face']&y
    def counts(ids):
        won = face[ids,96]
        return dict(legal=int(y[ids,96].sum()),face=int(won.sum()),
            stable=int((won&(face[ids,97:].sum(1)>=12)).sum()),
            available=int(y[ids,:96].any(1).sum()),
            first=[int(face[ids,:j].any(1).sum()) for j in (24,48,72,96)])
    groups = dict(train=counts(slice(31)),fourth=counts(slice(31,43)),varied=counts(slice(43,49)))
    passed = (groups['train']['face']>=12 and groups['train']['stable']>=6 and
              groups['fourth']['face']+groups['varied']['face']>=3)
    return dict(pins=W.T.G.B.A.pins(files),groups=groups,passed=passed)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['groups'],s['passed'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
