"""Learn one shared correction to the camera-dependent stroke from outcomes."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2135_delayed_transfer as F
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2150_shared_finish')
PLAN = ROOT/'protocol.json'
A,P,R,H,L,T,K,D,W = F.A,F.P,F.R,F.H,F.L,F.T,F.K,F.D,F.W
ROLES = ('both','wins','zero')
SEED = 21501212
SCALES = (.55,.45,.34,.23,.16,.10)


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (F,A,P,R,H,L,T,K,D,W,T.C.F.B)]
    files += [Path(__file__),P.PLAN,P.ROOT/'summary.json',F.PLAN,F.ROOT/'original.npz',
              F.ROOT/'summary.json',K.DATA,K.G.LIMITS]
    _write(PLAN,dict(pins=W.T.G.B.A.pins(files),seed=SEED,scales=SCALES,roles=ROLES,
        method='Use one correction for all public deep alerts after the first six '
        'neutral commands. The posture and timing still depend on the camera. '
        'Start from the mean of TT2133 delayed winners on the first 31 only. '
        'Select a single offset for all shots each round, using 16 paired '
        'perturbations plus current, for six rounds. Compare binary awards, '
        'awards plus partial credit for closer failures, and both outcomes '
        'without the TT2133 prior. Test the final correction once per held shot. '
        'Include prior alone, zero, plus phase shifts for sensitivity only. '
        'Development only. Both held panels informed earlier design decisions.',
        gate='Look for at least four of twelve and two of six at nominal phase, '
        'two above both prior and baseline overall. Credit prior or feedback '
        'only for at least two extra on held compared with matched ablation.'))


def prior():
    with np.load(F.ROOT/'original.npz') as f:
        assert np.all(f['indices']<31)
        return f['params'].mean(0)


def choose(role,obs):
    legal,cost = obs.transpose(1,0,2)
    partial = np.where(legal,0.,.4*np.exp(-np.maximum(cost,0.)/2))
    return int(np.argmax((legal+(0 if role=='wins' else partial)).sum(0)))


def proposals(center,noise):
    return center+np.concatenate([np.zeros((1,10)),noise,-noise])


def run(role):
    a,m,sim = L.setup(ROLES.index(role))
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    train,test = R.B.packets(m)
    optics = R.B.Z.E.bank()[2]
    def prepare(row):
        r,p,w,c,latch = row
        t = w['ticks'][0]
        q,eta = K.predict(t['x'],optics)
        prefix = R.baseline(t,m.limits,optics)[:A.J]
        return c,latch,prefix,A.prefix_goals(t,m.limits,prefix)[-1],q,eta
    def score(rows,z,shifts=(0,)):
        obs = []
        for c,latch,prefix,ref,q,eta in rows:
            u = np.concatenate([A.finish(prefix,ref,m.limits,q,eta+j,z) for j in shifts])
            s = D.score(a,sim,c,latch,u)
            obs.append([s['legal'],T.C.F.B.cost(s)])
        return np.stack(obs)
    rng = np.random.default_rng(SEED)
    center = np.zeros(10) if role=='zero' else prior()
    obs = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        batch = list(map(prepare,train))
        for scale in SCALES:
            z = proposals(center,rng.normal(0,scale,(8,10)))
            result = score(batch,z)
            k = choose(role,result)
            obs.append(result)
            center = z[k]
            print(role,scale,k,result[:,0,[0,k]].sum(0),flush=True)
        y = score(list(map(prepare,test)),np.stack([np.zeros(10),prior(),center]),(0,-1,1))
    f = ROOT/f'{role}.npz'
    np.savez_compressed(f,obs=obs,center=center,test=y)
    _write(f.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(f)))


def report():
    files = [PLAN]
    stats = {}
    with np.load(F.ROOT/'original.npz') as f:
        original = f['legal'][:,0]
    for role in ROLES:
        f = ROOT/f'{role}.npz'
        files.extend([f,f.with_suffix('.json')])
        assert _read(f.with_suffix('.json'))==dict(plan=_hash(PLAN),data=_hash(f))
        with np.load(f) as d:
            rng = np.random.default_rng(SEED)
            v = np.zeros(10) if role=='zero' else prior()
            counts = []
            for scale,o in zip(SCALES,d['obs'],strict=True):
                k = choose(role,o)
                z = proposals(v,rng.normal(0,scale,(8,10)))
                v = z[k]
                if counts:
                    np.testing.assert_allclose(o[:,:,0],last,atol=1.e-9)
                last = o[:,:,k]
                counts.append(int(last[:,0].sum()))
            np.testing.assert_array_equal(v,d['center'])
            y = d['test'][:,0].reshape(18,3,3).astype(bool)
            np.testing.assert_array_equal(y[:,0,0],original)
            if role=='both':
                controls = y[:,:,:2]
            np.testing.assert_array_equal(controls,y[:,:,:2])
            stats[role] = dict(training=counts,
                nominal=[y[:12,0].sum(0).tolist(),y[12:,0].sum(0).tolist()],
                stable=y.all(1).sum(0).tolist(),total=int(y[:,0,2].sum()))
    b = stats['both']
    passed = b['nominal'][0][2]>=4 and b['nominal'][1][2]>=2 and b['total']>=2+int(controls[:,0].sum(0).max())
    return dict(pins=W.T.G.B.A.pins(files),stats=stats,passed=passed,
        prior_gain=b['total']-stats['zero']['total'],feedback_gain=b['total']-stats['wins']['total'])


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'],s['passed'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
