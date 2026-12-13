"""Learn a scalar practice grade from an optical packet and arm motion."""
from functools import lru_cache
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from . import tt2321_body_samples as B
from .tt4_transfer_trial import _read,_write,_hash

S = B.S
ROOT = Path('artifacts/tt2322_body_grade')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'scores.npz'
MODES = ['body','coarse','command','binary']
SEED = 23221213
UNIT = np.pi/2048


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(B.__file__),B.PLAN]+[
        B.ROOT/f'part-{j}.{ext}' for j in range(3) for ext in ('npz','json')]
    _write(PLAN,dict(pins={**_read(B.PLAN)['pins'],**S.W.T.G.B.A.pins(files)},modes=MODES,seed=SEED,
        method='Use only TT2310 earlier practice. Regress bounded teacher cost '
        'including wins and failures with randomized trees. Inputs are stereo '
        'onset and observed joint positions around TT2034 expected time, or '
        'requested positions with a two-step delay. Compare rounded encoders '
        'at 4096 bins per revolution and binary award labels. No trace time, '
        'contact or exit information in features. Abstain on incomplete body '
        'windows using the command model. Evaluate order of failed contacts '
        'within each held approach on identical first six options and then '
        'all 24 adaptive attempts as secondary. Score first six one-shot '
        'command rankings separately. Comparator is the existing first TT2051 '
        'choice. These are practice reissues, not new games.',
        gate='Continue body feedback if mean within-shot pair agreement exceeds '
        '60 percent on failed contacts in both first-six panels and is above '
        'command alone in both. Also report available-pair agreement. Continue '
        'direct command choice if two more wins than baseline on each panel.'))


@lru_cache(maxsize=1)
def arm():
    return S.W.V.R.Arm()


def features(x,eta,q,ref,mode):
    # q[j] is read before command j. ref[j] is the goal that command j issues.
    # Neither the final array length nor any simulator event indexes this sample.
    center = np.floor(eta).astype(int)
    j = center[:,None]+np.arange(-2,2)
    assert j.min()>=2 and j.max()<32
    series = ref if mode=='command' else q
    frame = series[np.arange(len(x))[:,None],j-(2 if mode=='command' else 0)]
    valid = np.isfinite(frame).all((1,2))
    frame = np.nan_to_num(frame)
    if mode=='coarse':
        frame = np.round(frame/UNIT)*UNIT
    b = arm().pose(frame.reshape(-1,5)).reshape(len(x),4,6)
    b[:,:,3:] *= np.sign(b[:,:,4:5])
    # Predict free flight from the optical onset at each sample, anchored at
    # the receive line. Use the last three samples to form velocity proxies.
    packet,idx = np.unique(x,axis=0,return_inverse=True)
    flight = np.stack([S.W.V.flight(v) for v in packet])[idx]
    lateral,h,t,vx,vy,vz = flight.T
    dt = j[:,1:]/60.-t[:,None]
    ball = np.stack([lateral[:,None]+vx[:,None]*dt,-1.53+vy[:,None]*dt,
                     h[:,None]+vz[:,None]*dt-4.905*dt**2],axis=2)
    diff = ball-b[:,1:,:3]
    normal = b[:,1:,3:]
    offset = (normal*diff).sum(2)
    radial = np.linalg.norm(np.cross(diff,normal),axis=2)
    speed = (normal*np.diff(b[:,:,:3],axis=1)).sum(2)*60
    dz = (np.diff(b[:,:,2],axis=1))*60
    side = np.where(lateral<0,-1.,1.)
    diff[:,:,0] *= side[:,None]
    normal[:,:,0] *= side[:,None]
    obs = np.concatenate([diff,normal,np.stack([offset,radial,speed,dz],2)],2)
    return np.c_[abs(lateral),h,t,vx*side,vy,vz,obs.reshape(len(x),-1)],valid


def extract(d,mode):
    return features(d['x'],d['eta'],d['q'],d['ref'],mode)


def train(d,mode):
    a = d['k']<14
    score = np.where(d['paid'],1.,np.exp(-np.maximum(d['cost'],0.)/3.))
    if mode=='binary':
        score = d['paid'].astype(float)
    x,valid = extract({k:v[a] for k,v in d.items()},mode)
    model = ExtraTreesRegressor(n_estimators=96,min_samples_leaf=5,max_features=.75,
                                random_state=SEED,n_jobs=1)
    return model.fit(x[valid],score[a][valid])


def concordance(actual,pred,eligible):
    n,count,values = 0,0,[]
    for u,v,g in zip(actual,pred,eligible,strict=True):
        i,j = np.triu_indices(len(g),1)
        include = g[i]&g[j]&(u[i]!=u[j])
        sign = np.sign((u[j]-u[i])*(v[i]-v[j]))[include]
        if len(sign):
            values.append(.5+.5*sign.mean())
            n += len(sign)
            count += int(sum(sign==0))
    return dict(cases=len(values),pairs=n,ties=count,agreement=float(np.mean(values)) if values else None)


def run():
    design()
    d = B.load()
    hold = d['k']>=14
    later = {k:v[hold] for k,v in d.items()}
    scores = []
    for mode in MODES:
        model = train(d,mode)
        x,valid = extract(later,mode)
        scores.append(model.predict(x))
        if mode=='body':
            keep = valid
        elif mode=='command':
            assert valid.all()
        else:
            np.testing.assert_array_equal(keep,valid)
    scores = np.stack(scores)
    scores[:,~keep] = scores[2,~keep]
    np.savez_compressed(DATA,scores=scores,keep=keep)
    s = report()
    _write(ROOT/'summary.json',s)
    for k,g in s['groups'].items():
        print(k,g['base'],g['picked'],g['valid'])
        print({m:[v['first'],v['all']['agreement']] for m,v in g['order'].items()})
    print(s['body'],s['direct'])


def report():
    d = B.load()
    with np.load(DATA) as f:
        v,keep = f['scores'].reshape(4,63,24),f['keep'].reshape(63,24)
    assert np.all(np.isfinite(v)) and np.all(v[:,~keep]==v[2,~keep])
    cost,hit,paid = (d[k][d['k']>=14].reshape(63,24) for k in ('cost','hit','paid'))
    groups = {}
    for tag,sl in [('rapid',slice(20)),('drill',slice(20,63))]:
        fault = (hit&~paid)[sl]
        order = {}
        for j,mode in enumerate(MODES):
            def compare(n,g):
                return concordance(cost[sl,:n],v[j,sl,:n],g[:,:n])
            order[mode] = dict(first=compare(6,fault),available=compare(6,fault&keep[sl]),
                               all=compare(24,fault),failures=compare(6,~paid[sl]))
        pick = v[2,sl,:6].argmax(1)
        won = paid[sl][np.arange(len(pick)),pick]
        groups[tag] = dict(order=order,valid=[int(keep[sl].sum()),int(keep[sl].size)],
            base=int(paid[sl,0].sum()),picked=int(won.sum()),any=int(paid[sl,:6].any(1).sum()),
            saved=int((won&~paid[sl,0]).sum()),lost=int((~won&paid[sl,0]).sum()))
    def check(order):
        return order['body']['first']['agreement']>max(.60,order['command']['first']['agreement'])
    return dict(data=_hash(DATA),plan=_hash(PLAN),groups=groups,
        body=all(check(g['order']) for g in groups.values()),
        direct=all(g['picked']>=g['base']+2 for g in groups.values()))


if __name__=='__main__':
    run()
