"""Predict blade motion from public target and encoder history across launches."""
from pathlib import Path
from time import process_time
import sys

import numpy as np
from . import tt689_motor_identification as H, tt691_scheduled_tracking as F
from . import tt1155_practice_archive as A, tt1065_rotary_transfer as R
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1380_motor_history')
PLAN = ROOT/'protocol.json'
MODEL = ROOT/'model.npz'
CASES = [ROOT.parent/(x+'/summary.json') for x in ['tt1280_speed_practice','tt1303_left_windows']]
N = 128
ROLES = ['deployed','refit','larger','history']


def sources():
    return [r for f in CASES for r in _read(f)['rows']]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (H,F,A,R)]
    files += [Path(__file__),F.MODEL,A.SUMMARY,R.MODEL,*CASES]
    ids = {r['launch'] for r in sources()}
    files.extend(Path(r['f']) for r in sources())
    held = {A.finger(_read(Path(r['f']))['points'][r['j']]['shot']) for r in sources()}
    archive = _read(A.SUMMARY)
    train = [r for r in archive['points'] if r['launch'] not in ids and r['fingerprint'] not in held]
    for r in train:
        assert _hash(Path(r['source']))==archive['pins'][r['source']]
        files.append(Path(r['source']))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,train=train,method='Ridge on joint increments with local nonlinear features. '
        'Use TT1155 previous wins and failures, excluding TT1280 and TT1303 launch '
        'IDs and physical fingerprints. Fit all recorded motor transitions within '
        'the first 20 commands. Compare deployed TT691, TT689 refit, larger nonlinear '
        'fit and equal-size local features also seeing previous target change and '
        'penultimate movement. Predict five controls to the final full tick before '
        'touch from the actual reference changes. Compare with measured encoders '
        'and shared TT1065 pose. The test referee alone determines the endpoint. '
        'Deduplicate camera histories. Historical prediction test only.',
        gate='Require at least 20 percent lower RMS velocity vector error than '
        'deployed, no increase in position or normal error and a gain on both '
        'panels. Demand 10 percent further improvement over larger to credit memory.'))


def state(w):
    q,ref = [np.array([r[k][:5] for r in w['ticks'][:21]]) for k in ('q','ref')]
    return np.c_[q[2:],np.diff(q,axis=0)[1:],ref[2:]-q[2:],
                 np.diff(ref,axis=0)[1:],np.diff(q,axis=0)[:-1]]


def advance(s,u,v):
    return np.c_[s[:,:5]+v,v,s[:,10:15]+u-v,u,s[:,5:10]]


def layers(history):
    rng = np.random.default_rng(13801212)
    a = np.zeros((30,5*N))
    for j in range(5):
        block = rng.normal(size=(5,N))
        if not history:
            block[3:]=0.
        block *= np.geomspace(.35,6.,N)/np.linalg.norm(block,axis=0)
        a[np.array([5,10,25,15,20])+j,j*N:(j+1)*N] = block
    return a,rng.normal(size=5*N)*.6


def encode(s,u,a,b):
    z = np.c_[s,u]/np.repeat([1.,.035,.12,.06,.035,.06],5)
    if not a[15:25].any():
        z[:,15:25] = 0.
    return np.column_stack([np.ones(len(z)),z,np.tanh(z@a+b)])


def fit(samples,history):
    a,b = layers(history)
    s,y = [np.vstack([v[k] for v in samples]) for k in [slice(None,-1),slice(1,None)]]
    x = encode(s,y[:,15:20],a,b)
    w = np.linalg.solve(x.T@x+np.eye(x.shape[1])*len(x)*1.e-6,x.T@y[:,5:10])
    return a,b,w


def response(s,u,model):
    a,b,w = model
    return advance(s,u,encode(s,u,a,b)@w)


def training(p):
    samples = []
    for r in p['train']:
        doc = _read(Path(r['source']))
        pt = doc.get('points',[doc.get('point')])[r['point']]
        assert A.finger(pt['shot'])==r['fingerprint']
        samples.extend(state(w) for w in pt['windows'])
    return samples


def tests():
    seen = set()
    for r in sources():
        if r['source'] in seen:
            continue
        seen.add(r['source'])
        p = _read(Path(r['f']))['points'][r['j']]
        h = p['placements']['delivered'][r['k']]['near_contact']
        if h is None:
            continue
        w = p['windows'][r['k']]
        j = h['step']-w['t']-1
        if j<7 or j>20 or j>=len(w['ticks']):
            continue
        yield r, state(w)[j-7:j-1]


def errors(arm,y,s):
    def pose(v):
        last,now = arm.pose(np.vstack([v[:,:5]-v[:,5:10],v[:,:5]])).reshape(2,len(v),6)
        return now[:,:3],60*(now[:,:3]-last[:,:3]),now[:,3:]
    actual,pred = pose(y),pose(s)
    pos,vel,n = (a-b for a,b in zip(actual,pred))
    return np.c_[1000*np.linalg.norm(pos,axis=1),np.linalg.norm(vel,axis=1),
                 np.degrees(2*np.arcsin(np.minimum(1.,np.linalg.norm(n,axis=1)/2)))]


def score(seq,models):
    arm = R.Arm()
    result = []
    for m in models:
        s = seq[:,0].copy()
        for v in seq[:,1:].transpose(1,0,2):
            u = v[:,15:20]
            if m[0].shape[0]==20:
                s = advance(s,u,H.step(s[:,:15],u,m)[:,5:10])
            else:
                s = response(s,u,m)
        result.append(errors(arm,seq[:,-1],s))
    return np.stack(result,axis=1)


def run():
    start = process_time()
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    samples = training(p)
    with np.load(F.MODEL) as f:
        models = [(f['a'],f['b'],f['readout'])]
    models.append(H.learn([s[:,:15] for s in samples],'motor'))
    models.extend(fit(samples,h) for h in (False,True))
    np.savez_compressed(MODEL,**{f'{name}_{k}':v for name,m in zip(ROLES,models)
                                 for k,v in zip('abw',m)})
    rows,seq = zip(*tests())
    err = score(np.stack(seq),models)
    mask = np.array([r['panel']==1301 for r in rows])
    def measure(x):
        return np.sqrt(np.mean(x**2,axis=0)).tolist()
    t = measure(err)
    panels = [measure(err[v]) for v in (~mask,mask)]
    passed = [bool(t[k][1]<=.8*t[0][1] and t[k][0]<=t[0][0] and t[k][2]<=t[0][2]
               and all(s[k][1]<s[0][1] for s in panels)) for k in range(1,4)]
    stats = dict(samples=len(samples),transitions=sum(len(v)-1 for v in samples),n=len(rows),
                 rms=t,panels=panels,passed=passed,memory=t[3][1]<=.9*t[2][1])
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),model=_hash(MODEL),stats=stats,
        rows=[dict(panel=r['panel'],launch=r['launch'],source=r['source'],errors=e.tolist())
              for r,e in zip(rows,err)],cpu=process_time()-start))


if __name__=='__main__':
    for action in sys.argv[1:]:
        globals()[action]()
