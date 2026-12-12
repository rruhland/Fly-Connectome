"""Is there a learnable region of coupled attainable impacts across actual native contrasts?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.spatial.distance import cdist
from . import tt707_full_window as D, tt697_anticipated_contact as C
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt739_impact_set')
PLAN = ROOT/'protocol.json'
B,H = D.B,C.H
NAMES = ('radius','mean_goal','region','pose_only','shuffled','forecast','nominal')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = D.check()
    src = D.ROOT/'summary.json'
    assert _read(src)['protocol']==_hash(D.PLAN) and len(p['cases'])==64
    files = [Path(__file__),Path(C.__file__),Path(D.__file__),Path(H.__file__),Path(C.O.__file__),
             C.O.MAP,D.PLAN,src,*[B.source(i,j) for i in range(64) for j in range(13)]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Independent Sol hypothesis after TT531. TT707 actual paid vs failed contrasts. '
        'Exclude suffixes shorter than 21 packets. Eight fixed folds by root index modulo eight. '
        'Fit response and impact score without any held parent. Use only incoming x at cue +10 '
        'and attained q through +20, no outgoing ball or native contact labels. Compare lower '
        'offset, distance from conditional mean successful pose and speed, and learned kernel '
        'ridge award surface on coupled geometry and estimated departure. Include pose and velocity '
        'without offset, permuted within-root labels, and forecast q from ten recorded changes '
        'of reference in a learned TT689 motor model. TT707 nominal grading as reference. '
        'These are achieved-state and known-command tests, no live action selector.',
        gate='Pursue this representation for control if actual impact score ranks >=85% of '
        'successes over faults, >=8 points above radius, mean goal and shuffled, with forecast '
        'ranking >=80% and at least 30 informative held parents. Equal weight per mixed root.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def extract():
    src = _read(D.ROOT/'summary.json')['rows']
    assert len(set(v['parent'] for v in src))==len(src)
    samples = []
    for row in src:
        i = row['i']
        for j,y in enumerate(row['paid']):
            v = _read(B.source(i,j))
            h = v['public_suffix']
            if len(h)<21:
                continue
            assert v['target']['legal']==y
            states = np.stack([B.body(h[k]['q'],h[k-1]['q'],h[k]['ref']) for k in range(1,21)])
            samples.append((i,j,h[10]['x'],states,y,-row['cost'][j]))
    return [np.asarray(a) for a in zip(*samples)]


def features(x,q,mapper):
    pose = mapper.predict(q.reshape(-1,5)).reshape(-1,11,6)
    z = C.strike(x,pose)
    normal = z[:,5:8]
    offset = z[:,1:4]
    tang = offset-normal*np.sum(normal*offset,axis=1,keepdims=True)
    radius = z[:,4]
    # Express approaching face speed at ball rather than only end-effector center.
    speed = z[:,11:14]
    goal = np.c_[normal[:,[0,2]]/.12,speed/.55]
    coupled = np.c_[tang[:,[0,2]]/.06,radius/.035,goal,z[:,17]/.75,z[:,18:21]/1.2]
    return goal,coupled,radius


def scores(train,target,x,y):
    # Smooth nonlinear region with no restriction to a single successful centroid.
    k = np.exp(-cdist(x[train],x[train],'sqeuclidean')/16.)
    alpha = np.linalg.solve(k+.12*np.eye(len(k)),y[train].astype(float)-.5)
    return np.exp(-cdist(x[target],x[train],'sqeuclidean')/16.)@alpha


def mean_goal(train,test,x,g,y):
    dist = cdist(x[test]/[.16,.31,.12,.88,.7,1.35],x[train&y]/[.16,.31,.12,.88,.7,1.35])
    weight = np.exp(-dist**2/2.)
    mu = weight@g[train&y]/weight.sum(1,keepdims=True)
    return -np.linalg.norm(g[test]-mu,axis=1)


def forecast(train,states):
    model = H.learn(list(states[train]),'motor')
    s = states[:,9]
    path = [s[:,:5]]
    for d in H.reference(states[:,9:]).transpose(1,0,2):
        s = H.step(s,d,model)
        path.append(s[:,:5])
    return np.stack(path,axis=1)


def fit(i,x,s,y,nominal):
    mapper = C.O.BodyMap()
    g,z,r = features(x,s[:,9:,:5],mapper)
    out = np.zeros((len(x),len(NAMES)))
    rng = np.random.default_rng(739)
    shuffled = y.copy()
    for a in np.unique(i):
        shuffled[i==a] = rng.permutation(y[i==a])
    for fold in range(8):
        test = i%8==fold
        train = ~test
        q = forecast(train,s)
        _,f,_ = features(x,q,mapper)
        out[test] = np.column_stack([-r[test],mean_goal(train,test,x,g,y),scores(train,test,z,y),
            scores(train,test,g,y),scores(train,test,z,shuffled),scores(train,test,f,y),nominal[test]])
    return out


def summarize(i,y,v):
    rows = []
    count = 0
    for a in np.unique(i):
        pos,neg = v[(i==a)&y],v[(i==a)&~y]
        if len(pos) and len(neg):
            margin = pos[:,None,:]-neg[None,:,:]
            rows.append((.5+.5*np.sign(margin)).mean((0,1)))
            count += len(pos)*len(neg)
    return dict(roots=len(rows),pairs=count,ranking=np.mean(rows,axis=0).tolist())


def run():
    check()
    start = process_time()
    i,j,x,s,y,nominal = extract()
    data = process_time()-start
    assert x.shape==(len(y),6) and y.dtype==bool
    v = fit(i,x,s,y,nominal)
    a = summarize(i,y,v)
    radius,mean,region,pose,shuffle,pred,upper = a['ranking']
    a.update(n=len(i),wins=int(sum(y)),cpu=process_time()-start,load_cpu=data,
             advance=region>=.85 and region>=max(radius,mean,shuffle)+.08 and pred>=.8 and a['roots']>=30)
    print(a)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),names=NAMES,stats=a,ids=np.c_[i,j].tolist(),
                                   legal=y.tolist(),scores=v.tolist()))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
