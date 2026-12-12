"""Learn a pooled motor correction from the range of successful incoming flights."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1081_late_cut as L, tt1037_practice_cuts as H
from .tt4_transfer_trial import _read, _write, _hash

A,X = L.A,L.X
ROOT = Path('artifacts/tt1082_capture_policy')
PLAN = ROOT/'protocol.json'
MODEL = ROOT/'controller.npz'
OUT = ROOT/'evaluation.npz'
METHODS = ('prior','pooled','center','half1','half2','geometry','reversed','local')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(L.ROOT/'summary.json')['advance']
    paths = [Path(__file__),Path(L.__file__),L.PLAN,L.CASE,L.ROOT/'summary.json',
             A.PLAN,A.DATA,Path(A.T.__file__),Path(H.__file__),H.PLAN,H.OBS,H.REF,
             *A.files(A.B)]
    _write(PLAN,dict(methods=METHODS,
        pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in paths},
        method='Treat each perturbed movement as a potential initial drive. For each '
        'translated arrival, reward a legal return plus the local range of legal '
        'returns under a 17 mm horizontal Gaussian. Teach the direction of supported '
        'improvement in public-model paddle offset and exit speed. Pool ridge '
        'statistics across launches. Two additional readouts predict original success '
        'and remaining gain. Apply one damped differential edit in the public joint '
        'basis. No scoring, lookup, search or teacher feedback in the action function. '
        'At TT969 exclude the complete launch of each decision. Compare center-only, '
        'both independent halves, geometric-only and sign reversal. Local deliberately '
        'trains on the same flight with center removed as an interpolation control. '
        'Train final models on TT969 and apply once to TT957 on distinct launches. '
        'No local control on TT957. Use the same optical +6 unusual subset and only '
        'historical +10 committed drives. Keep all other movements unchanged. '
        'Grade center with TT951. Report approximate 49-shift capture around the '
        'issued command as a sensitivity diagnostic only. This is isolated replay.',
        gate='Require all unchanged reference awards to reproduce, >=3 net gains '
        'on each cohort, <=1 regression on each, no lost opening, and more total wins '
        'than geometric, center or reversed, with increased total capture. Otherwise '
        'no fresh trial. No TT994 cases.'))


def features(x,z):
    """Current perceived contact only, for both practice and issued movement."""
    t = z[...,0,None]
    pos = x[...,:3]+x[...,3:]*t-t*t*[0.,0.,4.905]
    n = z[...,5:8]
    off = z[...,1:4]
    rel = (off-n*np.sum(n*off,axis=-1,keepdims=True))[...,[0,2]]
    v = z[...,18:21]
    pred = np.concatenate([rel,v],-1)/A.B.SCALE
    # Approximate drag for an incoming velocity and face estimate. These are
    # features, not a search over alternative gestures.
    root = np.sqrt(np.maximum(.01,v[...,2:3]**2+19.62*(pos[...,2:3]-.765)))
    flight = (v[...,2:3]+root)/9.81
    travel = flight/(1.+.08*np.maximum(0.,v[...,1:2])*flight)
    land = pos[...,:2]+travel*v[...,:2]
    err = np.concatenate([rel/.058,(land-[0.,.67])/[.60,.53]],axis=-1)
    radius = np.linalg.norm(rel,axis=-1,keepdims=True)/.065
    hinge = err-np.clip(err,-.66,.66)
    radial = rel/.058*np.clip(radius-.55,0.,1.)
    f = np.concatenate([np.ones_like(t),err,np.abs(err),hinge,np.abs(hinge),
                        radius,radial,(t-.10)/.08,(v-[0.,3.8,3.7])/[1.,1.,1.],
                        (z[...,14:17]-[0.,-3.6,-.25])/[.9,1.,1.],
                        (n[...,[0,2]]-[0.,.4])/[.16,.23],
                        (pos-[0.,-1.55,1.05])/[.35,.16,.12]],-1)
    return np.clip(f,-3.,3.),pred


def moments(x,z,xy,coeff,score):
    """Each launch contributes normal equations, with no data-driven scaling."""
    feature,endpoint = features(x,z)
    sq = np.sum((xy[:,None]-xy[None])**2,axis=2)
    kernel = np.exp(-.5*sq/.017**2)
    reward = .45*score+.55*(score@kernel)/kernel.sum(0)
    # A local arm variation needs robust support over its own incumbent.
    gap = np.maximum(0.,reward.T[:,None,:]-reward.T[:,:,None]-.06)
    nearby = np.exp(-np.sum((coeff[:,None]-coeff[None])**2,axis=2)/4.)
    weight = gap**2*nearby
    mass = weight.sum(2,keepdims=True)
    target = weight@np.swapaxes(endpoint,0,1)-mass*np.swapaxes(endpoint,0,1)
    target = np.swapaxes(target/np.maximum(mass,.16),0,1)
    gain = gap.max(2).T
    value = np.stack([reward,gain],axis=-1)
    # Reserve some credit for holding successful movements, but avoid
    # dominating the correction readout with cases that have no legal edits.
    support = .08+.92*np.clip(gain/.62,0.,1.)
    def accum(y,w):
        a = feature.reshape(-1,feature.shape[-1])
        at = a.T*w.ravel()/len(a)
        return at@a,at@y.reshape(len(a),-1)
    return (*accum(np.clip(target,-2.5,2.5),support),*accum(value,np.ones_like(gain)))


def bank(d,mask):
    return tuple(np.stack(v) for v in zip(*[
        moments(x[mask],z[:,mask],d['xy'][mask],c,y[:,mask])
        for x,z,c,y in zip(d['x'],d['z'],d['coeff'],d['screen'],strict=True)]))


def fit(table,rows):
    xx,xy,gg,gv = (a[rows].mean(axis=0) for a in table)
    reg = np.diag(np.r_[.001,np.full(len(xx)-1,.026)])
    return np.column_stack([np.linalg.solve(xx+reg,xy),np.linalg.solve(gg+reg,gv)])


def response(packet,model):
    f,_ = features(np.asarray(packet['x']),np.asarray(packet['z']))
    out = f@model
    if out[5]>=.68 or out[6]<=.20:
        return np.zeros(5),out
    j = np.array(packet['effect'])
    coeff = np.linalg.solve(j.T@j+.18**2*np.eye(5),j.T@out[:5])
    coeff *= 1.52
    coeff /= max(1.,np.linalg.norm(coeff)/2.65)
    return A.cap(packet,coeff[None])[0],out


def policies(d):
    all_shifts = np.ones(len(d['xy']),bool)
    center = np.all(d['xy']==0.,axis=1)
    full,thin,off = (bank(d,mask) for mask in (all_shifts,center,~center))
    first = np.isin(d['launch'],np.random.default_rng(1082).permutation(np.unique(d['launch']))[::2])
    def models(excluded=None):
        keep = d['launch']!=excluded
        pairs = [(full,keep),(thin,keep),(full,keep&first),(full,keep&~first)]
        if excluded is not None:
            pairs.append((off,~keep))
        return [fit(*pair) for pair in pairs]
    return models,first


def issue(packet,models):
    actions,readout = zip(*(response(packet,m) for m in models))
    physical,_ = A.T.target(packet,None)
    return np.stack([np.zeros(5),*actions[:4],physical,-actions[0],*actions[4:]]),readout


def testdata():
    rows = [(job['file'],job['point'],k) for job in _read(H.PLAN)['jobs'] for k in job['legs']]
    with np.load(H.OBS) as p,np.load(H.REF) as q:
        public,ref = dict(p),dict(q)
    return rows,public,ref


def grade(env,args,motions,xy,opening,index,launch,actions,readouts,paid):
    actual = X.reference(env,args,motions,np.zeros(2))['legal']
    screen = X.measure(env,args,motions,xy)[:,:,0]>0
    return dict(index=index,launch=launch,opening=opening,coeff=actions,diagnostic=readouts,
                screen=screen,legal=actual,paid=paid)


def report(rows):
    result = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    y,paid = result['legal'],result['paid'][:,None]
    n = y.shape[1]
    wins = y.sum(0)
    saves = (~paid&y).sum(0)
    losses = (paid&~y).sum(0)
    first = (paid&~y&result['opening'][:,None]).sum(0)
    area = result['screen'].sum((0,2))
    agree = int((y[:,0]==paid[:,0]).sum())
    s = dict(methods=METHODS[:n],roots=len(rows),launches=len(np.unique(result['launch'])),
             archive_agreement=agree,original=int(paid.sum()),wins=wins.tolist(),
             gains=saves.tolist(),losses=losses.tolist(),first_losses=first.tolist(),
             changes=np.any(abs(result['coeff'])>1e-10,axis=2).sum(0).tolist(),
             capture=area.tolist(),max_capture=len(rows)*result['screen'].shape[2],
             pass_cohort=bool(agree==len(y) and saves[1]-losses[1]>=3 and losses[1]<=1 and first[1]==0))
    print(s,flush=True)
    return result,s


def run():
    start = process_time()
    for path in (PLAN,A.PLAN,L.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(path)['pins'].items())
    d = L.data()
    models,half = policies(d)
    final = models()
    np.savez_compressed(MODEL,policy=final[0],center=final[1],half1=final[2],half2=final[3])
    a = X.F._world(0)
    X.compiled()
    cuts,packets = X.F._tt991_cuts(),A.games(A.T)
    cuts[L.INDEX] = L.replacement()
    sources = A.featuresources()
    with np.load(A.F.FIXTURE) as f:
        prior = f['prior']
    train,test = [],[]
    with X.F.H.U.Y.course(a),X.F.H.S.C.NEAR.local.partner.enabled([]):
        env = X.F._env(a)
        for i,launch,paid in zip(d['index'],d['launch'],d['paid'],strict=True):
            key,_ = sources[i]
            p = packets[key]
            actions,readouts = issue(p,models(launch))
            motions = A.drives(prior[i],p,actions)
            cut = cuts[i]
            cut.restore(a)
            train.append(grade(env,cut.args,L.late(motions) if i==L.INDEX else motions,
                         d['xy'],key[2]==0,i,launch,actions,readouts,paid))
        y,s = report(train)
        rows,public,ref = testdata()
        assert not set(public['launch'])&set(d['launch'])
        held = A.games(A.B)
        for i,key in enumerate(rows):
            if key not in held:
                continue
            p = held[key]
            actions,readouts = issue(p,final)
            motions = A.drives(ref['prior'][i,6:],p,actions)
            args = H.restore(a,i,1,public,ref)
            test.append(grade(env,args,motions,d['xy'],key[2]==0,i,public['launch'][i],
                              actions,readouts,ref['legal'][i]))
        t,h = report(test)
    total = np.array(s['wins'][:7])+h['wins']
    cap = np.array(s['capture'][:7])+h['capture']
    ok = s['pass_cohort'] and h['pass_cohort'] and total[1]>max(total[[2,5,6]]) and cap[1]>cap[0]
    np.savez_compressed(OUT,xy=d['xy'],half=half,**{'train_'+k:v for k,v in y.items()},
                        **{'test_'+k:v for k,v in t.items()})
    result = dict(protocol=_hash(PLAN),model=_hash(MODEL),evaluation=_hash(OUT),
                  launch_held=s,transfer=h,combined=total.tolist(),capture=cap.tolist(),
                  advance=bool(ok),cpu=process_time()-start)
    _write(ROOT/'summary.json',result)
    print(result['advance'],result['cpu'])


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
