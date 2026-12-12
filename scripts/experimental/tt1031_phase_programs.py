"""Learn shared phase-indexed whole-arm adjustments by structured practice."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt1030_strike_planes as P
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1031_phase_programs')
PLAN = ROOT/'protocol.json'
SEED = 1031121226
D = 16
NAMES = ('fast_right','fast_other','slow','low','wide_left','wide_right','other')
POLICY = ROOT/'policy.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    old = _read(P.ROOT/'summary.json')
    assert not old['advance'] and old['capacity']==9
    files = [Path(__file__),P.PLAN,P.ROOT/'summary.json',Path(P.__file__),
             Path(P.B.C.__file__),P.B.C.L.F.CPP,P.R.PLAN,P.R.TEST,P.R.FIXTURE]
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN,dict(pins=pins,seed=SEED,groups=NAMES,
        method='TT1030 missed its coverage gate. Start over with shared, smooth '
        'adjustments to every joint drive in the active movement. TT969 unusual '
        'observations only. Partition by public estimated time remaining, height '
        'and side. Train one timing delay plus three whole-stroke coefficients '
        'per joint simultaneously on all arrivals of each class. Four rounds of '
        'opposing multivariate changes with elite covariance updates. Optimize '
        'legal gains minus twice lost wins. Break ties by mean teacher miss cost '
        'and smaller changes. Challenge up to six leaders with four symmetric '
        'small changes each. A class must have >=2 nominal net points and mean '
        'perturbed benefit >0 to activate. The unknown continuation is the '
        'archived optical drive in this offline scorer. The online formula uses '
        'the current and earlier drives only. No TT994 input in the fit.',
        gate='For the independent transfer study require >=10 net nominal saves '
        'with <=3 losses and >=6 mean net over perturbed programs. Record '
        'activation, accessibility and strength of retained wins. No threshold '
        'adjustment or new practice on the held roster.'))


def group(key):
    time,x,z = key[:3]
    if time<=8.5:
        return 0 if x>.25 else 1
    if time>14.:
        return 2
    if z<1.015:
        return 3
    if x<-.30:
        return 4
    return 5 if x>.30 else 6


def movement(d,time,z):
    """Causal evaluation for a batch of phase programs, in feedback-drive units."""
    z = np.atleast_2d(z)
    i = np.arange(len(d))
    phase = (i+.5)/max(3.,time)
    window = np.clip((1.3-phase)*4.,0.,1.)
    basis = np.cos(np.outer(np.minimum(phase,1.),np.pi*np.arange(3))) * window[:,None]
    # No advance to a future controller output is allowed.
    delay = np.clip(z[:,0:1]*(i+.5),0.,2.)*window
    source = np.maximum(0.,i-delay)
    j = source.astype(int)
    hi = np.minimum(j+1,i)
    warped = d[j]+(source-j)[:,:,None]*(d[hi]-d[j])
    return warped + basis @ z[:,1:].reshape(-1,3,5)


def terms(legal, paid):
    gains = legal[~paid].sum(0)
    losses = (~legal[paid]).sum(0)
    return gains, losses, gains-2*losses


def acquire(judge, ids, keys, seed):
    paid = judge.paid[ids]
    rng = np.random.default_rng(seed)
    def grade(z):
        results = [judge.score(i,movement(judge.prior[i],keys[i][0],z)) for i in ids]
        return tuple(np.stack(x) for x in zip(*results))
    std = np.array([.14]+[.19]*5+[.17]*5+[.115]*5)
    mean = np.zeros(D)
    cov = np.diag(std**2)
    history = []
    nominal = np.array([np.zeros(D),np.r_[.20,np.zeros(D-1)]])
    for loop in range(4):
        perturb = rng.normal(size=(15,D))@np.linalg.cholesky(cov).T
        z = np.vstack([nominal,mean+perturb,mean-perturb])
        y,cost = grade(z)
        gains,losses,reward = terms(y,paid)
        # The instructor's separation/distance cost breaks reward ties only.
        penalty = np.mean(np.clip(cost,0.,30.),axis=0)/35.+.01*np.linalg.norm(z,axis=1)
        order = np.argsort(penalty-reward)
        history.append(dict(z=z.tolist(),legal=y.tolist(),cost=cost.tolist(),order=order.tolist()))
        top = order[:8]
        nominal = z[top]
        mean = nominal.mean(0)
        cov = .45*cov+.55*np.cov(nominal.T)+np.diag((.12*std)**2)
        if loop==1 and not np.any(gains):
            break
    top = top[:6]
    noise = rng.normal(size=(2,D))*.15*std
    challenge = z[top,None]+np.concatenate([noise,-noise])[None]
    perturbed,_ = grade(challenge.reshape(-1,D))
    confirmed = perturbed.reshape(len(ids),len(top),4)
    g,l,u = terms(confirmed,paid)
    stable = u.mean(1)
    candidates = [k for k in range(len(top)) if reward[top[k]]>=2 and stable[k]>0]
    choice, result = None,None
    if candidates:
        j = max(candidates,key=lambda k:reward[top[k]]+stable[k])
        h = top[j]
        choice = z[h].tolist()
        result = dict(index=int(j),saved=int(gains[h]),lost=int(losses[h]),
                      noise_saved=float(g[j].mean()),noise_lost=float(l[j].mean()))
    ledgers = np.concatenate([v['legal'] for v in history],1)
    return dict(ids=ids.tolist(),paid=paid.tolist(),history=history,
                capacity=int(ledgers[~paid].any(1).sum()),challenge=confirmed.tolist(),
                noise=noise.tolist(),choice=choice,result=result)


def path(k):
    return ROOT/f'program-{k}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    a = P.world()
    with P.B.Y.course(a),P.B.S.C.NEAR.local.partner.enabled([]):
        judge = P.Referee(a)
        keys = np.array([P.Flight.view(h[-1,:6]) for h in judge.h])
        classes = np.array(list(map(group,keys)))
        files, policy, stats = [],[],[]
        for k,name in enumerate(NAMES):
            f = path(k)
            if not f.exists():
                start = process_time()
                ids = np.flatnonzero(classes==k)
                data = acquire(judge,ids,keys,SEED+k) if len(ids) and not judge.paid[ids].all() else dict(
                    ids=ids.tolist(),paid=judge.paid[ids].tolist(),choice=None,result=None,capacity=0)
                _write(f,dict(protocol=_hash(PLAN),group=name,**data,cpu=process_time()-start))
            data = _read(f)
            assert data['protocol']==_hash(PLAN)
            files.append(_hash(f))
            policy.append(data['choice'])
            stats.append({key:data[key] for key in ('group','ids','result','capacity','cpu')})
            print(name,len(data['ids']),data['capacity'],data['result'],round(data['cpu'],1),flush=True)
    _write(POLICY,dict(protocol=_hash(PLAN),policy=policy))
    def total(key):
        return sum(r['result'][key] for r in stats if r['result'])
    saved,lost = total('saved'),total('lost')
    robust = total('noise_saved')-total('noise_lost')
    ok = saved-lost>=10 and lost<=3 and robust>=6
    print(saved,lost,robust,ok,flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,policy=_hash(POLICY),
        stats=stats,saved=saved,lost=lost,robust=robust,advance=bool(ok),cpu=sum(r['cpu'] for r in stats)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
