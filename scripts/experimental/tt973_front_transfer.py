"""Test cross-launch practice efficiency with the two earlier front-contact skills."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt972_low_replay as H
from .tt4_transfer_trial import _read,_write,_hash

Q,T,S,A,D = H.Q,H.T,H.S,H.Q.A,H.Q.D
U,W = T.U,T.W
ROOT = Path('artifacts/tt973_front_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(Q.PLAN)
    files = [Path(__file__),Q.PLAN,H.PLAN,H.ROOT/'summary.json',Path(H.__file__)]
    old = []
    for i in (3,8):
        assert i in _read(H.ROOT/'summary.json')['clean']
        f = Q.path(i)
        files.extend([f,H.path(i)])
        z = _read(f)
        old.append(dict(change=z['change'],p=z['pose']['p'],tape=z['tape'],i=p['jobs'][i]['i']))
    cases = []
    for i,c in enumerate(_read(U.PLAN)['jobs']):
        if c['i'] in {v['i'] for v in old} or not c['k']:
            continue
        cases.append(dict(c,index=i))
    assert len(cases)==13
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=cases,prior=old,seed=973121226,target=p['target'],
        method='TT971 common observed posture from outgoing detection. '
        'Use all other TT967 assignments with a preceding stroke and '
        'no overlap with the two successful front lessons. Try both '
        'direct recorded tapes. In separate paired teacher searches '
        'reuse the learned target and timing changes near analogous '
        'front-facing poses versus starting from geometry alone. '
        'Identical anchored pose, draws, standard TT29 screening and '
        'native reissue. Select nearest earlier example by horizontal '
        'contact difference only within teacher. Three rounds of '
        '24 trials, rank by TT970 loss, first success cost capped at 73. '
        'This measures training efficiency. Teacher is not deployed.',
        gate='Require >=6 native saves for a usable teaching supply '
        'and at least three on failed shots. To claim acceleration require '
        '>=2 extra first-round successes, lower total first hit cost and '
        'no fewer reissued successes. Otherwise stop these priors.'))


def try_pose(a,sim,q,speed,eta,rng,shift):
    n = 24
    scale = W.SIZES
    z = (2*W.qmc.Sobol(len(scale),scramble=True,seed=int(rng.integers(2**30))).random_base2(5)[:n]-1)*scale*.6
    z[0] = 0.
    params = z+shift
    cap = max(eta)+.14
    idx = np.arange(n)%len(q)
    frames = round((cap+1.05)/a.control_dt)
    history = []
    for j in range(3):
        targets = W.schedules(q[idx],speed[idx],eta[idx],params,a.control_dt,frames)
        feedback = np.zeros((n,9))
        rates,y = sim.trajectories(targets,W.AIM,cap,feedback=feedback)
        good = np.isfinite(y[:,0])
        cost = np.where(good,W.answerable(y)-15.,np.where(feedback[:,1]>.5,
                    W.landing_error(feedback)+2*feedback[:,8],18.+36*feedback[:,0]))
        history.append(dict(legal=good.tolist(),touched=int(sum(feedback[:,1]>.5)),best=float(min(cost))))
        if any(good):
            k = int(np.flatnonzero(good)[0])
            end = int(np.ceil((y[k,1]+.12)/a.control_dt))
            return dict(history=history,first=j*n+k+1,tape=rates[k,:end].tolist())
        best = np.argsort(cost)[:6]
        kk = rng.choice(best,n)
        kk[:6] = best
        noise = rng.normal(size=params.shape)*scale*(.45-.08*j)
        noise[:6] = 0.
        params = np.clip(params[kk]+noise,-2.5*scale,2.5*scale)
        idx = idx[kk]
    return dict(history=history,first=73)


def trial(a,ik,limits,p,c):
    z = _read(U.path(c['index']))
    pt = A.episode(c)
    k = c['k']
    start = pt['windows'][k-1]['outgoing'][0][0]
    stride,lo,hi = limits
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    posture = []
    for t,u in enumerate(pt['actions'][:z['start']]):
        if t>=start:
            u = np.r_[np.clip((p['target']-ref[:5])/stride[:5],-.8,.8),0.]
            posture.append(u.tolist())
        end,cap,_ = A.O.advance(a,np.array(u))
        assert not end and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    saved = A.O.save(a)
    arrival = A.J.K.B.W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
    def confirm(tape):
        return A.O.branch(dict(leg=k,arrival=arrival),saved,np.array(tape))
    available = [r for r in z['records'] if r['face']==1]
    poses = sorted(available,key=lambda r:abs(r['p'][1]+1.08))[:4]
    speed = []
    for r in poses:
        _,n,jp,jn = ik.pose(np.array(r['q']),jacobian=True)
        target = np.array([0.,.12,.35])+.85*n
        speed.append(np.linalg.lstsq(np.r_[jp,.05*jn,.021*np.eye(5)],
                     np.r_[target,np.zeros(8)],rcond=None)[0].clip(-6.,6.))
    q = np.array([r['q'] for r in poses])
    eta = np.array([r['time'] for r in poses])*a.control_dt
    past = min(p['prior'],key=lambda v:abs(v['p'][0]-poses[0]['p'][0]))
    sim = W.Rollout(a,1)
    results = {}
    for name,shift in [('cold',np.zeros(13)),('prior',np.array(past['change']))]:
        results[name] = try_pose(a,sim,q,np.array(speed),eta,np.random.default_rng(p['seed']+c['index']),shift)
    for r in results.values():
        if 'tape' in r:
            r['confirm'] = confirm(r['tape'])
    return dict(start=start,posture=posture,prior=past['i'],results=results,
                raw=[confirm(v['tape']) for v in p['prior']])


def path(i):
    return ROOT/f'lesson-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a,obs = S.M.WORLD[0]
    a.max_steps = 1000000
    ik = W.Faces(a)
    for i,c in enumerate(p['jobs']):
        if i%3!=slot:
            continue
        f = path(i)
        if not f.exists():
            timer = process_time()
            with D.course(a),S.C.NEAR.local.partner.enabled([]):
                r = trial(a,ik,obs[2:],p,c)
            _write(f,dict(protocol=_hash(PLAN),c=c,cpu=process_time()-timer,**r))
        v = _read(f)
        assert v['protocol']==_hash(PLAN)
        print(i,[r['first'] for r in v['results'].values()],[t['legal'] for t in v['raw']],flush=True)


def report():
    rows,files = [],[]
    for i,c in enumerate(_read(PLAN)['jobs']):
        v = _read(path(i))
        assert v['protocol']==_hash(PLAN) and v['c']==c
        rows.append(v)
        files.append(_hash(path(i)))
    stats = {}
    def win(v):
        return v.get('confirm',{}).get('legal',False)
    for key in ('cold','prior'):
        z = [r['results'][key] for r in rows]
        stats[key] = dict(cost=sum(v['first'] for v in z),early=sum(v['first']<=24 and win(v) for v in z),
                          wins=sum(win(v) for v in z))
    a,b = stats.values()
    accel = b['cost']<a['cost'] and b['early']>=a['early']+2 and b['wins']>=a['wins']
    ok = [r for r in rows if any(win(v) for v in r['results'].values())]
    raw = sum(any(v['legal'] for v in r['raw']) for r in rows)
    saved = sum(not r['c']['paid'] for r in ok)
    print(stats,accel,len(ok),saved,raw)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,stats=stats,accel=accel,
        wins=len(ok),saved=saved,raw=raw,advance=len(ok)>=6 and saved>=3))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
