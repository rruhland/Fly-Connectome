"""Teacher-only practice with approach targets constructed from the TT967 geometry."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt967_preparation as U,tt964_short_exits as H
from .tt4_transfer_trial import _read,_write,_hash

W,D,S,A = U.W,U.D,U.S,H.A
ROOT = Path('artifacts/tt970_pose_coach')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(U.PLAN)
    s = _read(U.ROOT/'summary.json')
    assert not s['advance'] and all(v is not None and v<1 for v in s['groups'][0])
    files = [Path(__file__),U.PLAN,U.ROOT/'summary.json',Path(W.__file__).with_name('tt38_motorcoach.py'),
        Path(W.__file__).with_name('tt29_rally_rollout.cpp')]
    for i,h in enumerate(s['files']):
        f = U.path(i)
        assert _hash(f)==h
        files.append(f)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],jobs=p['jobs'][:10],seed=970121226,
        method='Replace perturbations of a failed stroke with fresh '
        'geometric targeting on every untouched TT962 fault. From 14 '
        'frames before the cue use TT967 poses with reference ratio '
        'under one, plan a compliant stroke using the TT38 target '
        'schedule and bounded variations of target, timing and velocity. '
        'At most 128 trials each, stop on a legal proposal. Teacher '
        'may use physical measurements. Original TT29 private screening '
        'can miss net cords. Require full court reissue on the same '
        'receipt for all successes. No teacher access at deployment.',
        gate='Require at least five reissued legal returns to pursue '
        'distillation from this start. Otherwise stop target schedule '
        'search and inspect where pose and actual flight differ.'))


def search(a,ik,z,seed):
    rows = [v for v in z['records'] if v['ratio']<1.]
    q = np.array([r['q'] for r in rows])
    speed = []
    for r in rows:
        _,n,jp,jn = ik.pose(np.array(r['q']),jacobian=True)
        target = np.array([0.,.12,.35])+r['face']*.85*n
        v = np.linalg.lstsq(np.r_[jp,.05*jn,.021*np.eye(5)],np.r_[target,np.zeros(8)],rcond=None)[0]
        speed.append(np.clip(v,-6.,6.))
    speed = np.array(speed)
    times = np.array([r['time'] for r in rows])*a.control_dt
    rng = np.random.default_rng(seed)
    sim = W.Rollout(a,1)
    scale = W.SIZES
    count = 32
    params = (2*W.qmc.Sobol(len(scale),scramble=True,seed=seed).random_base2(5)-1)*scale*.6
    ix = np.arange(count)%len(rows)
    params[:len(rows)] = 0.
    cap = max(times)+.14
    n = round((cap+1.05)/a.control_dt)
    history = []
    for j in range(4):
        targets = W.schedules(q[ix],speed[ix],times[ix],params,a.control_dt,n)
        feedback = np.zeros((count,9))
        rates,y = sim.trajectories(targets,W.AIM,cap,feedback=feedback)
        good = np.isfinite(y[:,0])
        cost = np.where(good,W.answerable(y)-15.,np.where(feedback[:,1]>.5,
            W.landing_error(feedback)+2*feedback[:,8],18.+36*feedback[:,0]))
        history.append(dict(legal=int(sum(good)),touch=int(sum(feedback[:,1]>.5)),
                            closest=float(min(feedback[:,0])),cost=float(min(cost))))
        if any(good):
            k = int(np.argmin(np.where(good,cost,np.inf)))
            end = int(np.ceil((y[k,1]+.12)/a.control_dt))
            return dict(history=history,tape=rates[k,:end].tolist(),pose=rows[ix[k]],change=params[k].tolist())
        best = np.argsort(cost)[:6]
        kk = rng.choice(best,count)
        kk[:6] = best
        noise = rng.normal(size=params.shape)*scale*(.45-.08*j)
        noise[:6] = 0.
        params = np.clip(params[kk]+noise,-2.5*scale,2.5*scale)
        ix = ix[kk]
    return dict(history=history)


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    ik = W.Faces(a)
    with D.course(a),S.C.NEAR.local.partner.enabled([]):
        for i,b in enumerate(p['jobs']):
            if i%2!=slot:
                continue
            f = path(i)
            if not f.exists():
                t = process_time()
                z = _read(U.path(i))
                pt = A.episode(b)
                k = b['k']
                a.launch(pt['shot'],card=pt['card'])
                a.partner.reset(seed=pt['card']['seed'])
                for u in pt['actions'][:z['start']]:
                    end,cap,_ = A.O.advance(a,np.asarray(u))
                    assert not end and not cap
                assert np.array_equal(a.joints,pt['windows'][k]['pre'][0]['q'])
                origin = A.O.save(a)
                r = search(a,ik,z,p['seed']+i)
                if 'tape' in r:
                    arrival = A.J.K.B.W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
                    r['confirm'] = A.O.branch(dict(leg=k,arrival=arrival),origin,np.array(r['tape']))
                _write(f,dict(protocol=_hash(PLAN),c=b,cpu=process_time()-t,**r))
            v = _read(f)
            assert v['protocol']==_hash(PLAN)
            print(i,[r['touch'] for r in v['history']],v.get('confirm',{}).get('legal'),flush=True)


def report():
    files,cpu,solved = [],0.,[]
    for i,b in enumerate(_read(PLAN)['jobs']):
        f = path(i)
        v = _read(f)
        assert v['protocol']==_hash(PLAN) and v['c']==b
        files.append(_hash(f))
        if v.get('confirm',{}).get('legal'):
            solved.append(i)
        cpu += v['cpu']
    print(solved,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,solved=solved,advance=len(solved)>=5))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
