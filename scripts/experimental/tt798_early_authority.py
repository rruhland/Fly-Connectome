"""Move the learned paddle response earlier and separate warning from motor authority."""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys
import numpy as np
from scipy.optimize import lsq_linear

from . import tt792_width_transfer as D, tt779_rescue_phase as A
from .tt4_transfer_trial import _read,_write,_hash

M,C,F = D.M,D.C,D.F
H = C.P.H
ROOT = Path('artifacts/tt798_early_authority')
PLAN = ROOT/'protocol.json'
LABELS = ('baseline','early','reverse','on_time','preview')
PANELS = ('TT775','TT783','TT786')


def game(name,i):
    if name=='TT786':
        with D.context():
            return M.resolve('combined',i)
    return M.resolve(name,i)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (D,M,A,A.U.R,C,H,H.C,C.P,M.W)]
    files += [Path(__file__),D.PLAN,M.PLAN,D.ROOT/'summary.json',M.ROOT/'summary.json',
              H.MODEL,H.C.S.MODEL,H.C.O.MAP,C.P.G.B.BANK,A.U.E.F.CPP]
    for name in PANELS:
        for i in range(24):
            f = D.ROOT/f'combined-{i:02}.json.gz' if name=='TT786' else M.path(name,i)
            files.append(f)
            if _read(f)['donor']:
                files.append(F.path('carry',i) if name=='TT786' else M.baseline(name,i))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All ordinary TT788 movements on three historical complete rosters. '
        'At +6 forecast the single unfinished TT742 drive, with 14 commands of learned '
        'motor response instead of ten. Retain TT750 signed height relative to the '
        'forecast face. For <= -55mm ask for 25 mm tangential downward motion while '
        'preserving orientation. Use TT752 bounds over the 14 ticks. Add only the first '
        'four computed increments at +6..9 and retain the original TT788 finish on '
        'the new body (early), reverse sign, or add the full correction before the '
        'TT788 finish evaluation (on_time). Preview is a diagnostic: apply the early '
        'pulse only for the recorded +10 warning on the unchanged body. Screen on the '
        'union of both flags. No native events or privileged data in the causal choices.',
        gate='Rehearsal baseline agreement >=85%. For either causal response seek >=4 '
        'net, <=2 losses, no opening win lost, >=2 real lateral faults also rescued in '
        'rehearsal, positive net on >=2 panels, > reverse. If only preview passes '
        'the same net and loss gates, learn a warning. Otherwise stop.'))


def impulse(m):
    with np.load(H.MODEL) as z:
        a,b = H.F.B.dynamics(z['w'])
    b = b*m.limits[0][:5]
    hist = [np.zeros((15,70))]
    for j in range(14):
        v = (a-b@m.actor.gain)@hist[-1]
        v[:,5*j:5*j+5] += b
        hist.append(v)
    result = np.stack(hist)[:,:5]
    np.testing.assert_allclose(result[:11,:,:50],m.impulse)
    return result


def predict(m,x,q,prev,ref,d):
    state = H.F.B.body(q,prev,ref)[None]
    stride,lo,hi = [s[:5] for s in m.limits]
    poses = [state[0,:5]]
    for drive in d:
        u = np.clip(drive-state@m.actor.gain.T,-.8,.8)
        reference = state[:,:5]+state[:,10:]
        dr = np.clip(reference+stride*u,lo,hi)-reference
        state = H.C.H.step(state,dr,m.motor)
        poses.append(state[0,:5])
    path = np.stack(poses)
    assert len(path)==15
    # Apply the same 10-control measurement at the end of a longer horizon.
    poses = m.mapper.predict(path[4:])
    y = np.array(x,dtype=float)
    dt = 4/60.
    y[:3] += y[3:]*dt
    y[2] -= 4.905*dt**2
    y[5] -= 9.81*dt
    z = H.C.strike(y[None],poses[None])
    return H.V.G.tangent(z)[0,2],4.+60*z[0,0],path


def correction(m,op,t,path):
    mats,targets = [],[]
    for i in range(round(t)-1,round(t)+2):
        if not 1<=i<=14:
            continue
        q = path[i]
        delta = np.eye(5)*.001
        a = m.mapper.predict(np.vstack([q,q+delta,q-delta]))
        n = a[0,3:]
        jac = (a[1:6]-a[6:]).T/.002
        mats.append(jac@op[i]*np.repeat([1.,.18],3)[:,None])
        targets.append(np.r_[-.025*(np.array([0.,0.,1.])-n[2]*n),np.zeros(3)])
    mat = np.vstack(mats)
    sol = lsq_linear(np.vstack([mat,.003*np.eye(70)]),np.r_[np.concatenate(targets),np.zeros(70)],
                     bounds=(-.4,.4),method='bvls')
    assert sol.success
    return sol.x.reshape(14,5)


def tasks():
    m = M.Motor()
    op = impulse(m)
    for name in PANELS:
        seen = 0
        for i in range(24):
            z,g = game(name,i)
            for j,p in enumerate(g['points']):
                for k,(w,v) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if v['eligibility'].get('slow'):
                        continue
                    seen += 1
                    ticks = w['ticks']
                    a,b = ticks[5:7]
                    x = b['x']
                    d = m.policy.read(6,x)[0]
                    height,t,path = predict(m,x,b['q'],a['q'],b['ref'],d[6:])
                    flag = bool(height<=H.CUT)
                    late = bool(v['eligibility']['action'])
                    if not (flag or late):
                        continue
                    change = correction(m,op,t,path)
                    r = dict(panel=name,i=i,j=j,k=k,paid=v['legal'],lateral=p['card']['exposure']=='lateral',
                             first=k==0 and not p['opening_count'],early=flag,late=late,h=float(height),t=float(t))
                    h = w['pre']+ticks[:11]
                    yield r,(h,p['actions'][w['t']:w['t']+6],A.drive(m,h),change,flag,late)
        print(name,'ordinary',seen,flush=True)


def init():
    global motor
    A.U.init()
    motor = M.Motor()


def grade(item):
    h,tape,d,change,flag,late = item
    start = process_time()
    cache = {}
    results = []
    for label in LABELS:
        scale = (-1 if label=='reverse' else 1) if (late if label=='preview' else flag and label!='baseline') else 0
        full = label=='on_time' and flag
        if (scale,full) not in cache:
            def action(j,x,q,prev,ref):
                if j<6:
                    return np.array(tape[j])
                return motor.actor.act('optical',d[j]+scale*change[j-6],q,prev,ref,motor.limits)
            body = A.U.R.prepare(A.U.T.grader,h,motor.limits,action)
            drive = d[10:]+(change[4:] if full else 0)
            finish,_ = motor.readout(C.Memory('carry'),h[-1]['x'],*body,drive)
            cache[scale,full] = A.U.E.grade(A.U.T.grader,finish[None],motor.actor.gain,*body,motor.limits[0])[0]
        results.append(cache[scale,full])
    return np.stack(results).tolist(),process_time()-start


def stats(rows):
    y = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    actual = np.array([r['paid'] for r in rows])
    lat = np.array([r['lateral'] for r in rows])
    first = np.array([r['first'] for r in rows])
    gain = ~y[:,:1]&y
    loss = y[:,:1]&~y
    return dict(n=len(rows),early=sum(r['early'] for r in rows),late=sum(r['late'] for r in rows),
        both=sum(r['early'] and r['late'] for r in rows),agree=int(sum(actual==y[:,0])),
        actual=int(actual.sum()),wins=y.sum(0).tolist(),gain=gain.sum(0).tolist(),loss=loss.sum(0).tolist(),
        lateral=(gain&(~actual&lat)[:,None]).sum(0).tolist(),opening=(loss&first[:,None]).sum(0).tolist())


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    start = process_time()
    items = list(tasks())
    prep = process_time()-start
    A.U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=init) as pool:
        data = pool.map(grade,[item for r,item in items],chunksize=3)
    rows = [dict(r,grades=g) for (r,_),(g,cpu) in zip(items,data,strict=True)]
    panels = {k:stats([v for v in rows if v['panel']==k]) for k in PANELS}
    s = stats(rows)
    def base(j):
        return s['agree']>=.85*s['n'] and s['wins'][j]>=s['wins'][0]+4 and s['loss'][j]<=2
    ok = [LABELS[j] for j in (1,3) if base(j) and s['lateral'][j]>=2 and not s['opening'][j]
          and s['wins'][j]>s['wins'][2] and sum(v['wins'][j]>v['wins'][0] for v in panels.values())>=2]
    print(panels,s,ok,base(4))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),labels=LABELS,panels=panels,all=s,rows=rows,
                prep=prep,cpu=sum(t for g,t in data),advance=ok,preview=base(4)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
