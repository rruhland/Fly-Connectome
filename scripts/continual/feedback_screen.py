"""CL1612. Independent action reconstruction and actuator memory interventions."""
from pathlib import Path
import gzip
import json
import numpy as np

from . import feedback_practice as trial
from .feedback_practice import run, ROOT, ref, SIGNS, ARMS, src, law, fit, fork
from .drive_loop import STEP, audit, brake

MODES = ('cap','carry','snapshot','latest','reset','fixed')
CONDITIONS = ('normal','reverse','zero','switch')


def contexts(e,role,w):
    return e['x'][None] if role=='cap' else trial.values(e,w[None])


def memory(m):
    st = brake.response.Profile().model
    st.w[:] = m[0,:24]
    st.p[:] = m[0,24:].reshape(24,24)
    return st


def simulate(play,e,p,x,state,role):
    before = state.copy()
    between = role in ('snapshot','latest')
    # Delay *all* model updates for these two controls, including the residual prediction.
    how = 'fixed' if between else 'carry' if role=='cap' else role
    u,q = play(p,e,x,state,learning=how,detail=True)
    a,q = u[0],q[0]
    lo,hi,o = e['r']['start'],e['stop'],e['origin']
    if lo is None:
        assert np.array_equal(a,e['tape'])
        return a,None
    np.testing.assert_allclose(q[:,:3],audit.archive.measured(p,a)[:-1,1:4],atol=1.e-9,rtol=0)
    enc = STEP*np.floor(q[:,:3]/STEP+.5)
    np.testing.assert_array_equal(enc[lo:],q[lo:,6:])
    profile = memory(run.start(1) if role=='reset' else before)
    latest = memory(run.start(1)) if role=='latest' else None
    taps = np.zeros((3,8))
    u = v = np.zeros(3)
    features = []
    for j in range(lo,len(a)):
        change = enc[j]-enc[j-1] if j>lo else np.zeros(3)
        error = change-(taps*profile.w.reshape(3,8)).sum(1)
        if j>lo:
            if how!='fixed':
                profile.update(taps,change)
            if latest is not None:
                latest.update(taps,change)
        b = profile.w.reshape(3,8)[:,:3].sum(1)
        np.testing.assert_allclose(b,q[j,3:6],atol=1.e-8,rtol=0)
        if j<hi:
            values = x[0,j-lo]
            limit,age = values[:2]
            h = float(np.clip(30*age/2.-.5,0.,1.))
            basis = np.column_stack(np.broadcast_arrays(1.,np.clip((b-.45)/.32,-1.5,1.5),u/24.,v/8.,
                     (u-u.mean())/8.,np.clip((o+u-enc[j]/STEP)/16.,-2.,2.),change/(STEP*8.),
                     np.clip(error/(2*STEP),-2.,2.),h,h*v/8.,h*u/24.))
            raw = (values[2:].reshape(3,11)*basis).sum(1)
            d = fit.advance(raw,u,v,o,limit,False)
            if age>.120-1/30:
                d = np.clip(d,-4,4)
            assert abs(d-v).max()<=limit
            features.append([*b,*d])
        else:
            d = np.zeros(3)
            assert abs(d-v).max()<=4
        u,v = u+d,d
        np.testing.assert_array_equal(a[j,1:4],o+u)
        taps[:,1:] = taps[:,:-1].copy()
        taps[:,0] = v*STEP
    if between:
        if latest is None:
            update = memory(before)
            taps[:] = 0
            for j in range(lo, len(a)):
                if j>lo:
                    update.update(taps,enc[j]-enc[j-1])
                taps[:,1:] = taps[:,:-1].copy()
                taps[:,0] = (a[j,1:4]-a[j-1,1:4])*STEP
        else:
            update = latest
        state[0] = np.r_[update.w,update.p.ravel()]
    else:
        np.testing.assert_allclose(state[0,:24],profile.w,atol=1.e-8,rtol=0)
    return a,features


def score(play,sim,e,w,g,states):
    r = e['r']
    out = {}
    lo,hi = r['start'],r['stop']
    sign = r['params'][106]
    cases = [sign,-sign,0,sign*(-1 if r['offer'] in (2,3) else 1)]
    for key in MODES:
        state,x = states[key],contexts(e,key,w)
        arm = out[key] = dict(hits=[],rapid=[],tails=[])
        for j,s in enumerate(cases):
            p = e['p'][g].copy()
            p[106] = s
            a,log = simulate(play,e,p,x,state[j],key)
            y = sim(p,a[None],e['setup'])
            n = int(fit.prev.count(y,e['deadline'])[0])
            arm['hits'].append(n)
            motion = None if lo is None else audit.motion(p,a,lo,hi)
            arm['rapid'].append(motion['measured']['rapid'] if motion else 0)
            arm['tails'].append(motion['hold_deg'] if motion else 0.)
            if not j:
                arm.update(motion=motion,contacts=y[0,y[0,:,3]>0,:5].tolist(),log=log,
                         commands=a.astype(int).tolist())
    if not r['offer']:
        assert out['carry']==out['reset']
        assert out['snapshot']==out['fixed']==out['latest']
    return dict(panel=e['panel'],arm=ARMS[g],seed=r['seed'],offer=r['offer'],group=r['group'],
                start=lo,stop=hi,table=out)


def summary(rows,m):
    items = [r['table'][m] for r in rows]
    n = np.array([x['hits'] for x in items])
    ref = np.array([r['table']['cap']['hits'] for r in rows])
    motions = [x['motion'] for x in items if x['motion']]
    nom = n[:,0]
    delta = nom-ref[:,0]
    return dict(conditions=n.sum(0).tolist(),floor=int(n[:,:3].min(1).sum()),
         reached=[int((nom>=j).sum()) for j in (1,2,3,4,8)],median=float(np.median(nom)),
         first=[int(x) for r,x in zip(rows,nom) if not r['offer']],
         gained=[r['seed'] for r,d in zip(rows,delta) if d>0],
         lost=[r['seed'] for r,d in zip(rows,delta) if d<0],
         rapid=np.sum([x['rapid'] for x in items],axis=0).tolist(),
         tail=np.max([x['tails'] for x in items],axis=0).tolist(),
         median_tail=float(np.median([x['hold_deg'] for x in motions])),
         movement={s:dict(rapid=sum(x[s]['rapid'] for x in motions),
             turns=sum(x[s]['reversals'] for x in motions),
             speed=float(np.median([x[s]['speed'] for x in motions])),
             jerk=float(np.median([x[s]['jerk_per_speed'] for x in motions]))) for s in ('issued','measured')})


def main():
    f = ROOT/'fit.json'
    model = json.loads(f.read_bytes())
    files = [Path(k) for k in model['pins']]
    assert src.pins(files)==model['pins']
    archive = run.ROOT/'results.json.gz'
    files += [f,Path(__file__),archive,*(Path(m.__file__) for m in (run.prior,run.prior.cross_axis))]
    old = {(r['panel'],r['seed']):r['table']['cap'] for r in json.loads(gzip.decompress(archive.read_bytes()))['rows']}
    rows = []
    w = np.array(model['w'])
    with run.runtime() as play, law.runtime(fork) as sim:
        for batch in trial.histories(files,True):
            for g in range(2):
                states = {m:[run.start(1) for _ in CONDITIONS] for m in MODES}
                for e in batch:
                    r = score(play,sim,e,w,g,states)
                    if g==0:
                        refcase = old[r['panel'],r['seed']]
                        assert r['table']['cap']['commands']==refcase['commands']
                        assert r['table']['cap']['hits'][0]==refcase['hits']
                    rows.append(r)
            print('progress',len(rows),ref.job.cpu(),flush=True)
    stats = {}
    for arm in ARMS:
        stats[arm] = {}
        for panel in ('constant','both'):
            group = [r for r in rows if r['arm']==arm and r['panel']==panel]
            stats[arm][panel] = {m:summary(group,m) for m in MODES}
            for m,a in stats[arm][panel].items():
                print(arm,panel,m,a['conditions'],a['floor'],a['reached'],a['rapid'][0],round(a['tail'][0],3),flush=True)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(pins=src.pins(files),stats=stats,rows=rows,cpu=ref.job.cpu()),
                      allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
