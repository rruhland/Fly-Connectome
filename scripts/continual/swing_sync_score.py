"""CL615. Hold out entire launches when learning the value of changing phase."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from scripts.experimental import tt1065_rotary_transfer as body
from . import swing_sync as job
from .swing_sync import ROOT,DELAYS,worker,cuts,digest,engine,conditioned


def features(arm,shift,limits,q,ref,u,z,key):
    j,f = z
    stride,lo,hi = limits[:,:5]
    clock = key[2]*60
    target = np.array(ref[:5])
    for cmd in u[j:round(clock)]:
        target = np.clip(target+stride*cmd,lo,hi)
    pose,now,current_ref = arm.pose(np.stack([target,q[:5],ref[:5]]))
    error = f[2]*60-clock
    speed = max(1.,-f[4])
    depth = 60*(job.rebound.cam.PLANE-shift[1]-pose[1])/speed
    lag = 60*(current_ref[1]-now[1])/speed
    return np.clip([1.,error,speed-3.5,f[5],depth,error*depth,lag,pose[5]],-5.,5.)


def choose(x,y,test):
    d = np.array(DELAYS)
    # Fit v(d)-v(0) = d * predicted slope - common cost * d**2.
    v = y.astype(float)-y[:,:1]
    slope = v@d/(d@d)
    cost = max(.02,-np.mean(v@(d*d))/np.sum(d**4))
    beta = np.linalg.solve(x.T@x+8*np.eye(x.shape[1]),x.T@slope)
    return ((test@beta)[:,None]*d-cost*d*d).argmax(1)


def analyze(rows):
    rng = np.random.default_rng(615)
    x = np.array([r['x'] for r in rows])
    launch = np.array([r['launch'] for r in rows])
    first = np.array([r['leg']==0 for r in rows])
    hit,legal,stable = [np.array([r[k] for r in rows]) for k in ('hit','legal','stable')]
    i = np.arange(len(rows))
    plans = {k:i*0 for k in ('rolling','model','ball','shuffle')}
    for uid in np.unique(launch):
        test = launch==uid
        train = ~test
        y = legal[train]
        plans['model'][test] = choose(x[train],y,x[test])
        plans['ball'][test] = choose(x[train,:4],y,x[test,:4])
        plans['shuffle'][test] = choose(x[train],rng.permutation(y),x[test])
    plans['reverse'] = np.array([0,4,3,2,1])[plans['model']]
    plans['timing'] = np.abs(x[:,1,None]-np.array(DELAYS)).argmin(1)
    def score(c):
        diff = legal[i,c].astype(int)-legal[:,0]
        return dict(used=int((c!=0).sum()),hits=int(hit[i,c].sum()),legal=int(legal[i,c].sum()),
                    stable=int(stable[i,c].sum()),saves=int((diff>0).sum()),lost=int((diff<0).sum()),
                    opening=int(diff[first].sum()))
    scores = {k:score(c) for k,c in plans.items()}
    fixed = [score(i*0+k) for k in range(len(DELAYS))]
    gain = ~legal[:,0]&legal.any(1)
    robust = ~legal[:,0]&stable.any(1)
    support = dict(any=int(gain.sum()),stable=int(robust.sum()),launches=len(set(launch[robust])),
                   openings=int((gain&first).sum()))
    capacity = support['any']>=6 and support['stable']>=3 and support['launches']>=3
    a,b = scores['model'],scores['rolling']
    advance = (a['legal']>=b['legal']+2 and a['stable']>=b['stable'] and
               a['legal']>max(scores[k]['legal'] for k in ('reverse','shuffle')))
    for j,r in enumerate(rows):
        r['delay'] = {k:DELAYS[c[j]] for k,c in plans.items()}
    return dict(scores=scores,fixed=fixed,coverage=support,capacity=capacity,learned=advance)


def report():
    start = process_time()
    files = {Path(__file__),Path(job.__file__),Path(conditioned.__file__),ROOT/'PROTOCOL.md',
             Path(body.__file__),body.MODEL,engine.forecast.optics.gap.DATA,cuts.ROOT/'results.json'}
    train = worker.training(files)
    arm,shift,limits = body.Arm(),engine.load_shift(),engine.motor.Motor(False).limits
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(f)==v for f,v in d['pins'].items())
        cpu += d['cpu']
        for (_,p,t,leg,r,_),saved in zip(cuts.cases(slot,files),d['rows'],strict=True):
            u,z = job.signal(train,p,t,r)
            issued = job.batch(u,z)
            np.testing.assert_array_equal(saved['u'],issued)
            j = z[0]
            assert j>=cuts.revise.K and np.all(issued[:,:j]==u[:j])
            assert (p['card']['id'],leg)==(saved['id'],saved['leg'])
            out = saved['outcomes']
            engine.check(p,leg,out[0])
            x = features(arm,shift,limits,*p['obs'][t+j][2:4],u,z,conditioned.key(r))
            rows.append(dict(launch=saved['id'],leg=leg,j=j,x=x.tolist(),
                             hit=[v['hit'] for v in out],legal=[bool(v['side']) for v in out],
                             stable=[v['stable'] for v in out]))
    assert len(rows)==93 and len(set(r['launch'] for r in rows))==24
    result = analyze(rows)
    assert result['scores']['rolling']['legal']==69
    print(result)
    worker._write(ROOT/'results.json',dict(**result,rows=rows,cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
