"""CL1601. Chronological online execution of the unrestricted joint learner."""
from pathlib import Path
import gzip
import json
import numpy as np

from . import monotone_drive as fit, monotone_drive_score as prior
from .monotone_drive import ROOT as TRAIN, ref, brake, src, prev, fork, law, SIGNS
from .position_motor_score import audit
from . import cross_axis

ROOT = Path('artifacts/cl1601_recurrent_drive')
MODES = ('base','carry','snapshot','reset','fixed','running')
STEP = ref.STEP


class Body(brake.Session):
    """Reset ephemeral state on each drop. Observe even after issuance ends."""
    def __init__(self,mode):
        super().__init__(dict(base='instant',carry='instant',running='instant').get(mode,mode))
        self.running = mode=='running'

    def read(self,q):
        if not self.running:
            return super().read(q)
        # A moving-axis innovation must follow two successive nonzero requests
        # with the same sign. Drop rows with no evidence, retain covariance.
        keep = self.taps[:,0]*self.taps[:,1]>0
        if self.last is not None and keep.any():
            self.profile.model.update(self.taps*keep[:,None],q-self.last)
            self.profile.updates += 1
        self.last = q
        return brake.active.state(self.profile)


def command(t,w,u,v,o,body):
    c,b = t['choice'],t['opening']
    x = fit.input_vector(c['originalH'], b['rise']/b['ratio'], body, c['ratio'], o, c['ratio']!=.55)
    limit = 7 if c['period'] is None else 4
    return fit.advance(x@w,u,v,o,limit,False)


def rollout(s,mode,p,e,z,w,old):
    lo,hi,o = e['r']['start'],e['stop'],e['origin']
    a = e['tape'].copy()
    nominal = mode=='base' and e['r']['params'][106]==p[106]
    s.begin()
    updates = s.profile.updates
    trace = z['trace'][16:]
    if nominal:
        np.testing.assert_allclose(s.body,z['local_body'],atol=1.e-9,rtol=0)
    log = []
    if lo is None:
        assert not any(t['started'] for t in trace)
        return a,log,0
    u = v = np.zeros(3)
    for i in range(lo,len(trace)):
        t = trace[i]
        assert t['started'] and t['stopped']==(i>=hi)
        q = STEP*np.floor(audit.archive.measured(p,a[:i])[-1,1:4]/STEP+.5)
        body = s.read(q)
        if nominal:
            np.testing.assert_array_equal(q,t['encoder'])
        if i>=hi:
            v = np.zeros(3)
        else:
            c = t['choice']
            if mode=='base':
                spec = ref.prepare(t,body,*old)
                d = ref.advance(spec,u[None],v[None],0.)[0]
                d = brake.safe(d,u,o)
            else:
                d = command(t,w,u,v,o,body)
            if nominal:
                np.testing.assert_allclose(body,c['body'],rtol=0,atol=1.e-9)
            assert abs(d).max()<=8 and abs(d-v).max()<=(7 if c['period'] is None else 4)
            u,v = u+d,d
            log.append([*body,*q,*v])
        s.accept(v*STEP)
        a[i,1:4] = o+u
    if nominal:
        np.testing.assert_array_equal(a,e['tape'])
    assert abs(a).max()<=34 and abs(a[:,1:4]-o).max()<=34
    return a,log,s.profile.updates-updates


def trial(sim,obs,e,z,w,old):
    r = e['r']
    setting = law.calibration(e['panel'],r['params'][109],2.,0.)
    k = SIGNS.index(r['params'][106])
    out = {m:dict(signs=[],updates=[],logs=[]) for m in MODES}
    for ix,sign in enumerate(SIGNS):
        p = np.array(r['params'],float)
        p[106] = sign
        runs = [rollout(obs[sign,m],m,p,e,z,w,old) for m in MODES]
        a = np.stack([tape for tape,_,_ in runs])
        y = sim(p,a,setting)
        if ix==k:
            np.testing.assert_allclose(y[0,y[0,:,3]>0,:5],np.asarray(r['expected']).reshape(-1,5),
                                       atol=1.e-7,rtol=0)
        powers = prev.count(y,e['deadline'])
        for j,(m,(tape,log,updates)) in enumerate(zip(MODES,runs)):
            x = out[m]
            x['signs'].append(int(powers[j]))
            x['updates'].append(updates)
            x['logs'].append(log)
            if ix==k:
                start,stop = r['start'],r['stop']
                x['hits'] = int(powers[j])
                x['motion'] = None if start is None else audit.motion(p,tape,start,stop)
                x['contacts'] = y[j,y[j,:,3]>0,:5].tolist()
        same = ['carry','reset'] if r['offer']==0 else []
        for m,b in [(m,'carry') for m in same]+([('snapshot','fixed')] if r['offer']==0 else []):
            np.testing.assert_array_equal(a[MODES.index(m)],a[MODES.index(b)])
    return dict(panel=e['panel'],seed=z['seed'],group=r['group'],offer=r['offer'],sign=SIGNS[k],table=out)


def summary(rows,m):
    items = [r['table'][m] for r in rows]
    signs = np.array([x['signs'] for x in items])
    hits = np.array([x['hits'] for x in items])
    gaps = hits-np.array([r['table']['base']['hits'] for r in rows])
    motion = [x['motion'] for x in items if x['motion']]
    return dict(hits=int(hits.sum()),floor=int(signs.min(1).sum()),signs=signs.sum(0).tolist(),
        first=[int(n) for n,r in zip(hits,rows) if not r['offer']],
        gained=[r['seed'] for d,r in zip(gaps,rows) if d>0],lost=[r['seed'] for d,r in zip(gaps,rows) if d<0],
        reached=[int((hits>=k).sum()) for k in (1,2,3,4,8)],
        rapid=sum(x['measured']['rapid'] for x in motion),
        speed=float(np.median([x['measured']['speed'] for x in motion])),
        jerk=float(np.median([x['measured']['jerk_per_speed'] for x in motion])),
        tail=max(x['hold_deg'] for x in motion))


def main():
    model = json.loads((TRAIN/'fit.json').read_text())
    files = [Path(k) for k in model['pins']]
    assert src.pins(files)==model['pins']
    files += [TRAIN/'fit.json',TRAIN/'results.json.gz',ROOT/'PROTOCOL.md',Path(__file__),
              brake.response.PRIOR,*(Path(m.__file__) for m in (prior,brake.response,brake.active,
                         cross_axis,audit,audit.archive,audit.archive.motion))]
    w = np.array(model['models']['free']['w'])
    old = json.loads(ref.BASE.read_text()),json.loads(ref.FOLLOW.read_text())['w']
    rows = []
    with law.runtime(fork) as sim:
        for n,batch,p in prev.batches(files,True):
            files.append(p)
            data = json.loads(gzip.decompress(p.read_bytes()))[:-1]
            obs = {(sign,m):Body(m) for m in MODES for sign in SIGNS}
            assert [r['offer'] for r in batch]==list(range(6))
            for r,z in zip(batch,data,strict=True):
                e = fit.fit.episode(r,z,n,True)
                rows.append(trial(sim,obs,e,z,w,old))
            print(n,batch[0]['group'],ref.job.cpu(),flush=True)
    stats = {}
    for panel in ('constant','both'):
        part = [r for r in rows if r['panel']==panel]
        stats[panel] = {m:summary(part,m) for m in MODES}
        for m,a in stats[panel].items():
            print(panel,m,a['hits'],a['floor'],a['rapid'],a['signs'])
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=rows,stats=stats,pins=src.pins(files),
            cpu=ref.job.cpu()),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
