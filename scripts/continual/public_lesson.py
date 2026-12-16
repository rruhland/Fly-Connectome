"""CL369. Compare retrospective joint labels learned from public feedback."""
from pathlib import Path
from time import process_time
import numpy as np
from . import drive_prediction as optical,inverse_transfer as source
from .inverse_transfer import trial,_read,_write,digest

ROOT = Path('artifacts/cl369_public_lesson')
ROLES = ('imitation','legal','public','native')


def measure(arm,shift,history):
    hit = optical.observation(arm,shift,history)
    if hit is None:
        return None
    t = hit['t']
    samples = [optical.sensor.flight(x[3:],.010-(i-t)/60) for i,(_,x,*_) in enumerate(history)
        if x is not None and t+.75<i<=hit['read'] and np.asarray(x[3:])@hit['n']>.5]
    if not samples:
        return None
    return np.median(samples[:5],axis=0)


def records(files,arm):
    shift = trial.old.load_shift()
    files.add(trial.old.forecast.optics.gap.DATA)
    for slot in range(4):
        path = source.ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        for case,r in zip(trial.source.cases(slot,files),d['rows'],strict=True):
            _,p,t,j,req,h = case
            assert (p['card']['id'],j)==(r['id'],r['leg'])
            stop = t+round(req['clock'])+12
            obs = measure(arm,shift,p['obs'][t:stop])
            labels = r['label']
            v = r['outcomes'][0]
            record = dict(id=r['id'],leg=j,panel=slot//2,hit=v['hit'],legal=bool(v['side']),
                          feature=r['feature'],teacher=labels,public=None,velocity=None,deficit=None)
            if obs is not None:
                x = r['feature'][:3]
                vel = trial.goals(x,obs,r['sign'])[0][0]
                e = vel-obs
                record['public'] = e.tolist()
                if labels is not None:
                    record.update(velocity=float(np.linalg.norm(obs-v['exit'])),
                                  deficit=float(np.linalg.norm(e-labels[10:13])))
            yield record


def predict(train,test,role):
    rows = train+test
    n = len(train)
    f = np.asarray([r['feature'] for r in rows])
    x = (f-f[:n].mean(0))/np.maximum(f[:n].std(0),.005)
    gram = np.exp(-.5*((x[:,None]-x[None])**2).mean(2))+x@x.T/x.shape[1]
    if role!='imitation':
        if role=='legal':
            key = np.array([1. if r['legal'] else -1. for r in rows])[:,None]
        else:
            key = np.array([r['teacher'][10:13] if role=='native' else (r['public'] or [np.nan]*3) for r in rows],float)
        # Keep absent readings out of the additional similarity.
        scale = np.maximum(np.nanstd(key[:n],axis=0),.005)
        z = (key-np.nanmean(key[:n],axis=0))/scale
        gram += np.nan_to_num(z@z.T/z.shape[1])
    y = np.array([r['teacher'][:10] for r in train])
    mean = y.mean(0)
    return mean+gram[n:,:n]@np.linalg.solve(gram[:n,:n]+np.eye(n)*.22,y-mean)


def score(rows):
    hits = [r for r in rows if r['hit']]
    observed = [r for r in hits if r['public'] is not None]
    def coverage(sub):
        return [sum(r['public'] is not None for r in sub),len(sub)]
    output = dict(faults=coverage([r for r in hits if not r['legal']]),
                  wins=coverage([r for r in hits if r['legal']]),
                  misses=coverage([r for r in rows if not r['hit']]),
                  velocity=float(np.median([r['velocity'] for r in observed])),
                  deficit=float(np.median([r['deficit'] for r in observed])))
    measurements = {}
    for role in ROLES:
        action,linear,positive = [],[],0
        for panel in (0,1):
            train,test = [[r for r in hits if r['panel']==k] for k in (1-panel,panel)]
            y = np.array([r['teacher'] for r in test])
            z = predict(train,test,role)
            u = np.einsum('ni,nij->nj',z,y[:,13:].reshape(-1,10,3))
            action.append(float(np.mean(np.linalg.norm(z-y[:,:10],axis=1))))
            linear.extend(np.linalg.norm(u-y[:,10:13],axis=1))
            positive += int(np.sum((u*y[:,10:13]).sum(1)>0))
        measurements[role] = dict(action=action,linear=float(np.median(linear)),positive=positive)
    a,b = output['faults']
    public = measurements['public']
    passes = a>=.8*b and output['velocity']<.25 and all(
        public['linear']<m['linear'] and all(x<y for x,y in zip(public['action'],m['action']))
        for m in (measurements['imitation'],measurements['legal']))
    return dict(**output,metrics=measurements,passed=passes)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL}
    files.update(Path(m.__file__) for m in (body,source,trial,trial.old,trial.source,optical,
                 optical.sensor,trial.old.forecast.optics))
    rows = list(records(files,body.Arm()))
    assert len(rows)==70 and sum(r['hit'] for r in rows)==62
    scores = score(rows)
    return dict(cpu=process_time()-start,rows=rows,scores=scores,
               pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    print(d['scores'],d['cpu'])
