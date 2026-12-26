"""Learn transient response shapes from public movements. No motor connection."""
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from .opening_replay import LEVER,arm,trajectory
from .cross_axis import STEP

ROOT = Path('artifacts/cl1271_response_shape')
BASE = Path('artifacts/cl696_desk_response/results.json')


def records(raw):
    timing = {}
    for row in csv.DictReader(StringIO(raw)):
        dt = sum(float(row[k]) for k in ('sense_ms','choose_ms','convert_ms','ack_ms'))
        timing.setdefault(row['id'],[]).append(float(row['read_ms'])+dt)
    for key,t in arm.logs.read(StringIO(raw)):
        read,u,q = map(np.asarray,zip(*t,strict=True))
        ack = np.array(timing[key])
        assert np.all(ack>read) and np.all(ack[:-1]<read[1:]) and not q[0].any()
        yield key,u,q,read,ack


def basis(u,read=None,ack=None,shift=0.):
    du = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    if read is None:
        read = np.arange(len(u))*1000/30
        ack = read+7
    age = (read[:,None]-ack[None,:]-25-shift)*.03
    # Shape [read, write, knot], linear interpolation and final value held.
    pos = np.clip(age,0.,9.)
    x = np.maximum(0.,1.-np.abs(pos[:,:,None]-np.arange(1,10)))
    return np.einsum('ijk,ja->iak',x,du)


def predict(x,w):
    return np.einsum('ijk,jk->ij',x,w)


def fit(trials,w):
    X = np.concatenate([basis(u)[1:6] for _,u,*_ in trials])
    y = np.concatenate([q[1:6] for _,u,q,*_ in trials])
    residual = y-predict(X,w)
    new = w.copy()
    for k in range(3):
        a = X[:,k,:4]
        new[k,:4] += np.linalg.solve(np.eye(4)+a.T@a,a.T@residual[:,k])
    elbow = w.copy()
    elbow[1] = new[1]
    pred = predict(X,w)
    gain = (pred*y).sum(axis=0)/(pred*pred).sum(axis=0)
    shifts = np.arange(-20,21)
    losses = []
    for delay in shifts:
        z = np.concatenate([basis(u,shift=delay)[1:6] for _,u,*_ in trials])
        losses.append(np.square(y-predict(z,w)).mean(axis=0))
    lag = shifts[np.argmin(losses,axis=0)]
    model = arm.Profile()
    for key,u,q,read,_ in trials:
        model.follow(list(zip(read,u,q,strict=True)))
    return dict(original=w,shape=new,elbow=elbow,gain=w*gain[:,None],lag=lag,
                impulse=model.model.w.reshape(3,8))


def estimates(weights,u,read,ack):
    w = weights['original']
    x = basis(u)
    out = {k:predict(x,weights[k]) for k in ('original','shape','elbow','gain')}
    out['timing'] = predict(basis(u,read,ack),w)
    out['delay'] = np.stack([predict(basis(u,shift=d),w)[:,j] for j,d in enumerate(weights['lag'])],axis=1)
    out['impulse'] = np.vstack((np.zeros(3),trajectory(u[:-1],weights['impulse'])))
    return out


def evaluate(trial,weights):
    key,u,q,read,ack = trial
    y = np.diff(q,axis=0)
    du = np.diff(u,axis=0,prepend=np.zeros((1,3)))[:-1]
    i = np.arange(len(y))
    groups = dict(first=i<5,later=i>=5,positive=(i>=5)&(du[:,1]>0),
                  negative=(i>=5)&(du[:,1]<0),held=(i>=5)&(du[:,1]==0))
    def score(pred):
        err = pred[1:]-q[1:]
        change = np.diff(pred,axis=0)-y
        def block(mask):
            a,b = err[mask],change[mask]
            return dict(n=len(a),position=abs(a).mean(axis=0).tolist(),lift=float(abs(a@LEVER).mean()),
                        delta=abs(b).mean(axis=0).tolist(),travel=float(abs(b@LEVER).mean()))
        return dict(steps=change[:5].tolist(),offset=err[:5].tolist(),
                    **{k:block(m) for k,m in groups.items() if m.any()})
    return dict(id=key,opening=u[0].tolist(),dt=np.diff(read[:6]).tolist(),ack=(ack-read)[:5].tolist(),
                scores={k:score(v) for k,v in estimates(weights,u,read,ack).items()})


def summary(rows,part):
    pairs = [r['scores'] for r in rows if part in r['scores']['original']]
    stats = {}
    if not pairs:
        return stats
    for k in pairs[0]:
        entries = [r[k][part] for r in pairs]
        stats[k] = {m:np.mean([r[m] for r in entries],axis=0).tolist() for m in entries[0]}
        effect = [r[k][part]['delta'][1]-r['elbow'][part]['delta'][1] for r in pairs]
        stats[k].update(n=sum(r['n'] for r in entries),wins=sum(v>0 for v in effect),
                        outside=float(np.mean(sorted(effect)[:-1])) if len(effect)>1 else None)
    return stats


def main():
    start = process_time()
    raw = arm.logs.recorded()
    data = list(records(raw))
    assert [int(t[0]) for t in data]==list(range(41,59))
    original = np.array(json.loads(BASE.read_text())['gain'])
    weights = fit(data[:10],original)
    rows = [evaluate(t,weights) for t in data[10:]]
    stats = {k:{tag:summary(group,tag) for tag in ('first','later','positive','negative','held')}
             for k,group in [('all',rows),('omit',[r for r in rows if r['id']!='56'])]}
    f,l = stats['all']['first'],stats['all']['later']
    passes = (f['elbow']['delta'][1]<=.8*f['original']['delta'][1]
              and min(f[k]['outside'] for k in ('original','gain','delay'))>0
              and l['elbow']['delta'][1]<=1.1*l['original']['delta'][1])
    files = {Path(__file__),ROOT/'PROTOCOL.md',BASE,arm.PRIOR,Path(arm.logs.__file__),Path(arm.__file__),
             Path(__file__).with_name('opening_replay.py'),Path(__file__).with_name('cross_axis.py')}
    out = dict(fits={k:v.tolist() for k,v in weights.items()},rows=rows,stats=stats,passed=passes,
               source=arm.logs.SOURCE,digest=sha256(raw.encode()).hexdigest(),cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(passes,weights['lag'],weights['shape'][:,:4],out['cpu'])
    for k,v in f.items():
        print(k,*[round(x,4) for x in (*v['delta'],v['travel'],v['lift'],l[k]['delta'][1],v['outside'])])


if __name__=='__main__':
    main()
