"""CL022. Predict from first encoder movement and retain a single timing bit."""
import json
from pathlib import Path
import numpy as np
from . import latency_capture as c
from .early_recovery import digest
from .response_screen import read

ROLES = ('carry','reset','after','stock','early','opposite','wins','faults','informed','nominal')


def inputs(q,prev,ref,u):
    v, gap = (q-prev)/.05, (ref-q)/.05
    return np.stack([np.ones_like(q),q,v,gap,u,np.clip(v,-.5,.5),np.clip(gap,-1,1),
                     np.clip(gap+u,-1,1)],axis=-1)


def train(q,prev,ref,command,encoder):
    # Each original motion, early motion and hold contributes an observed transition.
    x = np.concatenate([inputs(q,prev,ref,u) for u in (
        command[:,0],command[:,1],np.zeros_like(q))])
    y = np.concatenate([encoder[:,j]-q for j in range(3)])
    return np.stack([np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@b)
                     for a,b in zip(x.transpose(1,0,2),y.T,strict=True)])


def infer(weights,q,prev,ref,u,following):
    errors = []
    for rate in (u,np.zeros_like(u)):
        pred = np.sum(inputs(q,prev,ref,rate)*weights,axis=-1)
        errors.append(np.linalg.norm(following-q-pred))
    return int(errors[1]<errors[0])


def score_stream(rows, packet, weights, role):
    # The driver supplies only the observation for the issued action and its award.
    n = len(rows)
    carried = 0
    outcomes = []
    for i,r in enumerate(rows):
        delayed = int(n//4 <= i < 3*n//4)
        env = 0 if role=='nominal' else delayed
        if role in ('stock','nominal','reset'):
            first = 0
        elif role=='informed':
            first = delayed
        elif role=='early':
            first = 1
        elif role=='opposite':
            first = 1-carried
        else:
            first = carried
        q, prev, ref, command, encoder, paid = (packet[k][i] for k in
            ('q','prev','ref','command','encoder','paid'))
        obs = encoder[2 if env else first]
        inferred = infer(weights,q,prev,ref,command[first],obs)
        second = first if role in ('stock','early','after','nominal','informed') else inferred
        win = bool(paid[env,first,second])
        if (role!='wins' or win) and (role!='faults' or not win):
            carried = inferred
        outcomes.append((first,inferred,second,int(win)))
    return np.array(outcomes)


def diff(y,ref):
    return dict(gained=int((y>ref).sum()),displaced=int((y<ref).sum()),net=int(y.sum()-ref.sum()))


def summary(rows, packet, weights):
    n = len(rows)
    a,b = n//4,3*n//4
    truth = np.zeros(n,int)
    truth[a:b] = 1
    records = {role:score_stream(rows,packet,weights,role) for role in ROLES}
    stats = {}
    for role,trials in records.items():
        y = trials[:,3]
        stats[role] = dict(total=int(y.sum()), blocks=[int(z.sum()) for z in np.split(y,[a,b])],
            first_six=[int(y[i:i+6].sum()) for i in (0,a,b)], switches=y[[a,b]].tolist(),
            fast=sum(int(w) for w,r in zip(y,rows) if r['fast']),
            correct=int((trials[:,1]==(0 if role=='nominal' else truth)).sum()),
            vs_reset=diff(y,records['reset'][:,3]),vs_stock=diff(y,records['stock'][:,3]),
            revisit=diff(y[b:],records['nominal'][b:,3]))
    return dict(n=n, fast=sum(r['fast'] for r in rows),stats=stats,
                records={k:v.tolist() for k,v in records.items()})


def report():
    meta = read(c.ROOT/'cases.json')
    assert all(digest(f)==v for f,v in meta['pins'].items())
    with np.load(c.DATA) as data:
        packet = dict(data)
    groups = (slice(0,133),slice(133,220),slice(220,275))
    ids = [{r['launch'] for r in meta['rows'][part]} for part in groups]
    assert sum(map(len,ids))==len(set.union(*ids))
    weights = train(**{k:v[:133] for k,v in packet.items() if k!='paid'})
    panels = [summary(meta['rows'][part],{k:v[part] for k,v in packet.items()},weights)
              for part in groups[1:]]
    def total(k):
        return sum(p['stats'][k]['total'] for p in panels)
    delayed = [p['stats']['informed']['blocks'][1]-p['stats']['stock']['blocks'][1] for p in panels]
    launch = np.array([r['launch'] for r in meta['rows'][133:]])
    advantage = np.concatenate([np.array(p['records']['carry'])[:,3]-
                                np.array(p['records']['reset'])[:,3] for p in panels])
    leave = int(min(advantage[launch!=k].sum() for k in set(launch)))
    informed = bool(min(delayed)>=0 and sum(delayed)>=5)
    carry = (informed and total('carry')>=total('reset')+3 and
             total('carry')>max(total('stock'),total('early')) and leave>0 and
             all(p['stats']['carry']['vs_reset']['net']>0 for p in panels))
    return dict(source=digest(c.ROOT/'cases.json'), weights=weights.tolist(),panels=panels,
                launches=list(map(len,ids)), delay_gain=delayed, informed=informed,
                carry=carry, signs=carry and total('carry')>max(total('wins'),total('faults')),
                leave_one_launch=leave,totals={k:total(k) for k in ROLES})


if __name__=='__main__':
    result=report()
    (c.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in result.items() if k not in ('weights','panels')})
