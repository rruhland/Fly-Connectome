"""CL1849. Evaluate all learners on the same chronological observed commands."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import response_library as model, response_library_sim as sim
from . import trust_receipt_score as prior

ROOT = Path('artifacts/cl1849_response_library')
ARCHIVE = prior.ROOT/'results.json.gz'
ROLES = ('return','reset','recent','running','fixed','random','narrow','recursive','repeat')


def learners(models):
    modes = {k:model.Library(models['broad'],k) for k in ROLES[:5]}
    modes.update({k:model.Library(models[k]) for k in ('random','narrow')})
    modes['recursive'] = model.Recursive(models['broad'])
    return modes


def movement(modes,u,q):
    for a in modes.values():
        a.start()
    values = []
    for i,x in enumerate(q):
        command = u[i] if i<len(u) else None
        forecasts = [a.step(x,command) for a in modes.values()]
        if command is None:
            break
        v = x-q[max(0,i-1)]
        values.append(np.stack(forecasts+[np.stack([v,2*v])]))
    predictions = np.stack(values)
    def stats(k):
        n = len(q)-k
        y = q[k:]-q[:n]
        error = np.abs(predictions[:n,:,k-1]-y[:,None]).mean(2)
        return dict(first=error[0],early=error[:5].mean(0),all=error.mean(0))
    return dict(one=stats(1),two=stats(2),p=predictions,u=u,q=q)


def describe(batch):
    metrics = {}
    for horizon in ('one','two'):
        summary = {}
        for window in ('first','early','all'):
            x = np.stack([np.mean([v[horizon][window] for v in group],0) for group in batch])
            diff = x-x[:,:1]
            summary[window] = dict(mean=x.mean(0),worst=x.max(0),wins=(diff>1.e-9).sum(0),
                                   losses=(diff< -1.e-9).sum(0),n=len(x))
            if len(x)>1:
                summary[window]['omit'] = (diff.sum(0)-diff.max(0))/(len(x)-1)
        metrics[horizon] = summary
    return metrics


def experiment(models,desk):
    actors = learners(models)
    records = [dict(id=int(key),**movement(actors,u,q)) for key,u,q in desk]
    summaries = {}
    for key,batch in [('first',records[:1]),('practice',records[1:10]),('later',records[10:])]:
        summaries[key] = describe([[r] for r in batch])
    return dict(rows=records,stats=summaries)


def test(models,examples):
    records = []
    for seq in examples:
        roles = learners(models)
        records.append([dict(key=name,**movement(roles,u,q)) for name,u,q in seq])
    summary = {}
    windows = dict(first=[0],other=[1],changed=[2],table=[3],back=[4],final=[5],repeats=[1,3,5])
    for key,indices in windows.items():
        summary[key] = describe([[r[i] for i in indices] for r in records])
    return dict(rows=records,stats=summary)


def physical():
    from io import StringIO
    old = prior.old
    raw = old.logs.recorded()
    rows = []
    for key,tape in old.logs.read(StringIO(raw)):
        q = np.rint(np.array([t[2] for t in tape])/old.STEP)
        a = np.rint(np.array([t[1] for t in tape])/old.STEP)
        u = np.diff(a[:-1],axis=0,prepend=np.zeros((1,3)))
        rows.append((key,u,q))
    assert [int(k) for k,_,_ in rows]==list(range(41,59))
    return rows,{old.logs.SOURCE:prior.sha256(raw.encode()).hexdigest()}


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(model.__file__),Path(sim.__file__),ARCHIVE,
             Path(prior.__file__),Path(prior.old.__file__),Path(prior.old.logs.__file__),
             sim.table.DONOR,*(Path(v.__file__) for v in (sim.table,sim.table.motor,sim.table.windows))]
    train,held = sim.requests()
    models,indices = sim.train_library(train)
    generated = test(models,sim.simulated(held))
    events,pins = physical()
    desk = experiment(models,events)
    comparator = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    ref = [r for r in comparator['rows'] if r['kind']=='desk']
    for item in desk['rows']:
        q = item['q']
        previous = [r for r in ref if int(r['key'])==item['id']]
        np.testing.assert_allclose(q[2:]-q[:-2],[r['y'] for r in previous],atol=1.e-8)
    d = dict(pins=prior.util.pins(files)|pins,cpu=process_time(),desk=desk,sim=generated,
             roles=ROLES,models=models,ids=indices,training=[k for k,_ in train],held=[k for k,_ in held])
    print(ROLES,flush=True)
    for key in ('desk','sim'):
        for k,stats in d[key]['stats'].items():
            print(key,k,np.round(stats['two']['early']['mean'],3),flush=True)
    prior.write(ROOT/'results.json.gz',d)


if __name__=='__main__':
    main()
