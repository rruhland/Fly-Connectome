"""CL132. Compare goal switching with and without simultaneous equipment changes."""
from pathlib import Path
from time import process_time
import numpy as np
from . import hidden_grip as job
from .hidden_grip import ROOT,ROLES,PANELS,_write,digest

DATA = ROOT/'actions.npz'
CONDITIONS = [(n,v) for n in (0,1,3) for v in (False,True)]


def schedules(d,visual,models,ids,size,change):
    turns = []
    for twist in ([size,-size] if size else [0]):
        for initial in (-1,1):
            u,block,goals,slots = job.simulate(d,visual,models,ids,twist,initial,change)
            turns.append((u,goals,slots))
    return [np.stack(z) for z in zip(*turns,strict=True)]+[block]


def evaluate(d,ids,actions,goals,slots,block):
    # direction, policy, practice order, time, stress
    y = d['sides'][slots,ids].transpose(0,1,3,2)
    outcomes = y[np.arange(len(slots))[:,None,None,None],np.arange(len(ids)),actions]
    paid = outcomes[...,0]!=0
    hits = outcomes==goals[:,None,None,:,None]
    target = hits[...,0]
    base = ROLES.index('frozen')
    compare = target[:,base:base+1]
    keep = paid[:,base:base+1]
    metrics = dict(legal=paid,target=target,stable=hits.all(-1),gain=target&~compare,loss=~target&compare,
                   legal_gain=paid&~keep,legal_loss=~paid&keep)
    def total(t):
        table = {k:z[...,t].sum(-1).mean((0,2)) for k,z in metrics.items()}
        return {name:{k:float(v[i]) for k,v in table.items()} for i,name in enumerate(ROLES)}
    stages = []
    for j in range(3):
        ix = np.flatnonzero(block==j)
        stages.append(dict(n=len(ix),first=total(ix[:1]),five=total(ix[:5]),all=total(ix)))
    return dict(total=total(slice(None)),stages=stages)


def assess(results):
    summary = {}
    for size in (0,1,3):
        tables = [results[f'{size}-{k}']['total'] for k in range(2)]
        agg = {r:{m:float(np.mean([t[r][m] for t in tables])) for m in tables[0][r]} for r in ROLES}
        def diff(r,key='target'):
            return agg['carry'][key]-agg[r][key]
        if not size:
            passed = min(diff('frozen',k) for k in ('legal','target'))>=-1
        else:
            passed = (min(diff(k) for k in ('frozen','uniform','last','last_side','cold_filter'))>=2
                  and diff('frozen','legal')>=0 and all(t['carry']['target']>t['frozen']['target'] for t in tables))
        summary[str(size)] = dict(means=agg,passed=passed,
            feedback=min(diff(k) for k in ('legal','illegal','binary'))>=1)
    return summary


def report(save=False):
    start = process_time()
    d,visual,models,files = job.inputs()
    files.add(Path(__file__))
    panels,store = {},{}
    for name,ids in PANELS.items():
        results = {}
        for size,change in CONDITIONS:
            key = f'{size}-{int(change)}'
            pack = schedules(d,visual,models,ids,size,change)
            results[key] = evaluate(d,ids,*pack)
            for k,v in zip(('actions','goals','slots','block'),pack,strict=True):
                store[f'{name}-{key}-{k}'] = v.astype(np.int8)
        panels[name] = dict(scenarios=results,summary=assess(results))
    if save:
        np.savez_compressed(DATA,**store)
    with np.load(DATA) as f:
        for k,v in store.items():
            np.testing.assert_array_equal(v,f[k])
    files.add(DATA)
    return dict(panels=panels,roles=list(ROLES),cpu=process_time()-start,
            pins={str(k.resolve().relative_to(Path.cwd())):digest(k) for k in files})


if __name__=='__main__':
    out = report(True)
    _write(ROOT/'results.json',out)
    print(out['cpu'],ROLES)
    for panel,results in out['panels'].items():
        for k,row in results['summary'].items():
            print(panel,k,row['passed'],row['feedback'])
            for metric in ('target','legal','stable'):
                print(metric,[round(row['means'][r][metric],2) for r in ROLES])
