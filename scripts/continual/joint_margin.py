"""CL1222. Offline simultaneous speed margins for a pair of fixed impacts."""
import gzip
import json
from pathlib import Path
from statistics import median
from time import process_time
import numpy as np
from . import short_energy as energy,first_write_frontier as linear

ROOT = Path('artifacts/cl1222_joint_margin')
BASE = ROOT.parent/'cl1219_response_return'


def assess(r,taps):
    impacts = r['contacts']
    if len(impacts)<3:
        return
    need = [energy.evaluate(dict(r,contacts=impacts[i:i+2])) for i in (0,1)]
    if not need[0]['active']:
        return
    origin = np.array(r['prefix']['origin'][1:4])
    trace = r['trace']
    stages = {}
    for j,t in enumerate(trace):
        n,e = t['readout'],t['effect']
        if not n or not t['started'] or t['stopped'] or e['n']>1:
            continue
        if e['n']==0 and not t['opening']:
            continue
        stage = 'third' if e['cue'] else 'confirmed' if e['n'] else 'opening'
        if stage in stages:
            continue
        u = np.array([s['issued'][1:4] for s in trace[j-2:j+1]])/linear.STEP
        args = u[1],origin/linear.STEP,u[1]-u[0],u[2]-u[1],None
        models,recorded = [],[]
        for c,grade in zip(impacts[1:3],need,strict=True):
            h = c['time']*30-t['i']
            if h<=0:
                continue
            p,a = linear.linearize(trace[:j+1],origin,taps,h)
            steps = np.diff([s['issued'][1:4] for s in trace[j-1:j+a.shape[1]//3]],axis=0)/linear.STEP
            pred = p+a@steps.ravel()
            recorded.append(dict(actual=grade['actual'],predicted=float(pred[1:].mean())))
            p[1:] -= grade['minimum']
            models.append((p,a))
        if not models:
            continue
        stages[stage] = dict(i=t['i'],relative=t['i']/30-impacts[1]['time'],recorded=recorded,
                             joint=linear.frontier(models,*args),mean=linear.frontier(models,*args,average=True),
                             smooth=linear.frontier(models,*args,smooth=True))
    return dict(seed=r['seed'],level=r['level'],requirements=need,stages=stages)


def summarize(rows):
    out = {}
    for level in (.57,.76):
        subset = [r for r in rows if r['level']==level]
        target = out[str(level)] = dict(n=len(subset),pair=sum(r['requirements'][1]['active'] for r in subset),
            required=[median(r['requirements'][i]['minimum'] for r in subset) for i in (0,1)])
        for stage in ('opening','confirmed','third'):
            obs = [r['stages'][stage] for r in subset if stage in r['stages']]
            if not obs:
                continue
            errors = [s['recorded'][-1]['predicted']-s['recorded'][-1]['actual'] for s in obs]
            d = target[stage] = dict(n=len(obs),relative=median(s['relative'] for s in obs)*1000,
                                    error=median(map(abs,errors)),bias=median(errors))
            for k in ('joint','mean','smooth'):
                v = [s[k]['free'] for s in obs]
                d[k] = dict(feasible=sum(x is not None and x>=0 for x in v),
                            median=median(x for x in v if x is not None))
    return out


def main():
    start = process_time()
    src = BASE/'results.json'
    files = {src,*map(Path,json.loads(src.read_text())['pins']),Path(__file__),ROOT/'PROTOCOL.md',
             Path(energy.__file__),Path(linear.__file__),linear.FILTERS}
    taps = linear.kernels(json.loads(linear.FILTERS.read_text()))
    scores = {}
    for name in ('switch','stable'):
        rows = []
        for g in range(4):
            with gzip.open(BASE/name/f'part-{g}.json.gz') as f:
                rows.extend(x for r in json.load(f) if r['role']=='carry' and (x:=assess(r,taps)))
        scores[name] = dict(rows=rows,summary=summarize(rows))
        print(name,scores[name]['summary'])
    d = dict(scores=scores,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):energy.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
