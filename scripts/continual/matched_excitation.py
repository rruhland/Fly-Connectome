"""CL1070. Match per-axis squared changes without observing their outcomes."""
from pathlib import Path
from functools import lru_cache
from time import process_time
import resource
import subprocess
import json
import numpy as np

from . import desk_crossover as prior
from .desk_crossover import ACTIVE,HOLD,COUNT,sha256

ROOT = Path('artifacts/cl1070_matched_excitation')


@lru_cache(maxsize=None)
def axis(sequence,budget):
    x = np.array(sequence)
    energy = int(x@x)
    assert 0<=budget<=energy
    if budget==energy:
        return sequence
    target = x*np.sqrt(budget/energy)
    # State is the cumulative squared change and the current position in counts.
    cost = np.full((budget+1,69),np.inf)
    cost[0,34] = 0.
    history = []
    for desired in target:
        best = np.full_like(cost,np.inf)
        choice = np.zeros(best.shape,dtype=np.int8)
        for u in range(-8,9):
            step = u*u
            if step>budget:
                continue
            src = slice(max(-u,0),69-max(u,0))
            dst = slice(max(u,0),69-max(-u,0))
            value = cost[:budget+1-step,src]+(desired-u)**2
            view = best[step:,dst]
            mask = value<view
            choice[step:,dst][mask] = u
            np.minimum(view,value,out=view)
        cost = best
        history.append(choice)
    assert np.isfinite(cost[budget]).any()
    pos = int(np.argmin(cost[budget]))
    out = []
    for grid in reversed(history):
        u = int(grid[budget,pos])
        out.append(u)
        pos -= u
        budget -= u*u
    assert pos==34 and budget==0
    return tuple(reversed(out))


def match(sources,rotation):
    def changes(k):
        q = np.array(sources[k])[:,:ACTIVE]/COUNT
        assert np.array_equal(q,q.round())
        return np.diff(q.astype(int),axis=1,prepend=np.zeros((len(q),1,3),int))
    table,bounce = changes('table'),np.roll(changes('bounce'),rotation,axis=0)
    budget = np.minimum((table**2).sum(1),(bounce**2).sum(1))
    def rebuild(matrix):
        out = []
        for episode,limits in zip(matrix,budget,strict=True):
            delta = np.stack([axis(tuple(map(int,col)),int(b)) for col,b in zip(episode.T,limits,strict=True)],axis=1)
            np.testing.assert_array_equal((delta**2).sum(0),limits)
            positions = np.cumsum(delta,axis=0)
            assert abs(positions).max()<=34 and abs(delta).max()<=8
            u = (positions*COUNT).tolist()
            out.append(u+[u[-1]]*HOLD)
        return out
    return dict(table=rebuild(table),bounce=rebuild(bounce))


def evaluate(data,files):
    out = json.loads(subprocess.check_output(['node',prior.SCRIPT],input=json.dumps(data),text=True))
    files.update(map(Path,out['files']))
    rows = [[prior.score(u,order) for order in pair]
            for u,pair in zip(data['targets'],out['results'],strict=True)]
    summary = prior.summarize(rows)
    delta = summary['early']['versus_bounce']
    passed = {r:min(*v['orders'],v['omit_best'])>0 for r,v in delta.items()}
    return dict(summary=summary,passed=passed,node=out['node'],
                motion={k:prior.source_motion(v) for k,v in data['sources'].items()})


def main():
    start = process_time()
    files = {Path(__file__),Path(prior.__file__),ROOT/'PROTOCOL.md',prior.ROOT/'results.json'}
    data,ids = prior.inputs(files)
    old = json.loads((prior.ROOT/'results.json').read_text())
    assert evaluate(data,files)['summary']==old['summary']
    results = []
    for j in range(8):
        sources = match(data['sources'],j)
        result = evaluate(dict(data,sources=sources),files)
        assert result['motion']['table']['rms_deg']==result['motion']['bounce']['rms_deg']
        results.append(result)
        print(j,{k:round(v,5) for k,v in result['summary']['early']['mae'].items()},flush=True)
    passed = {k:all(v['passed'][k] for v in results) for k in results[0]['passed']}
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    seconds = process_time()-start+usage.ru_utime+usage.ru_stime
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    d = dict(ids=ids,cpu=seconds,rotations=results,passed=passed,pins=pins)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(passed,seconds)


if __name__=='__main__':
    main()
