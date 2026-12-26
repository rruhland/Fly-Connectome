"""CL1172. Enumerate feasible pitch allocations and replay the joint and grip updates."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import alignment_share as run,remount_play_score as panel
from .alignment_share import ROOT,ROLES
from .remount_play_score import STEP,sim,old,audit,base


def allocation(estimate,shift,previous):
    centers = [round(v/STEP) for v in previous[1:4]]
    bounds = [range(max(-18,v-30),min(18,v+30)+1) for v in centers]
    initial = min(range(-18,19),key=lambda i:(abs(estimate+shift+3*i*STEP),-i))
    nearest = [min(axis,key=lambda i:abs(initial-i)) for axis in bounds]
    target = max(sum(min(v) for v in bounds),min(sum(max(v) for v in bounds),3*initial))
    direction = 1 if target>sum(nearest) else -1
    feasible = ((x,y,target-x-y) for x in bounds[0] for y in bounds[1] if target-x-y in bounds[2])
    def cost(p):
        return sum(i*i for i in p),tuple(-direction*i for i in p)
    best = min(feasible,key=cost)
    return [0.,*[v*STEP for v in best],0.]


def verify(g):
    def check(r,parent):
        with patch.object(old,'reference',allocation):
            return old.check_return(r,parent)
    with patch.object(panel,'check_return',check):
        result = panel.verify(g,run,ROLES)
    rows = sim.play.read(run.path(g))
    ref = sim.play.read(run.panel.path(g))
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        assert history[0]['prefix']==rows[0]['prefix']
        for r,s in zip(history,[x for x in ref if x['role']=='wide'],strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','sign','angle','level','mode','warm'))
            assert max(map(abs,r['prefix']['origin']))<=18*STEP
    return result


def main():
    start = process_time()
    source = run.panel.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,Path(run.__file__).with_suffix('.cjs'),
             *map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    groups['wide'],waits['wide'] = archive['groups']['wide'],archive['waits']['wide']
    holds.extend(r for r in archive['holds'] if r['role']=='wide')
    traces = {(r['role'],r['seed']):r for module in (run,run.panel) for g in range(4)
              for r in sim.play.read(module.path(g))
              if (r['role']=='wide')==(module is run.panel)}
    scores = panel.summarize(groups,waits,traces)
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        scores[k]['switches'] = panel.detail([r for r in rows if r['offer'] in (3,6)])
        scores[k]['unequal'] = [r['seed'] for r in rows if len(set(r['prefix']['origin'][1:4]))>1]
    contrasts = {b:audit.compare('share',b,groups,traces,waits,scores) for b in ('wide','startup')}
    a,b = [scores[k]['switches'] for k in ('share','wide')]
    contrasts['wide']['checks'].update(error=a['residual']<b['residual'],switch_gain=a['powered']>b['powered'])
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    d.update(statistics=scores,contrasts=contrasts,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'],s['switches'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
