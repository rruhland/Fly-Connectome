"""CL1175. Replay the motor, visual updates, opening and motion on new mounts."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

from . import soft_mount as run,remount_play_score as panel
from .soft_mount import ROOT,ROLES
from .remount_play_score import sim,audit,base,old,STEP


def verify(g):
    def check(r,parent):
        def reference(a,b,p):
            return panel.reference(a+b,p,18)
        with patch.object(old,'reference',reference):
            return old.check_return(r,parent)
    with patch.object(panel,'check_return',check):
        result = panel.verify(g,run,ROLES)
    for r in sim.play.read(run.path(g)):
        assert max(map(abs,r['prefix']['origin']))<=18*STEP
        assert r['trace'][0]['i']==-15 and r['trace'][15]['i']==0
        assert all(t['issued']==r['prefix']['origin'] for t in r['trace'][:15])
    return result


def opening(rows):
    c = [r['contacts'][0] for r in rows if r['contacts']]
    return dict(n=len(rows),contacts=len(c),time=median(1000*t['time'] for t in c) if c else None,
                speed=median(1000*t['speed'] for t in c) if c else None,
                rise=median(1000*t['rise'] for t in c) if c else None)


def main():
    start = process_time()
    source = run.ROOT.parent/'cl1170_grip_switch/results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,
             *map(Path,json.loads(source.read_text())['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    scores = panel.summarize(groups,waits,traces)
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        scores[k]['opening'] = opening(rows)
        scores[k]['first_opening'] = opening([r for r in rows if not r['offer']])
        scores[k]['switches'] = panel.detail([r for r in rows if r['offer'] in (3,6)])
    contrasts = {b:audit.compare('wide',b,groups,traces,waits,scores) for b in ('anchor','startup')}
    d.update(statistics=scores,contrasts=contrasts,passed=all(all(c['checks'].values()) for c in contrasts.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
