"""CL1173. Check the single-exchange delay and score matched play."""
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import quiet_gap as run,remount_play_score as panel,turn_events
from .quiet_gap import ROOT,ROLES
from .remount_play_score import STEP,sim,old,audit,base


def check_gaps(r):
    trace = r['trace']
    origin = r['prefix']['origin']
    count = 0
    for i,t in enumerate(trace):
        if not t['started'] or t['stopped'] or t['readout'] or not trace[i-1]['readout']:
            continue
        assert i>=2
        for j in (1,2,3):
            last = trace[i-1]['issued'][j]
            desired = origin[j]+STEP*math.floor(.75*(last-origin[j])/STEP+.5)
            request = min(last+8*STEP,max(last-8*STEP,desired))
            if (request-last)*(last-trace[i-2]['issued'][j])<0:
                count += 1
                request = last
            assert t['issued'][j]==request,(r['seed'],i,j,t['issued'][j],request)
    return count


def verify(g):
    def check(r,parent):
        def reference(a,b,p):
            return panel.reference(a+b,p,18)
        with patch.object(old,'reference',reference):
            return old.check_return(r,parent)
    with patch.object(panel,'check_return',check):
        result = panel.verify(g,run,ROLES)
    rows = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.panel.path(g)) if r['role']=='wide']
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        assert history[0]['prefix']==ref[0]['prefix']
        for r,s in zip(history,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','sign','angle','level','mode','warm'))
            assert max(map(abs,r['prefix']['origin']))<=18*STEP
            check_gaps(r)
    return result


def main():
    start = process_time()
    source = run.panel.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,Path(run.__file__).with_suffix('.cjs'),
             Path(turn_events.__file__),turn_events.ROOT/'results.json',
             *map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    groups['wide'],waits['wide'] = archive['groups']['wide'],archive['waits']['wide']
    holds.extend(r for r in archive['holds'] if r['role']=='wide')
    traces = {(r['role'],r['seed']):r for module in (run,run.panel) for g in range(4)
              for r in sim.play.read(module.path(g))
              if (r['role']=='wide')==(module is run.panel)}
    scores = panel.summarize(groups,waits,traces)
    for k in ROLES:
        scores[k]['deferred'] = [check_gaps(traces[k,r['seed']]) for r in groups[k]]
    contrasts = {b:audit.compare('quiet',b,groups,traces,waits,scores) for b in ('wide','startup')}
    c = contrasts['wide']
    a,b = [c['motion'][k] for k in ('quiet','wide')]
    events = turn_events.localize(*[[traces[k,r['seed']] for r in groups[k]] for k in ('quiet','wide')],
                                  dict(motion=dict(grip=a,wide=b)))
    events['quiet'] = events.pop('grip')
    c['checks'].update(hits=c['changes']['active']['net']>=0,measured=a['fast']<=.90*b['fast'],
                       issued=events['quiet']['issued']<events['wide']['issued'])
    d.update(statistics=scores,contrasts=contrasts,events=events,passed=all(c['checks'].values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
