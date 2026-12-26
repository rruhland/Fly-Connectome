"""CL1394. Extract independently verifiable starts from the local pitch histories."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import resource
from time import process_time
from unittest.mock import patch
from . import local_rooms as fresh, response_choice as source
from .local_rooms import local
from .response_choice import fork

ROOT = Path('artifacts/cl1394_motion_window')
DATA = ROOT/'starts.json'
NAMES = ('repeat','fresh')
BRANCHES = ('local','frozen')


def capture(job):
    name,mode,g = job
    before = process_time()
    with (fresh.roster() if name=='fresh' else nullcontext()),local.setting(mode) as player:
        path = player.path(g)
        with patch.multiple(source,run=player,AUDIT=path.parent/'audit.json'),patch.object(player,'path',lambda _:path):
            rows,_ = source.capture(g)
        raw = player.play.sim.play.read(player.path(g))
        for r,z in zip(rows,raw[:8],strict=True):
            r.update(history=name,mode=mode,offer=z['offer'])
            if 'params' not in r:
                continue
            tape = z['trace'][r['cut']:][:r['length']]
            r['cues'] = [dict(j=j,t=j+30*(t['effect']['request']['time']-t['obs']['now']-.5),
                               n=t['effect']['n'],speed=-t['effect']['request']['incoming'])
                         for j,t in enumerate(tape) if t['choice'] and t['effect']['label']]
            r['blend'] = [s['choice']['blend'] if s['choice'] else None for s in tape]
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return rows,process_time()-before+child.ru_utime+child.ru_stime


def main():
    start = process_time()
    jobs = [(name,mode,g) for name in NAMES for mode in BRANCHES for g in range(4)]
    with ProcessPoolExecutor(4,max_tasks_per_child=1) as pool:
        parts,cost = zip(*pool.map(capture,jobs))
    rows = sum(parts,[])
    with fork.runtime() as test:
        checks = fork.verify(test,rows)
    d = dict(rows=rows,checks=checks,cpu=sum(cost)+process_time()-start)
    DATA.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
