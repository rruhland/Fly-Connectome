"""CL1400. Recover CL1399 motion with identical public and physical history."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import resource
from time import process_time
from unittest.mock import patch
from . import next_flight as play, response_choice as source
from .response_choice import fork

ROOT = Path('artifacts/cl1400_pitch_space')
DATA = ROOT/'starts.json'


def capture(job):
    name,g = job
    before = process_time()
    with play.setting(name,'local') as player:
        path = player.path(g)
        with patch.multiple(source,run=player,AUDIT=path.parent/'audit.json'),patch.object(player,'path',lambda _:path):
            rows,_ = source.capture(g)
        raw = player.play.sim.play.read(path)
        for r,z in zip(rows,raw[:8],strict=True):
            r.update(history=name,offer=z['offer'])
            if 'params' not in r:
                continue
            tape = z['trace'][r['cut']:][:r['length']]
            for j,t in enumerate(tape):
                c = t['choice']
                if c and c['period'] is not None:
                    r['decision'] = j
                    r['period'] = c['period']
                    assert r['update']
                    r['update'] = (r['update'][0],j+c['originalH'],c['ratio'])
                    break
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return rows,process_time()-before+child.ru_utime+child.ru_stime


def main():
    start = process_time()
    jobs = [(name,g) for name in play.GROUPS for g in range(4)]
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
