"""CL1787. Reissue all actions on the 12 affected drops and rerun the same memory."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import drive_choice as _base  # Load historical dependencies before the new wrappers.
from . import intact_play as run, travel_play_summary as lesson
from .intact_play import job, study, prior, ROOT, IDS, clean
from .travel_play_score import pair, src, common


def main():
    files = [*run.inputs(),Path(__file__),Path(lesson.__file__),Path(lesson.memory.__file__),
             job.ROOT/'results.json.gz']
    records = pair.read(files[-1])
    constants = prior.archive.sim.constants()
    w = np.array(pair.read(study.FIT)['w'][14])[None]
    rows,logs = [],[]
    with pair.runtime() as (play,sim):
        for start in range(0,24,4):
            path = study.ROOT/f'check-{start}.json.gz'
            files.append(path)
            block = pair.read(path)
            assert src.pins(list(map(Path,block['pins'])))==block['pins']
            batch = []
            for i,b in enumerate(block['rows'],start):
                r = b
                if i in IDS:
                    with patch.object(study,'config',clean):
                        r = prior.one(i,files,constants,w,play,sim)
                    assert r['seed']==b['seed']
                    assert all(t['removed']==0 for t in r['proof'].values())
                old = records['rows'][i]['clean']
                assert old['n']==r['prior']['hits'] and old['turns']==r['prior']['full_motion']['measured']['fast']
                assert old['arcs']==r['prior']['arcs']
                batch.append(r)
                print(i,r['prior']['hits'],r['active']['hits'],pair.cpu(),flush=True)
            info = {k:lesson.history(batch,k=='wrong') for k in ('online','wrong')}
            for j,r in enumerate(batch):
                for k,x in info.items():
                    r[k] = r[study.MODES[x[j]['action']]]
                r['switch'] = r[study.MODES[int(j>0)]]
            logs.append(info)
            rows.extend(batch)
    stats = {k:lesson.totals(group) for k,group in [('all',rows),('weak',[r for r in rows if r['level']<.70]),
                                                   ('lively',[r for r in rows if r['level']>.70])]}
    cpu = sum(rows[i]['proof']['active']['cpu'] for i in IDS)
    for r in rows:
        for k in ('online','wrong','switch'):
            del r[k]
    common.write(ROOT,dict(rows=rows,logs=logs,stats=stats,simulation_cpu=cpu),files)


if __name__=='__main__':
    main()
