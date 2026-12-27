"""CL1786. Verify the intervention window and camera-to-motion consequences."""
import json
from pathlib import Path

import numpy as np

from . import gap_cost as job
from .gap_cost import ROOT, study, old, trial, prior
from .travel_play_score import pair, check, common, src, archive


def evidence(row):
    return dict(n=row['hits'],height=row['heights'],high=row['high'],floor=row['floor'],
                strong=row['strong'],turns=row['full_motion']['measured']['fast'],
                credit=all(row['arcs']),decisions=row['decisions'],end=row['expiry'],
                events=row['flight'],arcs=row['arcs'])


def measure(i,baseline,files,play,sim,constants):
    orig = study.ROOT/f'cost-prior-{i}.json'
    path = study.ROOT/f'prior-{i}.json.gz'
    files.extend([orig,path])
    d = json.loads(orig.read_bytes())
    assert src.pins(list(map(Path,d['pins'])))==d['pins']
    before, = pair.read(path)
    seen, = d['log']
    removed = [r for r in seen if r['remove']]
    old_grade = evidence(baseline['prior'])
    marks = [int(bool(t['mark'])) for t in seen]
    result = dict(seed=before['seed'],prior=old_grade,marks=marks)
    if i not in job.IDS:
        assert not removed
        return dict(result,clean=old_grade)
    assert len(removed)==1 and removed[0]==seen[0] and removed[0]['mark']
    with job.clean():
        r,proof,end,state = old.verify(i,'prior',files)
        cost = json.loads((ROOT/f'cost-prior-{i}.json').read_bytes())
        new, = cost['log']
        assert not any(t['remove'] for t in new)
        assert new[0]==dict(removed[0],remove=False)
        for k in ('warm','idle','prefix','angle','level','release_z','local_body'):
            assert r[k]==before[k]
        at = next(j for j,t in enumerate(r['trace']) if t['obs']['now']>=seen[0]['read']-1.e-9)
        assert before['trace'][:at]==r['trace'][:at]
        a,b = before['detections'],r['detections']
        j = next(j for j,t in enumerate(a) if t['gate']['stamp']==seen[0]['stamp'])
        assert a[:j]==b[:j] and b[j]['ball']==seen[0]['mark'] and a[j]['ball'] is None
        diff = next((k for k,(x,y) in enumerate(zip(before['trace'],r['trace'],strict=True))
                     if x['issued']!=y['issued']),None)
        assert diff is None or diff>=at
        p = old.mechanics(i,r,constants)
        with trial.config(i):
            item, = check.compare(trial.group(i),dict(prior=[r]),dict(prior=end))
        item['prior'].update(prior.check_motor(i,'prior',r,p,state,None,play,sim))
        assert not proof['removed']
        return dict(result,clean=evidence(item['prior']),at=at,diff=diff,proof=proof)


def main():
    files = [*job.inputs(),Path(__file__),Path(pair.__file__)]
    rows = []
    constants = archive.sim.constants()
    with pair.runtime() as (play,sim):
        for k in range(0,24,4):
            path = study.ROOT/f'check-{k}.json.gz'
            files.append(path)
            block = pair.read(path)
            assert src.pins(list(map(Path,block['pins'])))==block['pins']
            for i,b in enumerate(block['rows'],k):
                r = measure(i,b,files,play,sim,constants)
                rows.append(r)
                print(i,r['prior']['n'],r['clean']['n'],pair.cpu(),flush=True)
    common.write(ROOT,dict(rows=rows,simulation_cpu=sum(r['proof']['cpu'] for r in rows if 'proof' in r)),files)


if __name__=='__main__':
    main()
