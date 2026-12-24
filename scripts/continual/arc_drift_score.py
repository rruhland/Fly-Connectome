"""CL965. Independent regressions, paired trajectory and movement audit."""
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch
import numpy as np

from . import arc_drift as run, drift_ready_score as base
from .arc_drift import ROOT, study
from .drift_ready_score import score


def validate(v,initial,k,slope):
    assert v['estimate']==initial and k=='broad'
    marks = run.drift.eye.sim_marks(v['detections'])
    label = run.drift.eye.landmarks(marks)
    if label:
        speed = 1000*label['drift_r']/label['interval_ms']
    else:
        pts = run.window(marks)
        speed = None
        if pts:
            design = [[1,p.frame/1000,p.gap] for p in pts]
            speed = np.linalg.lstsq(design,[p.dx for p in pts],rcond=None)[0][1]
    new = initial
    if speed is not None:
        np.testing.assert_allclose(v['drift'],speed,atol=1e-8,rtol=0)
        new = v['drift']/slope-sum(v['prefix']['prep'][-1]['issued'])
    else:
        assert v['drift'] is None
    assert v['after']==new
    return new


def verify(g):
    with run.experiment(),patch.multiple(base,ROLES=('broad',),validate=validate):
        return base.verify(g)


def common(g):
    ref = [r for r in study.sim.play.read(study.path(g)) if r['role']=='broad']
    rows = study.sim.play.read(ROOT/f'part-{g}.json.gz')
    changed = []
    for a,b in zip(ref,rows,strict=True):
        assert a['seed']==b['seed']
        if a['estimate']==b['estimate']:
            assert a['trace']==b['trace'] and a['prefix']==b['prefix'] and a['detections']==b['detections']
        else:
            if not changed:
                assert previous['drift'] is None and update['drift'] is not None
            changed.append(a['seed'])
        previous,update = a,b
    return changed


def grade(groups,waits,holds):
    result = base.grade(groups,waits,holds)
    direct = {k:score.audit.full.compare([v for v in groups['broad'] if v['offer'] in indices],
                                          [v for v in groups['plain'] if v['offer'] in indices],None)
              for k,indices in [('second',[5,6]),('repeat',[1,2,5,6])]}
    result['direct'] = direct
    result['checks'].update(later=all(direct['second'][k]['net']>0 for k in ('pair','triple')),
                            trimmed=direct['repeat']['active']['drop_best']>0)
    result['advance'] = all(result['checks'].values())
    return result


def main():
    start = process_time()
    archive = study.ROOT/'results.json'
    old = json.loads(archive.read_text())
    assert all(score.base.digest(k)==v for k,v in old['pins'].items())
    groups,waits,holds,cpu = score.base.collect(('broad',),verify,study.job.room.ROOMS)
    changed = [common(g) for g in range(4)]
    for dst,k in ((groups,'groups'),(waits,'waits')):
        for name,rows in old[k].items():
            alias = 'plain' if name=='broad' else name
            dst[alias] = [dict(r,role=alias) for r in rows]
    holds.extend(dict(r,role='plain' if r['role']=='broad' else r['role']) for r in old['holds'])
    result = grade(groups,waits,holds)
    files = {Path(__file__),Path(run.__file__),Path(base.__file__),archive,ROOT/'screen.json',ROOT/'PROTOCOL.md',
             *[ROOT/f'part-{g}.json.gz' for g in range(4)]}
    pins = {str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files}
    result.update(groups=groups,waits=waits,holds=holds,changed=changed,pins=pins,cpu=cpu+process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['cpu'])
    for name,p in result['parts'].items():
        print(name,[(k,v['pair'],v['triple'],v['all_active'],v['missing'],round(v['abs_tilt'],2))
                    for k,v in p['scores'].items()])


if __name__=='__main__':
    main()
