"""CL968. Recheck recalibration, equal-duration motion and play on fresh releases."""
import json
from pathlib import Path
from statistics import mean, median
from time import process_time
from unittest.mock import patch
import numpy as np

from . import fresh_grips as run, arc_drift_score as partial
from .fresh_grips import ROOT, ROLES, arc, sim, job, trial, PRIOR
from .arc_drift_score import score, base
from .exposure_score import desk

STAGES = dict(initial=[0], change=[3], restore=[5], repeat=[1,4,6], all=[0,1,3,4,5,6])
validate_complete = base.validate


def validate(r,initial,k,slope):
    if k=='complete':
        return validate_complete(r,initial,'broad',slope)
    assert r['estimate']==initial
    speed = r['drift']
    applied = sum(r['prefix']['origin'])
    derived = initial if speed is None else speed/slope-applied
    partial.validate(dict(r,after=derived),initial,'broad',slope)
    if k=='reset':
        derived = None
    elif k=='direction' and speed is not None:
        derived = 1.75*np.sign(speed)-applied
    assert r['after']==derived
    return r['after']


def window(r):
    trace = r['trace']
    origin = r['prefix']['origin']
    idx = next((i for i,t in enumerate(trace) if t['issued'][1:4]!=origin[1:4]), None)
    if idx is None:
        return None
    block = trace[idx:idx+10]
    assert len(block)==10 and block[0]['started']
    def motion(k):
        q = np.array([v[k] for v in block])
        return desk.quality.score(np.arange(10)/30,q,desk.quality.AXES)['arm']
    return dict(index=idx, actual=motion('measured'), target=motion('issued'))


def verify(g):
    with run.experiment(),patch.multiple(base,ROLES=ROLES,validate=validate):
        records,cpu = base.verify(g)
    start = process_time()
    rows = sim.play.read(ROOT/f'part-{g}.json.gz')
    refs = {}
    for r,(k,m,_) in zip(rows,records,strict=True):
        tag = r['seed'],tuple(r['prefix']['origin'])
        ref = refs.setdefault(tag,r)
        assert r['source']==ref['role']
        assert all(r[item]==ref[item] for item in ('prefix','trace','contacts','detections'))
        assert r['prefix']['origin'][1]==run.target(r['estimate'])*360/4096
        m['source'] = r['source']
        m['window'] = window(r)
        m['partial'] = r['drift'] is not None and arc.original(r) is None
    return records,cpu+process_time()-start


def matched(rows):
    sets = [{r['seed'] for r in arr if r['window']} for arr in rows.values()]
    common = sorted(set.intersection(*sets))
    result = {}
    for k,v in rows.items():
        result[k] = {}
        for kind in ('actual','target'):
            sel = [r['window'][kind] for r in v if r['seed'] in common]
            def med(key):
                values = [r[key] for r in sel if r[key] is not None]
                return median(values) if values else None
            result[k][kind] = dict(turns=sum(r['reversals'] for r in sel),
                                   jerk=med('jerk_per_speed'),path=med('path_deg'),speed=med('speed'))
    return dict(common=common,motion=result)


def grade(groups,waits,holds):
    def subset(indices):
        rows = {k:[r for r in arr if r['offer'] in indices] for k,arr in groups.items()}
        scores = {k:dict(score.audit.full.summary(arr),abs_tilt=mean(abs(r['realized']) for r in arr),
                         missing=sum(r['drift'] is None for r in arr),partial=sum(r['partial'] for r in arr),
                         preparation=mean(r['prep_path'] for r in arr)) for k,arr in rows.items()}
        common = score.audit.full.strongest([r for v in rows.values() for r in v])
        changes = {k:score.audit.full.compare(rows['broad'],rows[k],common) for k in ROLES[1:]}
        motion = {k:score.audit.prior.audit.panel_score.summary([dict(r,**r['movement']) for r in v])
                  for k,v in rows.items()}
        return dict(scores=scores,changes=changes,motion=motion,matched=matched(rows))
    parts = {k:subset(v) for k,v in STAGES.items()}
    p = parts['repeat']
    s,e,m = p['scores'],p['changes'],p['motion']
    new = [a['seed'] for a,b in zip(groups['broad'],groups['reset'],strict=True)
           if a['gate'] is None and b['gate'] is not None]
    controls = ('complete','direction')
    checks = dict(tilt=s['broad']['abs_tilt']<=1 and all(s['broad']['abs_tilt']<s[k]['abs_tilt'] for k in controls),
                  specificity=all(e[k]['pair']['net']>0 for k in controls),
                  pairs=e['reset']['pair']['net']>=3 and e['reset']['pair']['drop_best_group']>0,
                  trimmed=e['reset']['active']['drop_best']>0,
                  total=all(parts['all']['changes'][k]['active']['net']>0 for k in ('complete','reset')),
                  motion=score.audit.prior.audit.audit.movement(m['broad'],m['reset']),
                  release=not new and not parts['all']['motion']['broad']['early'] and
                          not any(w['allowed'] or w['wrote'] for w in waits['broad']))
    return dict(parts=parts,new_misses=new,settle=score.audit.comparison.paired_holds(holds,groups),
                checks=checks,advance=all(checks.values()))


def main():
    start = process_time()
    assert arc.study.train()==json.loads(PRIOR.read_text())
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert all(len(v)==24 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    result = grade(groups,waits,holds)
    files = {Path(__file__),PRIOR,ROOT/'PROTOCOL.md',trial.prior.STATE,score.audit.PLANT,job.pair.host.CAL,
             Path(f'scripts/continual/{job.SCRIPT}.cjs'),
             *[Path(s.__file__) for s in (run,arc,arc.study,partial,base,trial,job,job.room,score,
                                          arc.drift,arc.drift.eye,desk.quality)],
             *[ROOT/f'part-{g}.json.gz' for g in range(4)],
             *[s.ROOT/f'{k}-{g}.json.gz' for s in (arc.study.learned_ready,arc.study.ready_replication)
               for g in range(4) for k in ('online','reset')]}
    pins = {str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files}
    result.update(groups=groups,waits=waits,holds=holds,pins=pins,cpu=cpu+process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['cpu'])
    for name,p in result['parts'].items():
        print(name,[(k,v['pair'],v['triple'],v['all_active'],v['misses'],round(v['abs_tilt'],2))
                    for k,v in p['scores'].items()])


if __name__=='__main__':
    main()
