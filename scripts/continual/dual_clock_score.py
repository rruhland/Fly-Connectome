"""CL1036. Verify each independent history and check wrist timing against controls."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch
import numpy as np

from . import dual_clock as run,changing_clock_score as control
from .dual_clock import ROOT,ROLES,play,sim,fit,base
from .camera_carry_score import replay,load,full,paired,save


def verify(g):
    begin = process_time()
    rows = sim.play.read(run.path(g))
    read = sim.play.read
    out = []
    # The clock controls can differ on their very first stroke. Each
    # history gets a separate replay and its own public feedback.
    for k in ROLES:
        batch = [r for r in rows if r['role']==k]
        def subset(path):
            return batch if Path(path)==run.path(g) else read(path)
        with run.study(),patch.object(sim.play,'read',subset):
            records,_ = replay.verify(g,(k,),control.forecast)
        out.extend(records)
    return out,process_time()-begin


def audit(g,rows):
    first = rows[0]
    step = fit.fit.STEP
    q = np.rint(np.array([t['measured'] for t in first['warm']])/step)*step
    np.testing.assert_allclose(q,[t['encoder'] for t in first['warm']],atol=1.e-10)
    a = fit.estimate(q,first['wrist_marks'])
    side = fit.prior.infer(base.clock.coordinates(q.tolist()),first['calibration'])
    estimates = dict(separate=a,shared=side,nominal=50)
    for r in rows:
        assert r['delay_ms']==side and r['wrist_ms']==estimates[r['role']]
        if not r['offer']:
            assert all(r[k]==first[k] for k in ('warm','idle','prefix','wrist_marks','calibration','cue'))
        else:
            assert r['wrist_marks'] is None and r['calibration'] is None
    return dict(g=g,actual=run.AGES[g],n=len(first['wrist_marks']),**estimates)


def grade(groups,waits,clocks,windows):
    metrics = {key:{k:full.summary([r for r in v if select(r)]) for k,v in groups.items()}
               for key,select in [('all',lambda r:True),('cold',lambda r:not r['offer']),
                                  ('later',lambda r:r['offer']),('low',lambda r:r['level']==.74),
                                  ('high',lambda r:r['level']==.83)]}
    errors = {k:mean(abs(v[k]-v['actual']) for v in clocks) for k in ROLES}
    flags = {k:[r['seed'] for r in v+waits[k] if r['recovery']['blade']['flag']] for k,v in groups.items()}
    early = [r['seed'] for v in groups.values() for r in v if r['write'] is not None and r['write']<0]
    held = [r['seed'] for v in waits.values() for r in v if r['allowed'] or r['wrote']]
    motion = {k:paired.totals(v) for k,v in windows.items()}
    a = groups['separate']
    changes,tests = {},{}
    for k in ROLES[1:]:
        b = groups[k]
        missed = [r['seed'] for r,s in zip(a,b,strict=True) if r['gate'] is None and s['gate'] is not None]
        delta = changes[k] = full.compare(a,b,full.strongest(a+b))
        gains = [delta[f]['net'] for f in ('pair','triple')]
        tests[k] = dict(permission=not (missed or early or held),missed=missed,
                        flags=len(flags['separate'])<=len(flags[k]),play=min(gains)>=0 and max(gains)>=2,
                        total=delta['active']['drop_best']>0,
                        movement=all(motion['separate'][f]<=1.1*motion[k][f] for f in ('fast','turns','jerk')))
    return dict(metrics=metrics,errors=errors,changes=changes,tests=tests,flags=flags,motion=motion,
                early=early,held=held,timing=errors['separate']<min(7,errors['nominal'],errors['shared']))


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(run.__file__).with_suffix('.cjs'),
             *[run.path(g) for g in range(4)],*[Path(m.__file__) for m in (fit,base,play,run,control,replay,paired)]}
    for m in (base,fit):
        old = load(m.ROOT/'results.json',files)
        files.update(map(Path,old['pins']))
    groups,waits,windows = ({k:[] for k in ROLES} for _ in range(3))
    cpu,holds,clocks,roll = 0.,[],[],[]
    with ProcessPoolExecutor(4) as pool:
        for g,(records,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            rows = sim.play.read(run.path(g))
            clocks.append(audit(g,rows))
            for (k,m,h),r in zip(records,rows,strict=True):
                assert (k,m['seed'])==(r['role'],r['seed'])
                (groups if h is not None else waits)[k].append(m)
                if h is not None:
                    holds.append(h)
            for j in range(6):
                seq = [r for r in rows if r['offer']==j]
                assert [r['role'] for r in seq]==list(ROLES) and len({r['seed'] for r in seq})==1
                blocks = [paired.extract(r) for r in seq]
                n = min(map(len,blocks))
                if n:
                    for k,v in zip(ROLES,blocks,strict=True):
                        windows[k].append(paired.measure(v[:n],'measured'))
                roll.append(dict(seed=seq[0]['seed'],**{v['role']:sum(t['issued'][4]!=u['issued'][4]
                    for t,u in zip(seq[0]['trace'],v['trace'],strict=True)) for v in seq[1:]}))
    result = grade(groups,waits,clocks,windows)
    result.update(clocks=clocks,windows=windows,roll=roll)
    save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['clocks'],result['errors'],result['cpu'])
    print(result['tests'],result['metrics']['all'])
    print([(k,v['fast'],v['turns'],v['jerk']) for k,v in result['motion'].items()])


if __name__=='__main__':
    main()
