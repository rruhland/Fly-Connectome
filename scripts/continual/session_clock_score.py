"""CL1025. Replay public camera calibration and compare complete altered histories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean,median
from time import process_time
import numpy as np

from . import session_clock as run, camera_carry_score as base, seen_contact_score as labels
from .session_clock import ROOT,ROLES,source,clock,play
from .camera_carry_score import replay,load,full,paired,sim


def verify(g):
    begin = process_time()
    with run.study():
        records,_ = replay.verify(g,ROLES,base.forecast)
    rows = sim.play.read(run.path(g))
    q = np.array([t['measured'] for t in rows[0]['warm']])
    step = clock.prior.fit.STEP
    enc = np.rint(q/step)*step
    np.testing.assert_allclose(enc,[t['encoder'] for t in rows[0]['warm']],atol=1e-10)
    delay = clock.prior.infer(clock.coordinates(enc.tolist()),rows[0]['calibration'])
    ages = []
    for r,spec in zip(rows,source.offers(g),strict=True):
        assert r['delay_ms']==delay and (r['calibration'] is None)==bool(r['offer'])
        (key,_,_,_),place,wrist,offset = spec
        with play.view(g,key,place,wrist,offset):
            _,sensor = sim.motor.prior.rig_for(key['mode'],key['flex'])
            ages.append(sensor.age*1000)
    assert len(set(ages))==1
    return records,dict(group=g,measured=delay,actual=ages[0],n=len(rows[0]['calibration'])),process_time()-begin


def alignment(clocks,rows):
    shifts = {g['group']:g['measured']-50 for g in clocks}
    original,adjusted = [],[]
    for i,r in enumerate(rows):
        if r['lesson'] is not None and r['error'] is not None:
            original.append(abs(r['error']))
            adjusted.append(abs(r['error']-shifts[i//13]))
    return dict(age=mean(abs(r['measured']-r['actual']) for r in clocks),
                fixed=mean(abs(50-r['actual']) for r in clocks),n=len(original),
                original=median(original),adjusted=median(adjusted),worst=max(adjusted),
                large=sum(v>50 for v in adjusted))


def grade(groups,waits,clocks,labels,motion):
    def summarize(rows):
        return {k:full.summary(v) for k,v in rows.items()}
    a,b = groups.values()
    assert [r['seed'] for r in a]==[r['seed'] for r in b] and len(a)==48
    parts = {key:summarize({k:[r for r in v if select(r)] for k,v in groups.items()})
             for key,select in [('cold',lambda r:not r['offer']),('later',lambda r:r['offer']),
                                ('low',lambda r:r['level']==.74),('high',lambda r:r['level']==.83)]}
    delta = full.compare(a,b,full.strongest(a+b))
    quality = alignment(clocks,labels)
    flags = {k:[r['seed'] for r in v+waits[k] if r['recovery']['blade']['flag']] for k,v in groups.items()}
    misses = [x['seed'] for x,y in zip(a,b) if x['gate'] is None and y['gate'] is not None]
    x,y = motion.values()
    assert x['seconds']==y['seconds']
    held = [r['seed'] for v in waits.values() for r in v if r['wrote'] or r['allowed']]
    early = [r['seed'] for r in a+b if r['write'] is not None and r['write']<0]
    checks = dict(age=quality['age']<min(6,quality['fixed']),label=quality['adjusted']<quality['original'],
                  pairs=delta['pair']['net']>=3,omit=delta['pair']['drop_best_group']>0,
                  fourth=delta['triple']['net']>=0,hits=delta['active']['drop_best']>0,
                  motion=all(x[f]<=1.1*y[f] for f in ('turns','jerk','fast')),permission=not (misses or held or early))
    return dict(scores=summarize(groups),parts=parts,quality=quality,flags=flags,changes=delta,checks=checks,
                misses=misses,held=held,early=early)


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,source,clock,base,labels,play,replay,paired)]}
    old,pose,marks = [load(m.ROOT/'results.json',files) for m in (source,clock,labels)]
    for p in (old,pose,marks):
        files.update(map(Path,p['pins']))
    groups,waits = (dict(calibrated=[],fixed=old[k]['nearest']) for k in ('groups','waits'))
    clocks,holds,cpu = [],[],0.
    windows = {k:[] for k in groups}
    with ProcessPoolExecutor(4) as pool:
        for g,(records,clockrow,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            clocks.append(clockrow)
            for k,m,h in records:
                (groups if h is not None else waits)['calibrated'].append(m)
                if h is not None:
                    holds.append(h)
            rows = sim.play.read(run.path(g))
            fixed = [r for r in sim.play.read(source.path(g)) if r['role']=='nearest']
            assert all(rows[0][f]==fixed[0][f] for f in ('warm','idle','prefix','x','cue'))
            for r,s in zip(rows,fixed,strict=True):
                assert r['seed']==s['seed']
                if r['level'] is None:
                    continue
                blocks = [paired.extract(t) for t in (r,s)]
                n = min(map(len,blocks))
                if n:
                    for dst,block in zip(windows.values(),blocks,strict=True):
                        dst.append(paired.measure(block[:n],'measured'))
    movement = {k:paired.totals(v) for k,v in windows.items()}
    result = grade(groups,waits,clocks,marks['data'][source.ROOT.name],movement)
    result.update(clocks=clocks,motion=movement)
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(clocks,result['quality'],result['checks'],result['flags'],result['cpu'])
    print(result['scores'],result['changes']['pair'])
    for k,v in result['parts'].items():
        print(k,[(u,t['pair'],t['triple'],t['all_active']) for u,t in v.items()])


if __name__=='__main__':
    main()
