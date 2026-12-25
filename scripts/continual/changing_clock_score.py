"""CL1029. Check causal play and clock memory against each recorded history."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np

from . import changing_clock as run,camera_carry_score as base
from .changing_clock import ROOT,ROLES,play,sim,model,source,clock
from .camera_carry_score import replay,load,full,prior


def forecast(history,r,model):
    return base.forecast(history,dict(r,role='nearest'),model)


def verify(g):
    begin = process_time()
    with run.study():
        records,_ = replay.verify(g,ROLES,forecast)
    return records,process_time()-begin


def timing(g,rows):
    first = rows[0]
    step = clock.prior.fit.STEP
    enc = np.rint(np.array([t['measured'] for t in first['warm']])/step)*step
    np.testing.assert_allclose(enc,[t['encoder'] for t in first['warm']],atol=1e-10)
    age = anchor = clock.prior.infer(clock.coordinates(enc.tolist()),first['calibration'])
    taps = None
    entries = []
    for r,spec in zip(rows,run.offers(g),strict=True):
        (key,level,angle,j),place,wrist,offset = spec
        assert age==r['delay_ms'] and (r['calibration'] is None)==bool(j)
        with play.view(g,key,place,wrist,offset),run.sensor_shift(run.SHIFTS[j]*(-1)**g):
            rig,sensor = sim.motor.prior.rig_for(key['mode'],key['flex'])
            side,hand = [sim.play.desk.optics.Stream(rig,sensor,k,key['seed']).sensor for k in (False,True)]
            assert hand.age==sensor.age and abs(side.age-hand.age-run.SHIFTS[j]*(-1)**g*.001)<1.e-10
        obs = model.observe(r['trace'],0,2.,0.)
        travel = float(np.ptp(obs[1]))
        entries.append(dict(g=g,j=j,seed=key['seed'],travel=travel,age=age,actual=side.age*1000,
                            wrist=hand.age*1000,change=bool(j and run.SHIFTS[j]!=run.SHIFTS[j-1])))
        if r['role']=='adapt' and travel>=5:
            if j==0:
                taps = model.learn(obs,anchor)
            elif taps is not None:
                age = int(np.clip(model.read(obs,anchor,taps,[taps])['learned'],20,80))
    return entries


def grade(groups,waits,holds,ages):
    result = base.contrast(groups,waits,holds,ROLES)
    def part(select):
        out = {}
        for k,rows in ages.items():
            data = [r for r in rows if select(r)]
            ids = {r['seed'] for r in data}
            summary = full.summary([r for r in groups[k] if r['seed'] in ids])
            out[k] = dict(summary,mae=mean(abs(r['age']-r['actual']) for r in data),
                          quiet=sum(r['travel']<5 for r in data))
        return out
    sections = {k:part(select) for k,select in [('cold',lambda r:r['j']==0),('later',lambda r:0<r['j']<12),
                ('changed',lambda r:r['change']),('same',lambda r:0<r['j']<12 and not r['change'])]}
    omit = [part(lambda r:0<r['j']<12 and r['g']!=g) for g in range(4)]
    def improves(p):
        return p['adapt']['mae']<p['startup']['mae']
    changes = result['parts']['later']['changes']['startup']
    pair = [changes[k] for k in ('pair','triple')]
    check,prep = result['checks']['startup'],result['prep']
    passed = dict(age=all(improves(x) for x in [sections['later'],sections['same'],*omit]),
                  gain=any(d['net']>=3 and d['drop_best_group']>0 for d in pair),
                  retained=all(d['net']>=0 for d in pair) and changes['active']['net']>0,
                  permission=check['permission'],flags=len(prep['adapt']['flags'])<=len(prep['startup']['flags']),
                  motion=check['motion'])
    return dict(result,ages=ages,sections=sections,omit=omit,passed=passed)


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)],
             Path(run.__file__).with_suffix('.cjs'),*[Path(m.__file__) for m in (run,base,replay,model,play)]}
    old = load(model.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    groups,waits,ages = ({k:[] for k in ROLES} for _ in range(3))
    holds,cpu,traces = [],0.,{}
    with ProcessPoolExecutor(4) as pool:
        for g,(records,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            rows = sim.play.read(run.path(g))
            for k in ROLES:
                ages[k].extend(timing(g,[r for r in rows if r['role']==k]))
            for (k,m,h),r in zip(records,rows,strict=True):
                assert r['seed']==m['seed'] and r['role']==k
                traces[k,r['seed']] = r
                if h is None:
                    waits[k].append(m)
                else:
                    m['category'] = prior.category(source.SCHEDULE[g],r['offer'])
                    groups[k].append(m)
                    holds.append(h)
    base.match(groups,traces,ROLES)
    result = grade(groups,waits,holds,ages)
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['passed'],result['cpu'],result['prep'])
    for k,v in result['sections'].items():
        print(k,[(s,a['n'],a['pair'],a['triple'],a['all_active'],a['misses'],a['mae']) for s,a in v.items()])


if __name__=='__main__':
    main()
