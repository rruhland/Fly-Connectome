"""CL1304. Check the prep measurements, opening timing and all motor receipts."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch
from . import bracket_play as run,sliding_switch_score as parent
from .bracket_play import ROOT,ROLES
from .sliding_switch_score import original,report,sim,base


def verify_frames(g):
    start = process_time()
    with (patch.object(original.panel,'forecast',original.height.forecast),
          patch.object(run.camera_carry.start,'infer',run.player.panel.extended.infer)):
        result = original.prior.replay(g,run,ROLES,original.span.check)
    rows = sim.play.read(run.path(g))
    a = rows[0]
    report = a['framing']
    assert abs(report['applied']-(report['guide']['degrees'] or 0.))<=.55
    clock = run.changing_clock.clock
    expected = clock.prior.infer(clock.coordinates([t['encoder'] for t in a['warm']]),a['calibration'])
    for r in rows:
        assert r['framing']==report and r['startup_ms']==expected
        assert not r['detections'][0]['gate']['verified'] and not r['visibility'][0]['valid']
        assert r['release_z']==run.HEIGHTS[g][r['offer']]*.001
        p = original.replay.pitch(r)
        assert (p is None)==(r['observed_pitch'] is None)
        if p is not None:
            assert abs(p-r['observed_pitch'])<1.e-8
        choice = run.calibrate([t['encoder'] for t in r['prefix']['prep']],r['prep_frames'],expected)
        assert choice==r['bracket'] and r['delay_ms']==choice['ms']
    return (*result,process_time()-start)


def verify(g):
    with (patch.multiple(parent,run=run,ROLES=ROLES),patch.object(original,'verify',verify_frames)):
        return parent.verify(g)


def first(traces,g):
    for j in range(8):
        seed = run.FIRST+g*9+j
        a,b = [traces[k,seed] for k in ('online','carried')]
        assert a['prefix']==b['prefix']
        for i,(t,u) in enumerate(zip(a['trace'],b['trace'],strict=True)):
            assert t['obs']==u['obs'] and t['encoder']==u['encoder']
            if t['issued']!=u['issued']:
                assert a['delay_ms']!=b['delay_ms']
                return dict(seed=seed,i=i,ms=[a['delay_ms'],b['delay_ms']])


def timing(traces):
    rows = []
    replay = run.sensor.audit.replay
    for g in range(4):
        history = replay.core.Replay()
        for j in range(8):
            seed = run.FIRST+9*g+j
            r = traces['online',seed]
            old = traces['carried',seed]
            assert r['startup_ms']==old['delay_ms']
            assert all(r[f]==old[f] for f in ('seed','angle','mode','offer','level','sign','warm','release_z'))
            age = run.sensor.audit.drop_start.SIDE[g][int(1<=j<5)]
            history.delay = r['delay_ms']*.001
            out = replay.compare(r,history.drop(replay.convert(r)))
            rows.append(dict(g=g,j=j,seed=seed,age=age,used=r['bracket']['used'],ms=r['delay_ms'],
                             startup=r['startup_ms'],comparison=out))
    def summarize(idx):
        use = [r for r in rows if r['j'] in idx]
        return dict(n=len(use),used=sum(r['used'] for r in use),
                    fixed=mean(abs(40-r['age']) for r in use),
                    **{k:mean(abs(r[k]-r['age']) for r in use) for k in ('startup','ms')})
    return dict(rows=rows,stats={k:summarize(idx) for k,idx in
                dict(first=[0],shift=[1,5],stable=[2,3,4,6,7],all=range(8)).items()},
                replay=replay.summarize([r['comparison'] for r in rows]))


def main():
    earlier = report.earlier
    src,train = run.prior.ROOT/'results.json',run.sensor.ROOT/'results.json'
    old = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),src,train,ROOT/'PROTOCOL.md',Path(parent.__file__),
             *map(Path,old['pins']),*map(Path,json.loads(train.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = earlier.panel.panel.collect(pool.map(verify,range(4)),ROLES)
    start = process_time()
    traces = {('online',r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    groups['carried'] = [dict(r,role='carried') for r in old['groups']['online']]
    waits['carried'] = old['waits']['online']
    traces.update({('carried',r['seed']):r for g in range(4)
                   for r in sim.play.read(run.prior.path(g)) if r['role']=='online'})
    d['first'] = [first(traces,g) for g in range(4)]
    d['timing'] = timing(traces)
    print(d['timing']['stats'],d['timing']['replay'])
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        s['tracking'] = [report.inspect(traces[name,r['seed']],'clean') for r in rows]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        print(name,s['all'],s['sustained'],flush=True)
    d['motion'] = earlier.study.prior.audit.matched.contrast('online','carried',groups,traces,waits)
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    main()
