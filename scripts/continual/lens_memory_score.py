"""CL1305. Verify end-of-drop clock learning and both motors."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch
from . import lens_memory as run,sliding_switch_score as parent
from .lens_memory import ROOT,ROLES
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
    previous = expected
    for r in rows:
        assert r['framing']==report and r['startup_ms']==expected
        assert not r['detections'][0]['gate']['verified'] and not r['visibility'][0]['valid']
        assert r['release_z']==run.HEIGHTS[g][r['offer']]*.001
        p = original.replay.pitch(r)
        assert (p is None)==(r['observed_pitch'] is None)
        if p is not None:
            assert abs(p-r['observed_pitch'])<1.e-8
        ticks = [[t['obs']['now'],t['encoder'],t['started']] for t in r['trace']]
        for f,d in zip(r['lens_frames'],r['detections'],strict=True):
            assert f[:2]==[d['gate']['stamp'],d['gate']['read']]
            assert f[2]==d['face']
        fit = run.estimate(ticks,r['lens_frames'])
        assert fit==r['lens_fit']
        assert r['delay_ms']==(previous if r['clock_method']=='online' else expected)
        previous = run.update(previous,fit)
    return (*result,process_time()-start)


@contextmanager
def replay_setup(g,rows):
    # The independent motor verifier reissues packets directly. Reconstruct
    # the camera images at their delivery timestamps from the replayed arm.
    with patch.object(run.sensor.audit.drop_start,'SIDE',run.SIDE),run.prior.setup(g):
        inner = run.play.episode
        previous = None
        @contextmanager
        def episode(engine,g,item,last,learner):
            nonlocal previous
            (key,_,angle,j),_,_,_ = item
            r = rows[j]
            def send(header,sample):
                if sample is not None and 'delay' in sample:
                    sample = dict(sample,delay=initial['delay_ms']*.001)
                return engine(header,sample)
            with (run.sensor.view.mount(angle,run.DESIGN[g]),
                  inner(send,g,item,last,learner) as (initial,act,worlds)):
                initial['startup_ms'] = initial['delay_ms']
                if previous is None:
                    previous = initial['startup_ms']
                if r['clock_method']=='online':
                    initial['delay_ms'] = previous
                assert all(r[k]==v for k,v in initial.items()), (g,j,[(k,str(r[k])[:110],str(v)[:110]) for k,v in initial.items() if r[k]!=v])
                yield initial,act,worlds
                world, = worlds
                rig,device = run.play.sim.motor.prior.rig_for(key['mode'],key['flex'])
                assert device.age==run.SIDE[g][int(1<=j<5)]*.001
                stream = run.sensor.view.camera.Stream(rig,device,False,key['seed'])
                for stamp,_,face,lens in r['lens_frames']:
                    im = stream.image(stamp,world.sample)
                    stream.index += 1
                    assert run.sensor.read(im)==(face,lens), (g,j,stamp,run.sensor.read(im),face,lens)
                previous = run.update(previous,r['lens_fit'])
        with patch.multiple(run.play,episode=episode,ROOT=run.ROOT/rows[0]['clock_method'],ROLES=ROLES):
            yield


def verify(slot):
    g = slot%4
    path = run.path(slot)
    rows = sim.play.read(path)
    with (patch.multiple(run,path=lambda _:path,setup=lambda i:replay_setup(i,rows)),
          patch.multiple(parent,run=run,ROLES=ROLES),patch.object(original,'verify',verify_frames)):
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
            age = run.SIDE[g][int(1<=j<5)]
            history.delay = r['delay_ms']*.001
            out = replay.compare(r,history.drop(replay.convert(r)))
            rows.append(dict(g=g,j=j,seed=seed,age=age,fit=r['lens_fit'],ms=r['delay_ms'],
                             startup=r['startup_ms'],comparison=out))
    def summarize(idx):
        use = [r for r in rows if r['j'] in idx]
        return dict(n=len(use),fits=sum(bool(r['fit']) for r in use),
                    fixed=mean(abs(40-r['age']) for r in use),
                    **{k:mean(abs(r[k]-r['age']) for r in use) for k in ('startup','ms')})
    return dict(rows=rows,stats={k:summarize(idx) for k,idx in
                dict(first=[0],shift=[1,5],stable=[2,3,4,6,7],all=range(8)).items()},
                replay=replay.summarize([r['comparison'] for r in rows]))


def main():
    earlier = report.earlier
    src = ROOT.parent/'cl1304_bracket_play/results.json'
    files = {Path(__file__),Path(run.__file__),src,ROOT/'PROTOCOL.md',*map(Path,json.loads(src.read_text())['pins']),
             *[run.path(g) for g in range(8)]}
    with ProcessPoolExecutor(4) as pool:
        items = list(pool.map(verify,range(8)))
        groups,waits,holds,d,cpu = earlier.panel.panel.collect(items[:4],ROLES)
        other,waiting,h,info,cost = earlier.panel.panel.collect(items[4:],ROLES)
    start = process_time()
    groups['carried'] = [dict(r,role='carried') for r in other['online']]
    waits['carried'] = waiting['online']
    d['control'] = info
    holds.extend(dict(r,role='carried') for r in h)
    cpu += cost
    traces = {}
    for slot in range(8):
        name = 'online' if slot<4 else 'carried'
        for r in sim.play.read(run.path(slot)):
            assert r['clock_method']==run.METHODS[slot//4]
            traces[name,r['seed']] = r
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
