"""CL966. Reconstruct stationary support views without issuing new commands."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import arc_drift as pilot, local_contrast as observer
from .drift_ready import job, sim, policy, trial
from .body_recheck import score

ROOT = Path('artifacts/cl966_visible_ready')
CUTS = (0,-100,-200)


def inspect(locks,cut):
    available = [p for p in locks if p['now']<=cut/1000]
    valid = [p for p in available if all(p['good'])]
    return dict(n=len(available),valid=len(valid),both=bool(available and all(available[-1]['good'])),
                last=available[-1] if available else None)


def prefix(r,g,engine,model):
    onset = next((t['i'] for t in r['trace'] if t['started']),None)
    last = 9 if onset is None else onset
    shadow = observer.Shadow('original')
    frames = []
    with job.run.panel.study.ready.prepared(r['angle'],r['level'],r['prefix']):
        rig,sensor = sim.motor.prior.rig_for(r['mode'],r['flex'])
        world = sim.play.desk.World(rig,r['seed'],'drop')
        images = sim.play.Images(rig,sensor,r['seed'],model)
        act = policy(engine,g)
        key = {k:r[k] for k in ('sign','swap','seed','flex','mode')}
        assert job.run.panel.study.start(act,key,r['estimate'])==r['prefix']
        for t in r['trace']:
            i = t['i']
            for row,wrist in images.read(i/30,world.sample):
                gate = shadow.observe(row,wrist,i/30)
                frames.append(dict(gate=gate,ball=row['ball'],face=row['face'],wrist=wrist))
            if i==last:
                break
            assert not t['started']
            out = act(None,t['obs'])
            assert out['issued']==t['issued']
            world.advance(i,out['steps'])
    assert json.loads(json.dumps(frames))==[d for d in r['detections'] if d['gate']['read']<=last/30]
    assert shadow.first==(onset/30 if onset is not None else None)
    return dict(seed=r['seed'],role=r['role'],wait=r['level'] is None,gate=shadow.first,
                readings={str(c):inspect(shadow.locks,c) for c in CUTS},
                locks=shadow.locks,shifts=[p['shifts'] for p in shadow.candidates])


def task(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    with (job.room.view(g),job.pair.host.delivery(cost),patch.object(job,'STATE',trial.prior.STATE),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine):
        for root,role in [(pilot.ROOT,'broad'),(pilot.study.ROOT,'reset')]:
            for r in sim.play.read(root/f'part-{g}.json.gz'):
                if r['role']==role:
                    rows.append(prefix(r,g,engine,model))
    return rows,process_time()-start


def grade(rows,k,c):
    active = [r for r in rows if r['role']==k and not r['wait']]
    missed = {r['seed'] for r in active if r['gate'] is None}
    warning = {r['seed'] for r in active if not r['readings'][str(c)]['both']}
    return dict(missing=sorted(missed),warned=sorted(warning&missed),false=sorted(warning-missed),
                missed=sorted(missed-warning),
                prior_good=[r['seed'] for r in active if r['seed'] in warning and r['readings'][str(c)]['valid']])


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        data,costs = zip(*pool.map(task,range(4)))
    rows = sum(data,[])
    assert len(rows)==56 and not any(r['gate'] for r in rows if r['wait'])
    stats = {k:{str(c):grade(rows,k,c) for c in CUTS} for k in ('broad','reset')}
    files = {ROOT/'PROTOCOL.md',job.pair.host.CAL,trial.prior.STATE,
             *[p/f'part-{g}.json.gz' for p in (pilot.ROOT,pilot.study.ROOT) for g in range(4)],
             *[Path(v.__file__) for v in (pilot.study,observer,observer.separation,observer.identity_gap,
                                          job,job.room,trial)],Path(__file__)}
    pins = {str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files}
    out = dict(rows=rows,stats=stats,cpu=sum(costs)+process_time()-start,pins=pins)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(stats,out['cpu'])


if __name__=='__main__':
    main()
