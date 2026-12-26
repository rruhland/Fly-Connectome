"""Verify CL1293 and compare reference-camera coverage with CL1272."""
from concurrent.futures import ProcessPoolExecutor
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import sliding_drop as run, elbow_play_score as parent, desk_coverage as coverage
from .elbow_play_score import cycle,original,prior,linear,paired,sim,base,blend
from . import track_loss_score as report


def verify(g):
    start = process_time()
    with (patch.object(cycle.replay.score.audit,'PLANT',parent.ACTUATOR),
          patch.multiple(original,run=run,ROLES=run.ROLES),patch.object(prior,'audit',parent.parent.audit),
          patch.object(prior.quiet.audit,'blade',base.geometry),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    for k in run.ROLES:
        rows = [r for r in raw if r['role']==k]
        parent.mechanical(rows,run.play.job.run.alternate(g))
        parent.parent.audit(rows,g,'shared')
        blend.check([dict(r,role='fresh') for r in rows])
        assert not any(t['started'] for t in rows[-1]['trace'])
        for j,r in enumerate(rows):
            assert r['seed']==run.FIRST+g*9+j and r['level']==run.level(g,j)
    return (*result[:-1],process_time()-start)


def size(row):
    start = next((t['obs']['now'] for t in row['trace'] if t['started']),None)
    eye = run.physics.Vision()
    ratios = []
    for d in row['detections']:
        now = d['gate']['read']
        w = d['wrist']
        hand = w['ball'] if w and now-w['stamp']<=.068 else None
        eye.observe(dict(stamp=d['gate']['stamp'],ball=d['ball'],face=d['face']),hand)
        if start is not None and start<=now<=start+.15+1.e-9:
            ratios.append(float(d['ball'][2]/eye.lock[2]) if d['ball'] else None)
    valid = [v for v in ratios if v is not None]
    return dict(seed=row['seed'],active=start is not None,ratios=ratios,missing=len(ratios)-len(valid),
                enlarged=sum(v>=1.45 for v in valid),legacy=sum(not .65<v<1.45 for v in valid),
                current=sum(not .50<v<1.85 for v in valid))


def finish():
    dest = run.ROOT/'results.json'
    d = json.loads(dest.read_text())
    raw = subprocess.check_output(['git','show',coverage.lens.DESK])
    real = coverage.physical(raw)
    d.update(source=coverage.lens.DESK,desk_hash=sha256(raw).hexdigest(),coverage={},size={})
    for name in (*run.ROLES,'previous'):
        src,role = (run.previous,'online') if name=='previous' else (run,name)
        rows = [r for g in range(4) for r in sim.play.read(src.path(g))
                if r['role']==role and r['level'] is not None]
        d['coverage'][name] = coverage.examine(real,rows)
        d['size'][name] = [size(r) for r in rows]
        print(name,d['coverage'][name]['standard']['coverage'])
    dest.write_text(json.dumps(d,allow_nan=False)+'\n')


def main():
    src = run.previous.ROOT/'results.json'
    files = {Path(__file__),Path(coverage.__file__),Path(coverage.lens.__file__),
             src,*map(Path,json.loads(src.read_text())['pins'])}
    # The older minimum-lift diagnostic estimates the paddle normal from the
    # net ball impulse. That identity fails with sliding. Use observed hits.
    earlier = report.earlier
    files.update({Path(run.__file__),Path(parent.__file__),Path(report.__file__),
                  run.ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)]})
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = earlier.panel.panel.collect(pool.map(verify,range(4)),run.ROLES)
    start = process_time()
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        s['tracking'] = [report.inspect(traces[name,r['seed']],'clean') for r in groups[name]]
        s['release'] = {label:base.count([r for r in groups[name] if r['offer'] in js]) for label,js in
                        dict(first=[0],changed=[2,3,4],back=[6,7],later=list(range(1,8))).items()}
    d['motion'] = earlier.study.prior.audit.matched.contrast('online','startup',groups,traces,waits)
    earlier.base.save(run.ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    finish()


if __name__=='__main__':
    main()
