"""CL1167. Verify preparation, retained joint range and all optical updates."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

from . import mount_reserve as run,short_margin_score as panel
from .mount_reserve import ROOT,ROLES
from .short_margin_score import prior,sim,audit,base,coverage,earlier,continuous,control,grip
from .pose_budget_score import STEP,old


def reference(estimate,shift,previous):
    options = [i for i in range(-26,27) if all(abs(i*STEP-v)<=45*STEP for v in previous[1:4])]
    assert set(range(-11,12)).issubset(options)
    value = min(options,key=lambda i:(abs(estimate+shift+3*i*STEP),-i))
    return [0.,value*STEP,value*STEP,value*STEP,0.]


def verify(g):
    start = process_time()
    verify_old = continuous.replay.verify
    def replay(*args):
        return verify_old(*args,return_check=old.check_return)
    with (patch.multiple(prior,run=run,ROLES=ROLES),patch.object(old,'reference',reference),
          patch.object(continuous.replay,'verify',replay)):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.panel.path(g)) if r['role']=='wide']
    slope = json.loads(run.play.PRIOR.read_text())['slope']
    checks = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        assert all(history[0][f]==ref[0][f] for f in ('prefix','trace','detections'))
        last = 0.
        checks[k] = []
        for r,s in zip(history,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','level','angle','mode','sign','warm'))
            grip.reference.check_view(r,'blade',[])
            assert abs(r['release_shift']-(last/slope if k=='last' else 0.))<1e-10
            if r['lesson']['incoming'] is not None:
                last = r['lesson']['incoming']
            reserve = 34-round(max(map(abs,r['prefix']['origin']))/STEP)
            assert reserve>=8
            checks[k].append(dict(seed=r['seed'],departures=control.departures(r),reserve=reserve))
    return records,writes,signals,checks,process_time()-start


def setup_details(rows):
    early = [r['contacts'][0] for r in rows if r['contacts']]
    return dict(panel.subset(rows),extra=sum(max(map(abs,r['prefix']['origin']))>18*STEP for r in rows),
                drift=mean(1000*abs(t['outgoing'][1]) for t in early) if early else None)


def main():
    start = process_time()
    source = run.panel.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,Path(run.__file__).with_suffix('.cjs'),
             *map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    raw = subprocess.check_output(['git','show',coverage.lens.DESK])
    assert sha256(raw).hexdigest()==archive['digest']
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.collect(pool.map(verify,range(4)),ROLES)
    groups['wide'],waits['wide'] = archive['groups']['wide'],archive['waits']['wide']
    holds.extend(r for r in archive['holds'] if r['role']=='wide')
    traces = {(r['role'],r['seed']):r for module in (run,run.panel) for g in range(4)
              for r in sim.play.read(module.path(g)) if r['role'] in groups}
    scores = panel.summarize(coverage.physical(raw),groups,waits,traces)
    summaries = {}
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        summaries[k] = dict(all=setup_details(rows),by=[setup_details(rows[i:i+8]) for i in range(0,32,8)])
    contrasts = {k:{b:audit.compare(k,b,groups,traces,waits,scores) for b in groups if b!=k} for k in ROLES}
    passed = {k:all(contrasts[k]['wide']['checks'].values()) for k in ROLES}
    d.update(statistics=scores,contrasts=contrasts,passed=passed,summaries=summaries)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
