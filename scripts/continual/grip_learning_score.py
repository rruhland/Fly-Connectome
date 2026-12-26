"""CL1169. Independent checks of the two memories and the fixed desk subset."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

from . import grip_learning as run,mount_reserve_score as reserve,desk_neighbors as desk
from .grip_learning import ROOT,ROLES
from .mount_reserve_score import prior,sim,base,coverage,control,continuous,old,panel,audit,grip


def verify(g):
    start = process_time()
    verify_old = continuous.replay.verify
    def replay(*args):
        return verify_old(*args,return_check=old.check_return)
    def forecast(history,r,model):
        return continuous.base.forecast(history,dict(r,role='anchor' if r['role']=='anchor' else 'nearest'),model)
    with (patch.multiple(prior,run=run,ROLES=ROLES),patch.object(old,'reference',reserve.reference),
          patch.object(continuous,'forecast',forecast),patch.object(continuous.replay,'verify',replay)):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='grip']
    checks = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        assert bool(sum(writes[k][1:]))==(k=='anchor')
        assert history[0]['prefix']==ref[0]['prefix']
        if k=='anchor':
            assert all(history[0][f]==ref[0][f] for f in ('trace','detections'))
        checks[k] = []
        for r,s in zip(history,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','level','sign','mode','offer','warm','angle'))
            grip.reference.check_view(r,'blade',[])
            assert r['release_shift']==0.
            if k=='anchor':
                assert r['cue']['method']!='flight'
            checks[k].append(dict(seed=r['seed'],departures=control.departures(r)))
    return records,writes,signals,checks,process_time()-start


def main():
    start = process_time()
    source = run.prior.ROOT/'results.json'
    match = desk.ROOT/'cl1168_desk_neighbors/results.json'
    archive = json.loads(source.read_text())
    neighbors = json.loads(match.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,match,Path(desk.__file__),
             *map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    raw = subprocess.check_output(['git','show',coverage.lens.DESK])
    assert sha256(raw).hexdigest()==neighbors['digest']
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.collect(pool.map(verify,range(4)),ROLES)
    for k in ('wide','grip'):
        groups[k],waits[k] = archive['groups'][k],archive['waits'][k]
    holds.extend(r for r in archive['holds'] if r['role'] in ('wide','grip'))
    traces = {(r['role'],r['seed']):r for module in (run,run.prior,run.prior.panel) for g in range(4)
              for r in sim.play.read(module.path(g)) if r['role'] in groups
              and (module is not run.prior.panel or r['role']=='wide')}
    scores = panel.summarize(coverage.physical(raw),groups,waits,traces)
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        scores[k]['setup'] = reserve.setup_details(rows)
        scores[k]['flight_cues'] = sum(r['cue']['method']=='flight' for r in rows)
        scores[k]['desk'] = {n:desk.grade(v,set(neighbors[n]['seeds'])) for n in ('standard','strict')}
    contrasts = {b:audit.compare('grip',b,groups,traces,waits,scores) for b in groups if b!='grip'}
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    d.update(statistics=scores,contrasts=contrasts,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
