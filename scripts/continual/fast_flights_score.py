"""CL1165. Independently reconstruct the risk estimate and verify every action."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

from . import fast_flights as run,short_margin_score as panel,short_energy
from .fast_flights import ROOT,ROLES
from .short_margin_score import prior,sim,audit,base,coverage,earlier,continuous,control,grip


def estimate(role,v):
    if role=='mean':
        return mean(v)
    if role=='fixed':
        v = run.donor.archive()
    ordered = sorted(list(v)*2)
    return mean(ordered[:len(v)])


def verify(g):
    start = process_time()
    inspect = prior.baseline.audit
    def check(history,group,role):
        name = history[0]['role']
        def predict(values,method):
            return estimate(name,values) if method=='shared' else original(values,method)
        original = prior.baseline.replay_prior
        with patch.object(prior.baseline,'replay_prior',predict):
            return inspect(history,group,role)
    verify_old = continuous.replay.verify
    def replay(*args):
        return verify_old(*args,return_check=earlier.check_return)
    with (patch.multiple(prior,run=run,ROLES=ROLES),
          patch.object(prior.baseline,'audit',check),
          patch.object(continuous.replay,'verify',replay)):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    ref = [t for t in sim.play.read(run.prior.path(g)) if t['role']=='wide']
    checks = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        if k!='fixed':
            assert all(history[0][f]==ref[0][f] for f in ('prefix','trace','detections'))
        checks[k] = []
        for r,s in zip(history,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','angle','sign','level','mode','warm'))
            grip.reference.check_view(r,'blade',[])
            assert r['release_shift']==0.
            checks[k].append(dict(seed=r['seed'],departures=control.departures(r)))
    return records,writes,signals,checks,process_time()-start


def diagnose(t):
    r = short_energy.evaluate(t)
    first = next((x for x in t['trace'] if x['opening']),None)
    r.update(offer=t['offer'],prior=t['optical_prior'],lesson=run.donor.lesson(t['trace']))
    if first and len(t['contacts'])>1:
        r.update(error_ms=1000*(first['opening']['time']-.5-t['contacts'][1]['time']))
    return r


def main():
    start = process_time()
    source = run.prior.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,Path(short_energy.__file__),
             *map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    raw = subprocess.check_output(['git','show',coverage.lens.DESK])
    assert sha256(raw).hexdigest()==archive['digest']
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.collect(pool.map(verify,range(4)),ROLES)
    for k in run.prior.ROLES:
        groups[k],waits[k] = archive['groups'][k],archive['waits'][k]
    holds.extend(archive['holds'])
    traces = {(r['role'],r['seed']):r for module in (run,run.prior) for g in range(4)
              for r in sim.play.read(module.path(g))}
    scores = panel.summarize(coverage.physical(raw),groups,waits,traces)
    diagnostics = {k:[diagnose(traces[k,r['seed']]) for r in v] for k,v in groups.items()}
    contrasts = {k:{b:audit.compare(k,b,groups,traces,waits,scores) for b in groups if b!=k}
                 for k in ROLES}
    passed = {k:all(all(contrasts[k][b]['checks'].values()) for b in ('wide','fixed') if b!=k)
              for k in ROLES}
    d.update(statistics=scores,contrasts=contrasts,passed=passed,diagnostics=diagnostics)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
