"""CL1161. Audit the online sign counts and test both rules against identical controls."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

from . import release_direction as run,drop_switch_score as switch
from .release_direction import ROOT,ROLES,PANELS
from .drop_switch_score import old,grip,prior,sim,audit,base,stats,continuous,earlier

CONTROLS = ('wide','both')


def predict(values):
    v = [x for x in values if x]
    if not v:
        direction = 0.
    else:
        same = sum(x*y>0 for x,y in zip(v,v[1:]))
        repeat = (1+same)/(len(v)+1)
        direction = (2*repeat-1)*mean(map(abs,v))*(1 if v[-1]>0 else -1)
    return dict(wide=0.,both=mean(values) if values else 0.,
                latest=values[-1] if values else 0.,direction=direction)


def verify(slot):
    start = process_time()
    panel,g = divmod(slot,4)
    adapter = SimpleNamespace(path=lambda _:run.path(slot),desk=run.desk,setup=lambda _:run.setup(slot))
    verify_old = continuous.replay.verify
    def replay(*args):
        return verify_old(*args,return_check=earlier.check_return)
    with (patch.multiple(prior,run=adapter,ROLES=ROLES),
          patch.object(continuous.replay,'verify',replay)):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(slot))
    slope = json.loads(run.play.PRIOR.read_text())['slope']
    ref = [r for r in sim.play.read(PANELS[panel].path(g)) if r['role']=='wide']
    by_role = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        assert sum(writes[k][1:])>0
        assert all(history[0][f]==ref[0][f] for f in ('prefix','trace','detections'))
        labels = []
        by_role[k] = []
        for r,t in zip(history,ref,strict=True):
            assert all(r[f]==t[f] for f in ('seed','angle','mode','sign','level','offer','warm'))
            grip.reference.check_view(r,'blade',[])
            shift = predict(labels)[k]/slope
            assert abs(shift-r['release_shift'])<1e-10
            by_role[k].append(dict(seed=r['seed'],incoming=r['lesson']['incoming'],shift=shift,
                                   n=len(labels),departures=switch.departures(r)))
            if r['lesson']['incoming'] is not None:
                labels.append(r['lesson']['incoming'])
    labels,forecasts = [],[]
    for t in ref[:-1]:
        y = t['lesson']['incoming']
        forecasts.append(dict(seed=t['seed'],observed=y,forecast=predict(labels),n=len(labels)))
        if y is not None:
            labels.append(y)
    return records,writes,signals,by_role,forecasts,process_time()-start


def panel_score(panel,batches):
    control = PANELS[panel]
    archive = json.loads((control.ROOT/'results.json').read_text())
    groups,waits,signals = [{**{k:[] for k in ROLES},**{k:archive[t][k] for k in CONTROLS}}
                            for t in ('groups','waits','signals')]
    holds = [r for r in archive['holds'] if r['role'] in CONTROLS]
    traces,updates,shifts,common,cpu = {},[],[],[],0.
    for g,(records,writes,visual,lessons,forecasts,elapsed) in enumerate(batches):
        for k,r,h in records:
            if h is None:
                waits[k].append(r)
            else:
                groups[k].append(r)
                holds.append(dict(h,role=k))
        for k in ROLES:
            signals[k].extend(visual[k])
        for source in (run.path(4*panel+g),control.path(g)):
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(source) if r['role'] in groups})
        updates.append(writes)
        shifts.append(lessons)
        common.extend(forecasts)
        cpu += elapsed
    scores = {k:dict(stats(v,waits[k]),details=old.details(traces,groups,k),phases=switch.phases(v,traces))
              for k,v in groups.items()}
    contrasts = {k:{b:audit.compare(k,b,groups,traces,waits,scores) for b in groups if k!=b} for k in ROLES}
    valid = [r for r in common if r['n'] and r['observed'] is not None]
    mae = {k:mean(abs(r['forecast'][k]-r['observed']) for r in valid) for k in groups}
    return dict(statistics=scores,updates=updates,signals=signals,shifts=shifts,common=common,
                n=len(valid),mae=mae,contrasts=contrasts,groups=groups,waits=waits,holds=holds,cpu=cpu,
                passed={k:all(all(contrasts[k][b]['checks'].values()) for b in CONTROLS) for k in ROLES})


def main():
    start = process_time()
    source = PANELS[1].ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,
             *map(Path,json.loads(source.read_text())['pins']),*[run.path(g) for g in range(8)]}
    with ProcessPoolExecutor(4) as pool:
        it = pool.map(verify,range(8))
        result = {}
        for index,key in enumerate(('consistent','reversed')):
            d = result[key] = panel_score(index,[next(it) for _ in range(4)])
            print(key,d['passed'],d['mae'],flush=True)
    cpu = process_time()-start+sum(d['cpu'] for d in result.values())
    result.update(cpu=cpu,pins={str(p.resolve().relative_to(Path.cwd())):base.score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(cpu)


if __name__=='__main__':
    main()
