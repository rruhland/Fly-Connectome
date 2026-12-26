"""Evaluate paired openings, including releases with no response or no second impact."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time
from unittest.mock import patch

from . import short_margin as run,drop_switch_score as control,desk_coverage as coverage,margin_gap
from .short_margin import ROOT,ROLES
from .drop_switch_score import earlier,prior,continuous,sim,audit,stats,base,grip


def verify(g):
    start = process_time()
    verify_old = continuous.replay.verify
    def replay(*args):
        return verify_old(*args,return_check=earlier.check_return)
    with (patch.multiple(prior,run=run,ROLES=ROLES),
          patch.object(continuous.replay,'verify',replay)):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    first = rows[0]
    checks = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        assert bool(sum(writes[k][1:]))==(k!='startup')
        assert history[0]['prefix']==first['prefix']
        checks[k] = []
        for r in history:
            grip.reference.check_view(r,'blade',[])
            assert r['release_shift']==0.
            checks[k].append(dict(seed=r['seed'],departures=control.departures(r)))
    return records,writes,signals,checks,process_time()-start


def subset(rows):
    hits = [r['contacts'][1] for r in rows if len(r['contacts'])>=2]
    def active(t):
        return t['speed']>.05 and t['rise']>=.045
    return dict(n=len(rows),starts=sum(any(t['started'] for t in r['trace']) for r in rows),
                contacts=len(hits),positive=sum(t['speed']>.05 for t in hits),
                rise=median(1000*t['rise'] for t in hits) if hits else None,
                speed=median(1000*t['speed'] for t in hits) if hits else None,
                second=sum(map(active,hits)),pair=sum(len(r['contacts'])>2 and
                all(map(active,r['contacts'][1:3])) for r in rows),
                powered=sum(sum(map(active,r['contacts'])) for r in rows))


def details(real,rows):
    observations = coverage.examine(real,rows)
    readings = [margin_gap.inspect(r) for r in rows]
    margins = {k:margin_gap.grade(readings,k) for k in ('contact','optical')}
    levels = {str(k):subset([r for r in rows if r['level']==k]) for k in run.LEVEL}
    periods = {str(i):subset([r for r in rows if r['offer']%2==i]) for i in (0,1)}
    return dict(observations=observations,readings=readings,margins=margins,levels=levels,
                periods=periods,all=subset(rows))


def summarize(real,groups,waits,traces):
    scores = {}
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        scores[k] = dict(stats(v,waits[k]),details=details(real,rows))
        a,b = scores[k]['all'],scores[k]['details']['all']
        assert (a['second'],a['pair'],a['all_active'])==(b['second'],b['pair'],b['powered'])
    return scores


def collect(items,roles):
    groups,waits,signals = [{k:[] for k in roles} for _ in range(3)]
    holds,updates,departures,cpu = [],[],[],0.
    for g,(records,writes,visual,checks,elapsed) in enumerate(items):
        for k,r,h in records:
            if h is None:
                waits[k].append(r)
            else:
                groups[k].append(r)
                holds.append(dict(h,role=k))
        for k in roles:
            signals[k].extend(visual[k])
        updates.append(writes)
        departures.append(checks)
        cpu += elapsed
        print('Verified',g,flush=True)
    return groups,waits,holds,dict(signals=signals,updates=updates,departures=departures),cpu


def main():
    start = process_time()
    source = run.template.ROOT/'results.json'
    previous = margin_gap.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,previous,
             Path(coverage.__file__),*[run.path(g) for g in range(4)],
             *map(Path,json.loads(previous.read_text())['pins'])}
    raw = subprocess.check_output(['git','show',coverage.lens.DESK])
    real = coverage.physical(raw)
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    scores = summarize(real,groups,waits,traces)
    contrast = audit.compare('wide','startup',groups,traces,waits,scores)
    d.update(statistics=scores,contrast=contrast,passed=all(contrast['checks'].values()),
             source=coverage.lens.DESK,digest=sha256(raw).hexdigest(),camera=coverage.camera(real))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'],s['details']['margins'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
