"""CL1082. Reissue calibrated players, check optical feedback and measure desk overlap."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from statistics import mean
import json
import subprocess

from . import desk_coverage as coverage,short_desk as run,correlated_writes_score as common
from .short_desk import ROOT,ROLES
from .unbroken_response_score import earlier,sim,base,full
from .correlated_writes_score import check


def forecast(history,r,model):
    if r['role']=='shadow':
        return earlier.control.forecast(history,r,model)
    return base.forecast(history,dict(r,role='nearest'),model)


def verify(g):
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES,forecast=forecast):
        records,writes,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    initial = earlier.startup(rows)
    a,b = [r for r in rows if not r['offer']]
    assert all(a[k]==b[k] for k in ('warm','idle','x','prefix','trace','detections','contacts','lesson'))
    return records,writes,initial,process_time()-start


def report(groups,views):
    drift,tilt = {},{}
    by_level = {}
    for k,v in groups.items():
        by_level[k] = [full.summary([r for r in v if r['level']==level]) for level in (.45,.53,.61,.69)]
    common_seeds = [r['seed'] for r in groups['local'] if r['offer'] and
                    all(views[k]['standard']['episodes'][r['seed']] for k in ROLES)]
    for k,v in groups.items():
        pairs = views[k]['standard']['episodes']
        drift[k] = mean(abs(pairs[s]['drift_r']) for s in common_seeds)
        tilt[k] = mean(abs(r['recovery']['blade']['tilt']) for r in v if r['offer'])
    return dict(by_level=by_level,common_seeds=common_seeds,drift=drift,tilt=tilt)


def main():
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(run.__file__),Path(coverage.__file__),
             Path(earlier.control.__file__),*[run.path(g) for g in range(4)]}
    for p in (run.scene.ROOT,coverage.ROOT):
        files.add(p/'results.json')
        files.update(map(Path,json.loads((p/'results.json').read_text())['pins']))
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    traces,holds,updates,starts,cpu = {},[],[],[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,counts,initial,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            starts.append(initial)
            updates.append(counts)
            for k,m,h in records:
                (groups if h is not None else waits)[k].append(m)
                if h is not None:
                    holds.append(h)
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(run.path(g))})
            print('Replayed',g,flush=True)
    base.match(groups,traces,ROLES)
    d = base.contrast(groups,waits,holds,ROLES)
    raw = subprocess.check_output(['git','show',coverage.lens.DESK])
    assert coverage.sha256(raw).hexdigest()==json.loads((coverage.ROOT/'results.json').read_text())['desk_hash']
    desk = coverage.physical(raw)
    views = {k:coverage.examine(desk,[traces[k,r['seed']] for r in groups[k]]) for k in ROLES}
    scores = {k:common.cross.describe(v) for k,v in groups.items()}
    d.update(report(groups,views),updates=updates,starts=starts,views=views,all=scores)
    a,b = ROLES
    motion = d['motion'][b]['measured']
    changes = d['parts']['later']['changes'][b]
    d['screen'] = dict(drift=d['drift'][a]<d['drift'][b],tilt=d['tilt'][a]<d['tilt'][b],
                       movement=all(motion[a][k]<=1.1*motion[b][k] for k in ('fast','jerk')),
                       permission=d['checks'][b]['permission'],
                       play=all(changes[k]['net']>=0 for k in ('active','pair')))
    d['passed'] = all(d['screen'].values())
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-begin)
    for k,v in views.items():
        print(k,v['standard']['coverage'],v['standard']['simulated'],scores[k]['pair'],scores[k]['all_active'])
    print(d['screen'],d['drift'],d['tilt'],d['cpu'])


if __name__=='__main__':
    main()
