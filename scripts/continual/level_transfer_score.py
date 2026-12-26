"""CL1152. Rebuild motor histories and measure gains from the first and later actions."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import level_transfer as run,roll_grip_score as grip,clear_desk_score as prior
from .level_transfer import ROOT,ROLES
from .clear_desk_score import sim,matched,base,stats,pilot


def verify(g):
    start = process_time()
    with patch.multiple(prior,run=run,ROLES=ROLES):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='blade']
    first = next(r for r in rows if r['role']=='startup')
    assert first['warm']==ref[0]['warm'] and first['prefix']==ref[0]['prefix']
    assert first['leveling']==ref[0]['leveling']
    delta = next((i for i,(a,b) in enumerate(zip(first['trace'],ref[0]['trace']))
                  if a['issued']!=b['issued']),None)
    activation = next((i for i,t in enumerate(first['trace']) if t['started']),None)
    audit = dict(activation=activation,first_difference=delta,
                 same_first_command=delta is None or (activation is not None and delta>activation))
    memory = {}
    target = grip.expected(g)
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        memory[k] = []
        for j,(r,t) in enumerate(zip(history,ref,strict=True)):
            assert all(r[x]==t[x] for x in ('seed','offer','level','angle','mode','sign'))
            x = grip.reference.check_view(r,'blade',[])
            memory[k].append(dict(x,expected=target[j],error=abs(target[j]-x['angle'])))
    return records,writes,signals,memory,audit,process_time()-start


def main():
    start = process_time()
    source = run.prior.ROOT/'results.json'
    reference = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,*map(Path,reference['pins']),
             *[run.path(g) for g in range(4)]}
    groups,waits,signals = [dict(blade=reference[t]['blade'],startup=[],generic=[])
                            for t in ('groups','waits','signals')]
    holds = [r for r in reference['holds'] if r['role']=='blade']
    traces,updates,angles,first,cpu = {},[],[],[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,visual,views,audit,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            for k in ROLES:
                signals[k].extend(visual[k])
            for data in (run,run.prior):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(data.path(g)) if r['role'] in groups})
            updates.append(dict(writes,blade=reference['updates'][g]['blade']))
            angles.append(dict(views,blade=reference['angles'][g]['blade']))
            first.append(audit)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),periods=grip.periods(v,[e for g in angles for e in g[k]]))
              for k,v in groups.items()}
    assert scores['blade']==reference['statistics']['blade']
    visibility = {k:pilot.summarize(v) for k,v in signals.items()}
    contrasts = {k:matched.contrast('blade',k,groups,traces,waits) for k in ROLES}
    for k,c in contrasts.items():
        def later(role,g):
            return sum(sum(r['active']) for r in groups[role] if r['group']==g and r['offer']>0)
        v = [later('blade',g)-later(k,g) for g in range(4)]
        c['later_delta'] = v
        m = c['motion']
        changes = c['changes']
        c['checks'] = dict(later=sum(v)>max(v),pairs=changes['pair']['net']>=0,
                           retained=not changes['second']['losses'],starts=not c['new_misses'],
                           quiet=set(scores['blade']['sustained'])<=set(scores[k]['sustained']),
                           smooth=all(m['blade'][f]<=1.1*m[k][f] for f in ('jerk','fast')))
    d = dict(statistics=scores,updates=updates,signals=signals,visibility=visibility,
             contrasts=contrasts,angles=angles,first=first,
             passed=all(r['same_first_command'] for r in first) and all(all(c['checks'].values()) for c in contrasts.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
