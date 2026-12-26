"""CL1142. Compare transfer and continued learning with matched capture."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

from . import clear_desk as run, desk_visibility_score as pilot
from .clear_desk import ROOT,ROLES,old
from .exit_memory_score import baseline,sim,matched,base,stats,inspect
from .changed_ball_score import continuous,quiet,flight,parent


def verify(g):
    start = process_time()
    adapter = SimpleNamespace(path=run.path,source=run.desk.source,setup=lambda:run.setup(g))
    blade = quiet.audit.blade
    def capture(world):
        return dict(blade(world),windows=quiet.windows(world))
    with (patch.multiple(continuous,run=adapter,ROLES=ROLES),
          patch.object(flight,'inputs',parent.inputs),patch.object(quiet.audit,'blade',capture)):
        records,writes,_ = continuous.verify(g)
    rows = sim.play.read(run.path(g))
    reference = rows[:9]
    signals,receipts = {},{}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        signals[k] = []
        with patch.object(old.old.old,'restore',old.pooled):
            receipts[k] = baseline.audit(history,g,'shared')
        for sample,ref in zip(history,reference,strict=True):
            assert all(sample[f]==ref[f] for f in ('seed','offer','warm','level','angle','mode','sign'))
            inspect([sample],'first',[sample])
            signals[k].append(pilot.diagnostic(sample))
    for k,r,h in records:
        if h is None:
            assert not (r['allowed'] or r['wrote'])
        j = 8 if h is None else r['offer']
        phase = 'original' if j==0 else 'changed' if j<=4 else 'return' if j<=7 else 'held'
        r.update(role=k,receipt=receipts[k][r['seed']],event=phase,category=phase)
    return records,writes,signals,process_time()-start


def check(k,c,s):
    motion = c['motion']
    changes = c['changes']
    metrics = ('second','active') if k=='texture' else ('pair','active')
    field = 'net' if k=='generic' else 'drop_best_group'
    return dict(starts=s['carry']['all']['misses']<s[k]['all']['misses'] if k=='texture' else not c['new_misses'],
                gain=all(changes[f][field]>0 for f in metrics),
                retained=not changes['second']['losses'],
                ready=set(s['carry']['sustained'])<=set(s[k]['sustained']),
                smooth=all(motion['carry'][f]<=1.1*motion[k][f] for f in ('fast','jerk')))


def main():
    start = process_time()
    earlier = run.panel.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(pilot.__file__),
             ROOT/'PROTOCOL.md',earlier,*map(Path,json.loads(earlier.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    groups,waits,signals = ({k:[] for k in ROLES} for _ in range(3))
    holds,traces,updates,cpu = [],{},[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,visual,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            for k in ROLES:
                signals[k].extend(visual[k])
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(run.path(g))})
            updates.append(writes)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),phases=baseline.phases(v)) for k,v in groups.items()}
    contrasts = {k:matched.contrast('carry',k,groups,traces,waits) for k in ROLES if k!='carry'}
    checks = {k:check(k,c,scores) for k,c in contrasts.items()}
    visibility = {k:pilot.summarize(v) for k,v in signals.items()}
    passed = all(all(v.values()) for v in checks.values())
    d = dict(statistics=scores,updates=updates,signals=signals,visibility=visibility,
             contrasts=contrasts,checks=checks,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
        print(k,{f:v for f,v in visibility[k].items() if f!='denied'})
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
