"""CL1130. Reconstruct viewed arcs and compare uninterrupted matched sessions."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import changed_ball_score as baseline, arc_axis_play as run
from .arc_axis_play import ROOT,ROLES,view,old
from .changed_ball_score import sim,matched,base,stats


def inspect(history,role,reference):
    # Recompute slopes from complete detection records with CL1129, separately
    # from the per-frame adapter used in the simulation.
    records = view.fit.replay(map(view.fit.marks,history),view.prior())
    first = None
    touched = []
    for sample,ref in zip(history,reference,strict=True):
        key = sample['seed']
        assert all(sample[f]==ref[f] for f in ('seed','offer','warm','level','angle','mode','sign'))
        record = records[key]
        if record['n'] and first is None:
            first = record['slope']
        prior = first if role=='once' or not record['n'] else record['slope']
        assert sample['axis_prior']==prior
        if prior is None:
            assert sample['trace']==ref['trace']
        else:
            values = [t['obs']['shaft'] for t in sample['trace'] if t['obs']['shaft']]
            assert all(v['slope']==-prior for v in values)
            if values:
                touched.append(key)
    return dict(records=records,applied=touched)


def verify(g):
    audit = baseline.audit
    def check(history,index,role):
        with patch.object(baseline,'run',old):
            return audit(history,index,'recall')
    with patch.multiple(baseline,run=run,ROLES=ROLES,audit=check):
        records,writes,cpu = baseline.verify(g)
    t = process_time()
    rows = sim.play.read(run.path(g))
    reference = [r for r in sim.play.read(old.path(g)) if r['role']=='recall']
    camera = {role:inspect([r for r in rows if r['role']==role],role,reference) for role in ROLES}
    return records,writes,camera,cpu+process_time()-t


def main():
    start = process_time()
    earlier = old.ROOT/'results.json'
    record = json.loads(earlier.read_text())
    files = {Path(__file__),Path(run.__file__),Path(view.__file__),ROOT/'PROTOCOL.md',
             earlier,*map(Path,record['pins']),view.fit.ROOT/'results.json',Path(view.fit.__file__),
             *[run.path(g) for g in range(4)]}
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    groups['recall'],waits['recall'] = record['groups']['recall'],record['waits']['recall']
    holds = [h for h in record['holds'] if h['role']=='recall']
    traces,updates,cpu,cameras = {},[],0.,[]
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,camera,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            for module in (old,run):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(module.path(g))
                               if r['role'] in groups})
            updates.append(writes)
            cameras.append(camera)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),phases=baseline.phases(v)) for k,v in groups.items()}
    contrasts = {k:matched.contrast('arc',k,groups,traces,waits) for k in ('once','recall')}
    c = contrasts['recall']
    motion = c['motion']
    checks = dict(gain=all(c['changes'][f]['drop_best_group']>0 for f in ('pair','active')),
                  continued=all(contrasts['once']['changes'][f]['net']>0 for f in ('pair','active')),
                  retained=not c['changes']['second']['losses'],starts=not c['new_misses'],
                  settled=set(scores['arc']['sustained'])<=set(scores['recall']['sustained']),
                  smooth=all(motion['arc'][f]<=1.1*motion['recall'][f] for f in ('jerk','fast')))
    d = dict(statistics=scores,updates=updates,cameras=cameras,contrasts=contrasts,
             checks=checks,passed=all(checks.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
