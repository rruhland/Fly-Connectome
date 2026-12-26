"""CL1135. Rebuild post-strike feedback and compare uninterrupted matched sessions."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import changed_ball_score as baseline, exit_memory as run, first_write_frontier as linear
from .exit_memory import ROOT,ROLES,old
import numpy as np
from .changed_ball_score import sim,matched,base,stats


def inspect(history,role,reference):
    taps = linear.kernels(json.loads(linear.FILTERS.read_text()))
    gravity = -json.loads(run.GRAVITY.read_text())['symmetric'][0][3]
    gain = np.degrees(1/np.sqrt(8*gravity*.16))
    offsets = [0.]
    records = []
    for j,(sample,ref) in enumerate(zip(history,reference,strict=True)):
        assert all(sample[f]==ref[f] for f in ('seed','offer','warm','level','angle','mode','sign'))
        trace = sample['trace']
        origin = np.array(sample['prefix']['origin'][1:4])
        if not j:
            assert [t['issued'] for t in trace]==[t['issued'] for t in ref['trace']]
        expected = float(np.clip(np.mean(offsets),-4,4))
        np.testing.assert_allclose(expected,sample['exit_correction'],atol=1e-10,rtol=0)
        for i,t in enumerate(trace):
            if v:=t['readout']:
                aim = float(np.clip(v['aim']+expected,-4,4))
                np.testing.assert_allclose([expected,aim],[v['offset'],v['adjusted']],atol=1e-10,rtol=0)
                linear.verify(dict(v,aim=aim),linear.linearize(trace[:i+1],origin,taps,v['h']))
        lesson = run.measure(run.camera.marks(sample)[1])
        contacts = sample['contacts']
        truth = contacts[1]['outgoing'][1] if len(contacts)>1 else None
        records.append(dict(seed=sample['seed'],offset=expected,lesson=lesson,truth=truth))
        if lesson and (role=='online' or len(offsets)==1):
            offsets.append(expected-gain*lesson['speed'])
    return records


def verify(g):
    audit = baseline.audit
    def check(history,index,role):
        with patch.object(baseline,'run',old):
            return audit(history,index,'shared')
    with patch.multiple(baseline,run=run,ROLES=ROLES,audit=check):
        records,writes,cpu = baseline.verify(g)
    t = process_time()
    rows = sim.play.read(run.path(g))
    reference = [r for r in sim.play.read(old.path(g)) if r['role']=='shared']
    camera = {role:inspect([r for r in rows if r['role']==role],role,reference) for role in ROLES}
    return records,writes,camera,cpu+process_time()-t


def main():
    start = process_time()
    earlier = old.ROOT/'results.json'
    record = json.loads(earlier.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix(".cjs"),run.GRAVITY,ROOT/'PROTOCOL.md',
             earlier,*map(Path,record['pins']),run.camera.ROOT/'results.json',Path(run.camera.__file__),
             Path(linear.__file__),linear.FILTERS,
             *[run.path(g) for g in range(4)]}
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    groups['shared'],waits['shared'] = record['groups']['shared'],record['waits']['shared']
    holds = [h for h in record['holds'] if h['role']=='shared']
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
    contrasts = {k:matched.contrast('online',k,groups,traces,waits) for k in ('first','shared')}
    c = contrasts['shared']
    motion = c['motion']
    checks = dict(gain=all(c['changes'][f]['drop_best_group']>0 for f in ('pair','active')),
                  continued=all(contrasts['first']['changes'][f]['net']>0 for f in ('pair','active')),
                  retained=not c['changes']['second']['losses'],starts=not c['new_misses'],
                  settled=set(scores['online']['sustained'])<=set(scores['shared']['sustained']),
                  smooth=all(motion['online'][f]<=1.1*motion['shared'][f] for f in ('jerk','fast')))
    d = dict(statistics=scores,updates=updates,cameras=cameras,contrasts=contrasts,
             checks=checks,passed=all(checks.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
