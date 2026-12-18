"""CL490. Verify expiry on all 50 possible recorded outage cutoffs."""
import json
from pathlib import Path
import sys
from time import process_time
from hashlib import sha256
import numpy as np
from . import rehearsal_stop as job, staggered_capture as capture
from .rehearsal_stop import shadow

ROOT = Path('artifacts/cl490_rehearsal_stop')


def sample(root, record):
    ticks = len(record['history'])
    rows = json.loads((root/'frames.json').read_text())
    assert len(rows)==(ticks-1)//2
    data = dict(start_ns=0,ticks=ticks,encoders=[
        dict(sample_ns=shadow.clock(t),ready_ns=shadow.clock(t),q=r[1])
        for t,r in enumerate(record['history']) if not t%2])
    frames = shadow.vision.replay(root,rows,now=lambda:0)['frames']
    digest = sha256()
    tail = 'tail.npy' if ticks%2 else f'{2*len(rows)}.npy'
    for name in [r['file'] for r in rows]+[tail]:
        digest.update(np.load(root/name,allow_pickle=False).tobytes())
    assert digest.hexdigest()==record['capture_sha256']
    ideal,times,_ = job.timed(rows,frames,0,ticks)
    expected = np.asarray(record['tape']['actions'])[:,:5]
    def check(t,u):
        np.testing.assert_array_equal(u,expected[t])
    baseline = job.rehearse(data,ideal,times,check)
    rng = np.random.default_rng(466)
    ready = [r['ready_ns']+int(rng.integers(0,10_000_001)) for r in rows]
    loads = {}
    for cost in (5,8,12):
        simulated = []
        for r,f,at in zip(rows,frames,ready,strict=True):
            age = (at-r['outside_ns'])*1.e-6+cost
            simulated.append(dict(f,age_ms=age) if age<=50 else dict(status='late'))
        p,stamps,issues = job.timed(rows,simulated,0,ticks)
        loads[str(cost)] = dict(issues=issues,**job.rehearse(data,p,stamps))
    outages = []
    for t in range(12,61,2):
        stamps = {k:v for k,v in times.items() if v<shadow.clock(t)}
        p = {k:ideal[k] for k in stamps}
        row = job.rehearse(data,p,stamps,check)
        outages.append(dict(cut=t,**row))
    print(baseline,loads,flush=True)
    print('blackout stop intervals',sorted(set(r['stop']-r['cut'] for r in outages if r['stop'] is not None)))
    return dict(baseline=baseline,loads=loads,outages=outages)


def report(roots):
    start = process_time()
    assert len(roots)==2
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),Path(shadow.__file__),
             Path('artifacts/cl489_shadow/results.json')}
    assert all(shadow.snapshot.digest(Path(f))==d for f,d in
               json.loads(Path('artifacts/cl489_shadow/results.json').read_text())['pins'].items())
    cases = []
    for i,root in enumerate(roots):
        path = capture.study.ROOT/f'online-{i}.json.gz'
        files.add(path)
        cases.append(sample(root,capture.audit.load(path)[0]['record']))
    retained = all(c['baseline']['stop'] is None for c in cases)
    stopped = all(r['stop'] is not None and r['stop']<=r['cut']+6 and
                  (r['last_move'] is None or r['last_move']<r['cut']+6)
                  for c in cases for r in c['outages'])
    out = dict(cases=cases,retained=retained,stopped=stopped,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(p) for p in files})
    print(retained,stopped,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report([Path(p) for p in sys.argv[1:]])
