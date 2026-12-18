"""CL492. Compare two schedules with identical vision work and dropout checks."""
from pathlib import Path
import json
import sys
from time import process_time
import numpy as np
from . import image_queue as job, encoder_start_score as old
from .image_queue import shadow

ROOT = Path('artifacts/cl492_image_queue')


def experiment(root,record,baseline):
    ticks = len(record['history'])
    data = job.start.quantized(dict(start_ns=0,ticks=ticks,encoders=[
        dict(sample_ns=shadow.clock(t),ready_ns=shadow.clock(t),q=r[1])
        for t,r in enumerate(record['history']) if not t%2]))
    expected = np.asarray(record['tape']['actions'])[:,:5].copy()
    expected[0] = 0.
    rows = json.loads((root/'frames.json').read_text())
    samples = job.extract(root,rows,reference=True)
    times = np.array([v[3] for v in samples])
    rng = np.random.default_rng(466)
    jitter = [int(rng.integers(0,10_000_001)) for r in rows]
    result = dict(cost_ms=np.percentile(times*1.e-6,[50,95,99,100],axis=0).tolist())
    for delay in (0,25):
        frames = [dict(r,ready_ns=r['ready_ns']+j,
                       outside_ready_ns=r['outside_ns']+j+delay*1_000_000,
                       wrist_ready_ns=r['wrist_ns']+j+delay*1_000_000) for j,r in zip(jitter,rows,strict=True)]
        suite = {}
        for cost in (5,8,12,None):
            costs = None if cost is None else [(450000*cost,450000*cost,100000*cost)]*len(rows)
            pair = {}
            for mode in ('wait','early'):
                changed = []
                def compare(t,u):
                    if not np.array_equal(u,expected[t]):
                        changed.append(t)
                report = job.replay(frames,data,samples,mode=='early',costs,compare)
                report.update(first_change=changed[0] if changed else None,
                              retained=not changed and report['stop']==baseline['stop'])
                pair[mode] = report
            print(delay,cost,[(v['images'].get('late',0),v['stop'],v['retained']) for v in pair.values()],flush=True)
            suite[str(cost or 'measured')] = pair
        result[str(delay)] = suite
    return result


def report(roots):
    start = process_time()
    assert len(roots)==2
    src = old.ROOT/'results.json'
    prior = json.loads(src.read_text())
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(old.__file__),Path(job.__file__),src}
    assert all(shadow.snapshot.digest(Path(f))==v for f,v in prior['pins'].items())
    cases = []
    for i,root in enumerate(roots):
        path = old.old.capture.study.ROOT/f'online-{i}.json.gz'
        files.add(path)
        record = old.old.capture.audit.load(path)[0]['record']
        cases.append(experiment(root,record,prior['cases'][i]['baseline']))
    pairs = [c['0'][k] for c in cases for k in ('5','8','12')]
    def late(k):
        return sum(r[k]['images'].get('late',0) for r in pairs)
    passed = all(r['early']['retained'] for r in pairs) and late('early')<late('wait')
    out = dict(cases=cases,passed=passed,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(passed,out['cpu'])


if __name__=='__main__':
    report([Path(p) for p in sys.argv[1:]])
