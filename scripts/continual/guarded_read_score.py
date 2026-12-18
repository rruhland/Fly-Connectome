"""CL495. Verify the deferred motor and visual expiry from the same logged pixels."""
from hashlib import sha256
from pathlib import Path
import json
import sys
from time import process_time
import numpy as np
from . import guarded_read as job, staggered_capture as capture
from .guarded_read import queue,shadow

ROOT = Path('artifacts/cl495_guarded_read')
BASE = Path('artifacts/cl491_encoder_start/results.json')


def sample(root,record,baseline):
    rows = json.loads((root/'frames.json').read_text())
    samples = queue.extract(root,rows)
    ticks = len(record['history'])
    assert len(rows)==(ticks-1)//2
    digest = sha256()
    tail = 'tail.npy' if ticks%2 else f'{2*len(rows)}.npy'
    for name in [r['file'] for r in rows]+[tail]:
        digest.update(np.load(root/name,allow_pickle=False).tobytes())
    assert digest.hexdigest()==record['capture_sha256']
    data = dict(start_ns=0,ticks=ticks,encoders=[
        dict(sample_ns=shadow.clock(t),ready_ns=shadow.clock(t),q=r[1])
        for t,r in enumerate(record['history']) if not t%2])
    expected = np.asarray(record['tape']['actions'])[:,:5].copy()
    expected[0] = 0.
    rng = np.random.default_rng(466)
    jitter = [int(rng.integers(0,10_000_001)) for r in rows]
    case = {}
    for key,delay,cost in [('5',25,5),('8',25,8),('12',25,12),('measured',25,None),('overload',50,12)]:
        frames = [dict(r,ready_ns=r['ready_ns']+j,outside_ready_ns=r['outside_ns']+j+delay*10**6,
                   wrist_ready_ns=r['wrist_ns']+j+delay*10**6) for j,r in zip(jitter,rows,strict=True)]
        costs = None if cost is None else [(450000*cost,450000*cost,100000*cost)]*len(rows)
        packets,info = job.delivery(frames,samples,0,ticks,costs)
        changed = []
        def compare(t,u):
            if not np.array_equal(u,expected[t]):
                changed.append(t)
        report = job.rehearse(data,packets,compare)
        case[key] = dict(report,**info,changed=len(changed),
                         retained=not changed and report['stop']==baseline['stop'])
        print(key,case[key],flush=True)
        if key=='12':
            outages = []
            for cut in range(12,61,2):
                interrupted = {k:v for k,v in packets.items() if v[1]<shadow.clock(cut)}
                result = job.rehearse(data,interrupted)
                outages.append(dict(cut=cut,**result))
            case['outages'] = outages
            print('stop intervals',sorted(set(r['stop']-r['cut'] for r in outages if r['stop'] is not None)))
    return case


def report(roots):
    start = process_time()
    assert len(roots)==2
    prior = json.loads(BASE.read_text())
    files = {ROOT/'PROTOCOL.md',Path(__file__),BASE,shadow.snapshot.ROOT/'table.npz',
             shadow.snapshot.ROOT/'checkpoint.json',Path(shadow.vision.vision.fast_white.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (job,queue,job.deferred_read,shadow,shadow.vision,shadow.vision.vision,
                 shadow.vision.vision.fast_white,queue.start,job.guard,shadow.snapshot,shadow.bus,capture,capture.audit))
    cases = []
    for i,root in enumerate(roots):
        path = capture.study.ROOT/f'online-{i}.json.gz'
        files.add(path)
        record = capture.audit.load(path)[0]['record']
        cases.append(sample(root,record,prior['cases'][i]['baseline']))
    kept = all(c[k]['retained'] for c in cases for k in ('5','8','12'))
    stopped = all(r['stop'] is not None and r['cut']<=r['stop']<=r['cut']+6 and
                  r['reason']=='expired' and r['writes']>0 and r['first_move']<r['cut'] and r['last_move']<r['cut']+6
                  for c in cases for r in c['outages'])
    out = dict(cases=cases,kept=kept,stopped=stopped,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(p) for p in files})
    print(kept,stopped,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report([Path(p) for p in sys.argv[1:]])
