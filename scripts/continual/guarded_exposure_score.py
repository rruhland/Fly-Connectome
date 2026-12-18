"""CL519. Compare disconnected actions with recorded exposures and outages."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import guarded_exposure as job, guarded_read_score as prior, exposure_clock, transfer_audit
from .guarded_exposure import original,shadow,queue

ROOT = Path('artifacts/cl519_guarded_exposure')


def control(record):
    return dict(start_ns=0,ticks=len(record['history']),encoders=[
        dict(sample_ns=shadow.clock(t),ready_ns=shadow.clock(t),q=r[1])
        for t,r in enumerate(record['history']) if not t%2])


def agreement(record):
    pending = {t:(shadow.clock(t),shadow.clock(t-4),x)
        for t,(x,*_) in enumerate(record['history']) if x is not None}
    expected = np.array(record['tape']['actions'])[:,:5].copy()
    expected[0] = 0.
    changes = []
    def compare(t,u):
        if not np.array_equal(u,expected[t]):
            changes.append(t)
    stats = job.rehearse(control(record),pending,compare)
    return dict(stats,changed=len(changes),divergence=min(changes,default=None),ticks=len(expected))


def sample(root,record):
    rows = json.loads((root/'frames.json').read_text())
    samples = queue.extract(root,rows)
    data = control(record)
    ticks = data['ticks']
    assert len(rows)==(ticks-1)//2
    digest = sha256()
    tail = 'tail.npy' if ticks%2 else f'{2*len(rows)}.npy'
    for name in [r['file'] for r in rows]+[tail]:
        digest.update(np.load(root/name,allow_pickle=False).tobytes())
    assert digest.hexdigest()==record['capture_sha256']
    rng = np.random.default_rng(466)
    jitter = [int(rng.integers(0,10_000_001)) for r in rows]
    result = {}
    for key,delay,cost in [('5',25,5),('8',25,8),('12',25,12),('measured',25,None),('overload',50,12)]:
        frames = [dict(r,ready_ns=r['ready_ns']+j,outside_ready_ns=r['outside_ns']+j+delay*10**6,
                   wrist_ready_ns=r['wrist_ns']+j+delay*10**6) for j,r in zip(jitter,rows,strict=True)]
        costs = None if cost is None else [(450000*cost,450000*cost,100000*cost)]*len(rows)
        packets,info = original.delivery(frames,samples,0,ticks,costs)
        fingerprint = sha256()
        replay = job.rehearse(data,packets,lambda t,u:fingerprint.update(u.tobytes()))
        result[key] = dict(replay,**info,proposals=fingerprint.hexdigest())
        if key=='12':
            result['outages'] = []
            for cut in range(12,61,2):
                interrupted = {k:v for k,v in packets.items() if v[1]<shadow.clock(cut)}
                result['outages'].append(dict(cut=cut,**job.rehearse(data,interrupted)))
    return result


def report(roots):
    start = process_time()
    assert len(roots)==2
    files = {ROOT/'PROTOCOL.md',Path(__file__),shadow.snapshot.ROOT/'table.npz',
             shadow.snapshot.ROOT/'checkpoint.json',Path(shadow.vision.vision.fast_white.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (original,queue,job.deferred_read,shadow,shadow.vision,shadow.vision.vision,
                 shadow.vision.vision.fast_white,queue.start,job.guard,shadow.snapshot,shadow.bus,prior,job,
                 exposure_clock,transfer_audit))
    def read(root,i):
        f = root/f'online-{i}.json.gz'
        files.add(f)
        return transfer_audit.load(f)[0]['record']
    comparisons = [agreement(read(exposure_clock.ROOT,i)) for i in range(8)]
    print(comparisons,flush=True)
    cases = [sample(root,read(prior.capture.study.ROOT,i)) for i,root in enumerate(roots)]
    same = all(len({c[k]['proposals'] for k in ('5','8','12')})==1 and c['12']['writes']>0
               and not c['overload']['writes'] and c['overload']['reason']=='no_track' for c in cases)
    stopped = all(r['stop'] is not None and r['cut']<=r['stop']<=r['cut']+6 and
                  r['reason']=='expired' and r['writes']>0 and r['first_move']<r['cut'] and r['last_move']<r['cut']+6
                  for c in cases for r in c['outages'])
    kept = all(not r['changed'] and r['writes']>0 for r in comparisons)
    out = dict(cases=cases,same=same,stopped=stopped,comparisons=comparisons,kept=kept,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print(kept,same,stopped,out['cpu'])


if __name__=='__main__':
    report([Path(p) for p in sys.argv[1:]])
