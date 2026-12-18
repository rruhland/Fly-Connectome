"""CL489. Public image and encoder replay, held-out scoring against CL460."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import shadow as job, staggered_capture as capture

ROOT = Path('artifacts/cl489_shadow')


def evaluate(root, reference):
    rows = json.loads((root/'frames.json').read_text())
    image_hash = sha256()
    for row in rows:
        path = (root/row['file']).resolve()
        if path.parent!=root.resolve() or path.suffix!='.npy':
            raise ValueError('Invalid frame path')
        image_hash.update(np.load(path,allow_pickle=False).tobytes())
    ticks = len(reference['history'])
    assert len(rows)==(ticks-1)//2
    tail = 'tail.npy' if ticks%2 else f'{2*len(rows)}.npy'
    image_hash.update(np.load(root/tail,allow_pickle=False).tobytes())
    assert image_hash.hexdigest()==reference['capture_sha256']
    data = dict(start_ns=0,ticks=ticks,encoders=[
        dict(sample_ns=job.clock(t),ready_ns=job.clock(t),q=r[1])
        for t,r in enumerate(reference['history']) if not t%2])
    expected = np.asarray(reference['tape']['actions'])[:,:5]
    results = {}
    rng = np.random.default_rng(466)
    jitter = [dict(r,ready_ns=r['ready_ns']+int(rng.integers(0,10_000_001))) for r in rows]
    stress = [r for i,r in enumerate(jitter) if (i+1)%7]
    blackout = [r for r in rows if r['outside_ns']<200_000_000]
    for mode,frames,opts in (
            ('ideal',rows,dict(now=lambda:0)),
            ('measured',jitter,{}),
            ('stress',stress,dict(stall=lambda i:80_000_000 if (i+1)%19==0 else 0)),
            ('blackout',blackout,dict(now=lambda:0))):
        report,writes = job.run(root,frames,data,**opts)
        changed = np.flatnonzero((writes!=expected).any(1))
        report.update(changed=len(changed),first_change=int(changed[0]) if len(changed) else None)
        if mode=='blackout':
            report['after_100ms'] = int((writes[18:]!=0.).any(1).sum())
        results[mode] = report
        print(mode,report,flush=True)
    return results


def report(roots):
    start = process_time()
    assert len(roots)==2
    files = {Path(__file__),ROOT/'PROTOCOL.md',job.snapshot.ROOT/'checkpoint.json',
             job.snapshot.ROOT/'table.npz',Path(job.vision.vision.fast_white.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (job,job.vision,job.snapshot,job.bus,job.vision.old,
                job.vision.vision,job.vision.vision.fast_white,job.snapshot.achieved_motion,job.snapshot.reciprocal,
                job.snapshot.reciprocal.body,job.snapshot.drop_bus,job.bus.pulses,job.bus.pulses.sensor,
                job.snapshot.body,capture,capture.audit))
    files.update(Path('scripts/experimental')/name for name in ('tt1050_wrist.py','tt1061_wrist_bounce.py',
                                                              'tt18_view.py'))
    scores = []
    for i,root in enumerate(roots):
        path = capture.study.ROOT/f'online-{i}.json.gz'
        files.add(path)
        record = capture.audit.load(path)[0]['record']
        scores.append(evaluate(root,record))
    passed = all(not s['ideal']['changed'] for s in scores)
    stop = all(not s['blackout']['after_100ms'] for s in scores)
    out = dict(scores=scores,matched=passed,stopped=stop,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):job.snapshot.digest(p) for p in files})
    print(passed,stop,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report([Path(p) for p in sys.argv[1:]])
