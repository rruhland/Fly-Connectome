"""CL535. Rehearse two private synthetic camera recordings without publishing registration."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import compact_guard as guard,guarded_exposure_score as original,compute_reserve
from .compute_reserve import ROOT,source,shadow,audit,benchmark


def sample(root,record):
    frames = json.loads((root/'frames.json').read_text())
    ticks = len(record['history'])
    assert len(frames)==(ticks-1)//2
    h = sha256()
    tail = 'tail.npy' if ticks%2 else f'{2*len(frames)}.npy'
    for name in [r['file'] for r in frames]+[tail]:
        path = (root/name).resolve()
        assert path.parent==root.resolve() and path.suffix=='.npy'
        h.update(np.load(path,allow_pickle=False).tobytes())
    assert h.hexdigest()==record['capture_sha256']
    data,_ = benchmark.suite.inputs(record)
    rng = np.random.default_rng(466)
    rows = []
    for f in frames:
        delay = 25_000_000+int(rng.integers(0,10_000_001))
        rows.append(dict(f,ready_ns=max(f['ready_ns'],f['wrist_ns']+delay),
                   outside_ready_ns=f['outside_ns']+delay,wrist_ready_ns=f['wrist_ns']+delay))
    with guard.install():
        result = guard.prior.replay(root,rows,data,2_000_000)
    assert result['moves']>0 or result['reason'] is not None
    return result


def report(roots):
    assert len(roots)==2
    files = {ROOT/'PROTOCOL.md',Path(__file__),shadow.snapshot.ROOT/'table.npz',
             Path(shadow.vision.vision.fast_white.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (compute_reserve,benchmark,benchmark.suite,original,
       shadow,shadow.vision,shadow.vision.vision,audit,guard.prior,guard,guard.compact,guard.prior.queue,
       guard.prior.original,guard.prior.dated,guard.prior.deferred_read,guard.prior.guard))
    start = process_time()
    cases = []
    for i,root in enumerate(roots):
        path = original.prior.capture.study.ROOT/f'online-{i}.json.gz'
        files.add(path)
        r = sample(root,audit.load(path)[0]['record'])
        print(i,r)
        cases.append(r)
    out = dict(cases=cases,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(p) for p in files})
    (ROOT/'rgb.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print(out['cpu'])


if __name__=='__main__':
    report([Path(name) for name in sys.argv[1:]])
