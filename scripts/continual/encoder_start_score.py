"""CL491. Show the difference of a subcount initial position in CL490."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys
import numpy as np
from . import rehearsal_stop_score as old, encoder_start as job
from .encoder_start import shadow,guard

ROOT = Path('artifacts/cl491_encoder_start')


def sample(root, raw):
    q = np.asarray(raw['history'][0][1])
    actions = np.array(raw['tape']['actions'])
    stride = shadow.snapshot.restore(slow=True).limits[0,:5]
    period = shadow.bus.pulses.PERIOD
    enc = shadow.bus.pulses.sensor.encoder(q)
    initial = actions[0,:5]*stride
    np.testing.assert_array_equal(q+initial,enc)
    # Express this same series in encoder coordinates, with idle at tick zero.
    rates = actions.copy()
    rates[0,:5] = 0.
    original = np.rint((q+np.cumsum(actions[:,:5]*stride,axis=0))/period)
    encoded = np.rint((enc+np.cumsum(rates[:,:5]*stride,axis=0))/period)
    np.testing.assert_array_equal(original,encoded)
    record = dict(raw,tape=dict(raw['tape'],actions=rates))
    rehearse = guard.rehearse
    def replay(data,*args):
        return rehearse(job.quantized(data),*args)
    with patch.object(guard,'rehearse',replay):
        result = old.sample(root,record)
    return dict(result,fractional_start_counts=(initial/period).tolist())


def report(roots):
    assert len(roots)==2
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(old.__file__),Path(job.__file__),Path(guard.__file__),
             Path(shadow.__file__),old.ROOT/'results.json'}
    assert all(shadow.snapshot.digest(Path(f))==v for f,v in
               json.loads((old.ROOT/'results.json').read_text())['pins'].items())
    cases = []
    for i,root in enumerate(roots):
        path = old.capture.study.ROOT/f'online-{i}.json.gz'
        files.add(path)
        cases.append(sample(root,old.capture.audit.load(path)[0]['record']))
    retained = all(c['baseline']['stop'] is None for c in cases)
    stopped = all(r['stop'] is not None and r['cut']<=r['stop']<=r['cut']+6 and
                  r['reason']=='expired' and r['writes']>0 and r['last_move']<r['cut']+6
                  for c in cases for r in c['outages'])
    out = dict(cases=cases,retained=retained,stopped=stopped,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(p) for p in files})
    print(retained,stopped,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report([Path(p) for p in sys.argv[1:]])
