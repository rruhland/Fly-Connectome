import gzip
import json
import subprocess
import numpy as np
import pytest

from scripts.continual import camera_brake_score as job


def test_clock_boundary():
    script = ("const f=require("+json.dumps(str(job.go.JS))+").imminent;"
              "console.log(JSON.stringify([.12-1/30,.086667,.12].map(f)))")
    assert json.loads(subprocess.check_output(['node','-e',script]))==[False,True,True]


def test_hold_and_right_censoring():
    data = json.loads((job.ROOT/'results.json').read_bytes())
    for name,d in data['panels'].items():
        rows = [r for b in d['batches'] for r in b['rows']]
        for mode in ('base','cap'):
            assert d['stats'][mode]==job.summarize(rows,mode)
        for g,b in enumerate(d['batches']):
            items = json.loads(gzip.decompress(job.go.path(g,name).read_bytes()))
            for r,z in zip(b['rows'],items,strict=True):
                tr = z['trace']
                stop = next((i for i,t in enumerate(tr) if t['stopped']),None)
                end = r['cap']['end']
                assert (stop is None)==(end is None)
                if stop is not None:
                    assert end['stop']==stop and end['pitch']<=4
                    assert all(t['issued']==tr[stop-1]['issued'] for t in tr[stop:])
                for k in r['clamps']:
                    t = tr[k]
                    log = t['visionBound']
                    assert log['age']>.120-1/30
                    u = np.array(tr[k-1]['issued'][1:4])
                    sent = log['adjusted']+np.array(z['prefix']['origin'][1:4])
                    assert max(abs(sent-u))==pytest.approx(4*job.STEP)
                    np.testing.assert_array_equal(sent,t['issued'][1:4])
