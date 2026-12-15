"""CL260. Recheck the physical traces without mixing them into camera measurements."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import surface_witness as capture
from .surface_witness import ROOT,_read,_write,digest,motor,job


def report():
    files = {Path(__file__),Path(capture.__file__)}
    rows = []
    cpu = 0.
    for i in range(4):
        f = ROOT/f'live-{i}.json'
        files.add(f)
        d = _read(f)
        assert all(digest(p)==h for p,h in d['pins'].items())
        if i:
            assert d['probe']==phase
        phase = d['probe']
        rows.extend(d['rows'])
        cpu += d['cpu']
    assert len(rows)==len(set(r['launch'] for r in rows))==8
    shifts = []
    for i in range(2):
        f = job.ROOT/f'panel-{i}.json'
        files.add(f)
        expected = [v for v in _read(f)['rows'] if v['leg']==1][:4]
        actual = [r for r in rows if r['panel']==i]
        for r,v in zip(actual,expected,strict=True):
            assert r['launch']==v['launch']
            ref = v['muted']
            np.testing.assert_allclose(r['state'],ref['state'],rtol=0.,atol=1.e-9)
            hit = any(e['kind']=='contact' and e['side']==1 for e in r['events'])
            won = any(e['kind']=='legal_return' and e['side']==1 for e in r['events'])
            assert hit==r['hit'] and won==r['won']
            assert r['matched']==[hit==ref['hit'][1],won==ref['award'][1][0]]
            label = motor.cam.measurement(r['track'])
            if label is None:
                assert r['measured'] is None
            else:
                np.testing.assert_array_equal(label[1],r['measured'])
                shifts.append(label[1]-r['prior'])
    v = np.asarray(shifts)
    return dict(n=len(rows),hits=sum(r['hit'] for r in rows),legal=sum(r['won'] for r in rows),
                agreement=sum(all(r['matched']) for r in rows),optical=len(shifts),
                misses_seen=sum(not r['hit'] and r['measured'] is not None for r in rows),
                lower=sum(float(x)<0 for x in v[:,1]),median_height_mm=float(1000*np.median(v[:,1])),
                median_vz=float(np.median(v[:,5])),faults=dict(Counter(r['reason'] for r in rows if not r['won'])),
                departures=[r['speed'] for r in rows if r['speed'] is not None],
                dt=phase['dt'],ratios={k:np.percentile(y,[0,50,100]).tolist() for k,y in phase['ratios'].items()},
                cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print({k:v for k,v in result.items() if k!='pins'})
