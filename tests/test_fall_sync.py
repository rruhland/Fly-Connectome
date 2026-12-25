import pytest

from scripts.continual import fall_sync as study


def test_common_offset_invariance_and_no_future_positions():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['data']).items())
    for g in range(4):
        rows = [r for r in study.sim.play.read(study.run.path(g)) if r['role']=='adapt']
        for r in rows:
            a = study.difference(r)
            b = study.difference(r,37.1)
            for k in ('deadline','early'):
                assert b[k]==pytest.approx(a[k],abs=1.e-8) if a[k] is not None else b[k] is None
            cut = a['tick']
            if cut is not None:
                prefix = dict(r,trace=[v for v in r['trace'] if v['i']<=cut],
                              detections=[v for v in r['detections'] if v['gate']['read']<=cut/30])
                assert study.difference(prefix)==a
