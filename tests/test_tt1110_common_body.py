from pathlib import Path

import numpy as np

from scripts.experimental import tt1112_strict_frozen as fixed
from scripts.experimental import tt1114_usable_face as face
from scripts.experimental.tt4_transfer_trial import _read, _hash

J, R, P = face.J, face.R, face.P


def test_calibration_and_paired_release_rosters():
    a, b, c = (_read(m.PLAN) for m in (J, R, P))
    assert set(a['seeds']).isdisjoint(b['seeds'])
    assert b['seeds'] == c['seeds'] and b['profiles'] == c['profiles']
    for m in J, R:
        s = _read(m.ROOT/'summary.json')
        assert s['fit'] == _hash(J.FIT)
        assert s['degrees'][0] < s['degrees'][1]


def test_audited_drops():
    for m in J, R, P, fixed, face:
        p = _read(m.PLAN)
        assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
        for root in ([m.ROOT/v for v in ('wrist', 'hybrid')] if m is face else [m.ROOT]):
            result = _read(root/'summary.json')
            assert result['protocol'] == _hash(m.PLAN)
            expected = {(a, b, i) for a in p['profiles'] for b in p['roles']
                        for i in range(len(p['seeds']))}
            for r in result['rows']:
                expected.remove((r['profile'], r['role'], r['i']))
                f = root / "{profile}-{role}-{i}.json.gz".format(**r)
                record = _read(f)
                assert record['protocol'] == _hash(m.PLAN)
                assert r['digest'] == _hash(f)
                assert record['before']['trials'] == 0
                assert record['trial']['seed'] == p['seeds'][r['i']]
                assert r['gap'] > 0 and record['trial']['score'] == r['score']
                audit = _read(root/('audit-'+f.name))
                if m is fixed:
                    assert audit['digest'] == _hash(f)
                    assert record['before'] == record['after']
                else:
                    assert audit['source'] == _hash(f)
                    assert len(audit['verified']) == r['score']
            assert not expected


def test_freeze_during_flight_fit():
    # A write that is undone after update would still affect the predicted time.
    x = fixed.Fixed.__new__(fixed.Fixed)
    x.g = 9.81
    x.g += 1.5
    assert x.g == 9.81


def test_pose_target_is_center_of_usable_depth():
    near = 2 * face.offset() - .076
    np.testing.assert_allclose(np.hypot(.055+near, .026), .0285)
    assert near < 0 < face.offset() < .076
