import gzip
import json
import numpy as np
from scripts.continual import turn_memory as study


def test_turn_detector_is_causal_and_distinguishes_a_pause():
    m = study.Memory()
    for i in (1.,2.,3.):
        m.read([i,0.,0.],[0.,0.,0.])
        assert not m.events.any()
    m.read([3.,0.,0.],[0.,0.,0.])
    np.testing.assert_array_equal(m.events[0],[1.,0.,0.])
    before = m.w.copy()
    m.read([3.,0.,0.],[1.,0.,0.])
    assert np.any(m.w[24:]!=before[24:])
    fitted = m.w.copy()
    m.begin()
    assert not m.events.any() and not m.taps.any()
    np.testing.assert_array_equal(m.w,fitted)


def test_controls_and_chronology():
    data = json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))
    for name,rows in data['rows'].items():
        assert study.score(rows)==data['stats'][name]['all']
        assert all(len(r['estimates'])==len(study.MODES) for r in rows)
    assert data['stats']['desk']['all']['on_hold']==3
    first = data['rows']['desk'][0]
    np.testing.assert_allclose(first['estimates'][1],first['estimates'][3])
