"""Keep low/deep calls opt-in and physical counts separate from forecasts."""
from pathlib import Path

import numpy as np
import pytest

from scripts.experimental import tt1260_low_deep as partner, tt1261_low_deep_probe as probe
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_draw_is_reproducible_and_variable():
    card = dict(seed=115, reply_seed=82, exposure='compact')
    args = None, [.07, -1.5, 1.], [.04, 3.7, .18]
    for group in ('low', 'deep'):
        goal = partner.draw(card, 0, *args, request=group)
        assert goal == partner.pressure.draw(card, 0, *args)
        targets = [partner.draw(card, leg, *args, request=group) for leg in range(1, 41)]
        assert targets == [partner.draw(card, leg, *args, request=group) for leg in range(1, 41)]
        assert all(partner.kind(t) == group for t in targets)
        x, y, z, speed = np.array(targets).T
        assert min(x) < -.15 and max(x) > .15
        assert np.ptp(y) > .04 and np.ptp(z) > .04 and np.ptp(speed) > 1.
    with pytest.raises(ValueError):
        partner.draw(card, 1, *args, request='absent')


def test_strict_cutoffs():
    assert not probe.sectors([], dict(ball=[0., -1.60, .95]))
    assert probe.sectors([], dict(ball=[0., -1.61, .94])) == ['low', 'deep']


def test_measured_crossings_precede_impacts():
    f = probe.ROOT/'pairs.json.gz'
    report = _read(probe.ROOT/'summary.json')
    assert report['script'] == _hash(Path(probe.__file__))
    assert report['pairs'] == _hash(f)
    data = _read(f)
    assert all(_hash(Path(k)) == v for k, v in data['pins'].items())
    for label, rows in data['rows'].items():
        assert probe.summary(rows) == report['results'][label]
        for r in rows:
            path = np.asarray(r['path'])
            proofs, _ = probe.probe.observed(path, r.get('contact'))
            assert probe.sectors(proofs, r.get('contact')) == r['sectors']
            assert all(path[0, 0] <= p['state'][0] <= path[-1, 0] for p in proofs)
    control, trial = data['rows']['pressure'], data['rows']['low_deep']
    assert len(control) == len(trial) == probe.N
    for old, new in zip(control, trial, strict=True):
        assert all(old[k] == new[k] for k in ('id', 'source', 'point_index', 'steps', 'prefix'))
        assert old['switch'] and new['switch']
        if new['sectors']:
            for group in new['sectors']:
                assert partner.special(np.asarray(new['path']), group)
    # A held arm hit cut off these two forecasts before either deep crossing.
    early = [r for r in trial if r.get('contact') and r['requested'] == 'deep']
    assert {r['id'] for r in early} == {10816, 7805}
    for r in early:
        assert r['projected'] and 'deep' not in r['sectors']
        assert r['contact']['ball'][1] > -1.60
