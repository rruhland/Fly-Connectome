"""Exercise conditional requests and achieved native height/wing evidence."""
from pathlib import Path

import numpy as np

from scripts.experimental import tt1225_height_wings as partner, tt1226_height_probe as probe
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_requested_sides_and_opening():
    card = dict(seed=115, reply_seed=82, exposure='compact')
    args = None, [.07, -1.5, 1.], [.04, 3.7, .18]
    for request in ('left', 'right', 'high'):
        first = partner.draw(card, 0, *args, request=request)
        assert first == partner.base_draw(card, 0, *args)
        targets = [partner.draw(card, leg, *args, request=request) for leg in range(1, 21)]
        assert {partner.kind(t) for t in targets} == {request}
        assert len({tuple(t) for t in targets}) == len(targets)


def test_actual_timed_evidence_and_fallback():
    tape = probe.ROOT/'pairs.json.gz'
    summary = _read(probe.ROOT/'summary.json')
    assert summary['script'] == _hash(Path(probe.__file__))
    assert summary['pairs'] == _hash(tape)
    data = _read(tape)
    assert all(_hash(Path(f)) == digest for f, digest in data['pins'].items())
    control = data['rows']['switch']
    trial = data['rows']['height_wings']
    assert len(control) == len(trial) == probe.N
    for key, rows in data['rows'].items():
        assert probe.summary(rows) == summary['results'][key]
    for old, new in zip(control, trial, strict=True):
        assert all(old[k] == new[k] for k in ('id', 'source', 'point_index', 'steps', 'prefix'))
        assert old['switch'] and new['switch']
        path = np.asarray(new['path'])
        assert probe.observed(path, new.get('contact'))[1] == new['special']
        for k, proof in new['full_search'].items():
            assert probe.classify(proof['state'][1:4]) == k
            assert path[0, 0] <= proof['state'][0] <= path[-1, 0]
    # A left crossing close to the arm is not itself timed patch evidence.
    left, = [r for r in trial if r['requested'] == 'left']
    assert probe.classify(left['deep'][1:4]) == 'left' and 'left' not in left['special']
