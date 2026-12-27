import copy
import json

import numpy as np
import pytest

from scripts.continual import table_observer_score as audit
from scripts.continual.table_observer import MODES, ROOT, path, curves, profile


def test_new_actuators_and_setups():
    assert len({profile(i) for i in range(20)}) == 20
    assert len({str(curves(i)) for i in range(20)}) == 20
    for i in range(20):
        assert curves(i)[0] == curves(i)[1]
        assert (i >= 16) == (profile(i)[-1] is None)


def test_state_only_uses_preparation():
    for i in (0, 3, 7, 13):
        row, = audit.read(path(i, 'prior'))
        inputs = copy.deepcopy(dict(idle=row['idle'], prefix=dict(prep=row['prefix']['prep'])))
        bank = audit.initial(inputs)
        assert np.array_equal(bank['table'], bank['frozen'])
        assert not np.array_equal(bank['cold'], bank['table'])
        for key in MODES:
            assert np.array_equal(bank[key], audit.initial(row)[key])
            actor, = audit.read(path(i, key))
            assert actor['prefix'] == row['prefix']
            np.testing.assert_allclose(actor['local_body'], bank[key][:24].reshape(3,8)[:, :3].sum(1))


def test_frozen_observer_and_active_corruption():
    rows = audit.read(path(0, 'frozen'))
    bank = audit.initial(rows[0])
    assert audit.verify(rows, 'frozen', bank['frozen'])['updates'] == 0
    sample = next(t for t in rows[0]['trace'] if t.get('rateReadout'))
    sample['rateReadout']['body'][0] += .01
    with pytest.raises(AssertionError):
        audit.verify(rows, 'frozen', bank['frozen'])


def test_first_only_holds_and_learning():
    for i in range(20):
        d = json.loads((ROOT/f'check-{i}.json').read_bytes())
        assert d['row']['seed'] == 175001+9*i
        if i >= 16:
            assert d['row']['level'] is None and d['proof']['table']['updates'] == 0
        else:
            assert d['proof']['frozen']['updates'] == 0
            assert d['proof']['table']['updates'] > 0
            assert d['row']['forecast']['table'] == d['row']['forecast']['frozen']
