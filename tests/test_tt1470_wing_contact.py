from collections import Counter

import numpy as np

from scripts.experimental import tt1470_wing_contact as wing


def test_target_impulse_recovers_known_trajectory():
    position = np.array([-.30, -1.53, .98])
    incoming = np.array([-.55, -4.5, .5])
    duration = .85
    impulse = (wing.TARGET-position)/duration + wing.ACCEL*duration - incoming

    np.testing.assert_allclose(wing.target_impulse(position, incoming, impulse), impulse)
    minimum = wing.minimum_target_impulse(position, incoming)
    assert np.linalg.norm(minimum) < np.linalg.norm(impulse)
    assert wing.target_impulse(position, incoming, .99*minimum) is None


def test_audit_joins_complete_banks_and_separates_contact_types():
    rows = wing.audit()['rows']
    assert len(rows) == 31
    assert sum(row['prior'] for row in rows) == 11
    faults = [row for row in rows if not (row['prior'] or row['lesson_legal'] or row['sweep_legal'])]
    assert Counter(row['contact'] for row in faults) == {'miss': 2, 'rim': 2, 'interior': 5}
    assert sum(row['target_impulse_change_deg'] is None for row in faults
               if row['contact'] == 'interior') == 4
