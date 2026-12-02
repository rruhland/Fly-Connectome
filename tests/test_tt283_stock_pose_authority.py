from contextlib import closing

import numpy as np
import pytest

from scripts.experimental.tt283_stock_pose_authority import StockInverse, survey, _read


@pytest.fixture(scope='module')
def stock():
    with closing(survey.opponent.arena()) as arena:
        yield StockInverse(arena)


def test_stock_pose_inverse_recovers_compiled_kinematics_and_both_face_signs(stock):
    chain = stock
    for q in np.random.default_rng(5).uniform(chain.ik.low, chain.ik.high, size=(16, 5)):
        xyz, normal = chain.ik.pose(q)
        for sign in (1, -1):
            branches, _ = chain.branches(xyz, sign*normal)
            allowed = [np.array(row['q_rad']) for row in branches if row['feasible']]
            assert min(np.linalg.norm(match - q) for match in allowed) < 1e-7


def test_tolerance_interval_keeps_a_known_pose_and_rejects_archived_miss(stock):
    q = np.array([.2,-1.45,-.95,1.02,-.56])
    assert not stock.tolerant_unlocked_screen(q,q,.025)['ruled_out']
    data = _read(survey.ROOT/'before-low.json.gz')
    r = next(p['arrivals'][0] for p in data['rows'] if p['card']['id'] == 14411)
    ref = next(p['reference'][:5] for p in r['public'] if p['tick'] == 72)
    q = next(p['q'][:5] for p in r['public'] if p['tick'] == 82)
    exact, _ = stock.branches(*stock.ik.pose(q))
    assert sum(t['feasible'] for t in exact) == 1
    tolerant = stock.tolerant_unlocked_screen(q,np.array(ref),r['closest_actual_stock_disk']['time_s'] - 1.2)
    assert tolerant['intersecting_elbow_intervals'] > 0
    assert tolerant['ruled_out']
