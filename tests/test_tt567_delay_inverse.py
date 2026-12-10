import numpy as np

from scripts.experimental import tt567_delay_inverse as D
from scripts.experimental import tt567_departure_comparison as compare


def fixture():
    z = np.zeros(6)
    W = np.zeros((21, 5))
    W[6:11] = np.eye(5)*.010
    W[-5:] = np.eye(5)*.018
    return z, np.full(6, .08), -np.ones(6), np.ones(6), W


def test_lead_brakes_decaying_motion_without_a_desired_stroke():
    q, step, lo, hi, W = fixture()
    old = q.copy(); old[2] = -.08
    u, act = D.lead(q, old, q, q, step, lo, hi, W)
    assert act['v1'][2] > act['v2'][2] > 0
    assert u[2] < 0
    assert np.count_nonzero(u) == 1
    u, act = D.lead(q, old, q, q, step, lo, hi, W, factor=0.)
    assert np.array_equal(u, q)
    assert np.array_equal(act['actual_delta'], np.zeros(5))


def test_bound_is_on_current_physically_achievable_command():
    q, step, lo, hi, W = fixture()
    r = q.copy(); r[0] = .995
    old = q + .25
    original = D.clip(np.full(6, .8), r, step, lo, hi)
    altered, a = D.lead(q, old, r, original, step, lo, hi, W)
    assert np.linalg.norm(a['inv_wanted']) <= D.EFFORT + 1.e-12
    assert np.max(abs(altered)) <= .8 + 1.e-12
    assert np.all(r + step*altered <= hi + 1.e-12)
    assert np.all(r + step*altered >= lo - 1.e-12)
    assert altered[-1] == original[-1]


def test_no_departure_is_not_zero_departure_and_event_stops_at_next_contact():
    c = dict(time=1., location=[.01, -.05, 0.], racket=[0., 0., 0.])
    a = compare.measure(c,[dict(time=1.1,kind='contact'),
                           dict(time=1.2,kind='separation',collider='learner_racket',velocity=[0., 0., 0.])])
    assert a['velocity'] is None
    assert compare.difference(a,a) == dict(contact_time_delta_ms=0., contact_point_shift_mm=0.,
                                          racket_origin_shift_mm=0., r_relative_contact_shift_mm=0.,
                                          contact_radius_change_mm=0.)
