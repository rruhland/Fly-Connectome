"""CL1473. Check timing boundaries, motion, archived scores and source pins."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import desk_bandwidth as d


def test_sustained_readback_uses_selection_and_rejects_gaps():
    t = np.array([0., 33., 66., 99., 132.])
    u = np.array([0., -1., -1., -1., -1.])
    q = np.array([0., 1., 1., .7, .6])
    assert d.response(t, u, q) == 66
    assert d.response(t, u, np.array([0., 1., 1., .7, .8])) is None
    assert d.response(t, -u, q) is None
    assert d.response(t+np.array([0, 0, 0, 0, 30]), u, q) is None


def test_contact_interpolation_and_dead_time():
    q = np.arange(16)[:, None]*np.ones((1, 5))*1.5
    hit = d.contact(q, 10.5)
    np.testing.assert_allclose(hit['delta_deg'], 15.75)
    np.testing.assert_allclose(hit['last_deg']['2'], 3.)
    feasible = d.reach([dict(contact=hit)])
    assert [b['all100'] for b in feasible.values()] == [1, 1, 0, 0]
    with pytest.raises(ValueError):
        d.at(q, 15.01)


def test_no_serve_score_or_double_credit():
    def event(kind, time):
        return dict(kind=kind, time=time, side=1)
    e = [event('legal_return', .25), event('contact', .6), event('legal_return', .9),
         event('legal_return', 1.), event('contact', 1.5)]
    assert d.events(dict(events=e, opening_count=4, closing_count=5)) == [
        dict(time=.6, paid=True), dict(time=1.5, paid=False)]


def test_held_now_but_not_on_intervening_step():
    t = np.arange(9)*1000/60
    q = np.array([0, 0, 0, .4, .4, .2, .2, 0, 0])[:, None]
    ref = np.array([0., 1., 1., 1., 1., 1., 1., 1., 2.])[:, None]
    h, = d.holds(t, q, ref, 2, ['shoulder'])
    assert h['outside_deg'] == pytest.approx(.4)
    assert h['travel_deg'] == pytest.approx(.8)
    ref[4] = 2.
    assert list(d.holds(t, q, ref, 2, ['shoulder'])) == []


def test_two_increment_cap_and_hidden_midpoint():
    ref = np.array([0, 3., 5., 8., 5.])[:, None]*np.ones((1, 5))
    envelope = {k: dict(peak33_dps={'maximum': np.ones(3)*100}) for k in ('reference', 'encoder')}
    b = d.blocks(ref, ref*0, envelope)
    assert b['single']['any_axis'] == 1
    assert b['reference']['outside'] == 1
    assert b['encoder']['outside'] == 0
    np.testing.assert_allclose(b['midpoint_error_deg'], 3.)


def test_roster_hardware_and_pins():
    data = json.loads((d.ROOT/'results.json').read_text())
    for p, digest in data['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == digest
    desk, pins = d.read_source()
    assert pins == data['recordings']
    r8 = desk['R8']
    assert (r8['reads'], r8['writes']) == (205, 161)
    assert sum(r['held_intervals'] for r in r8['rows']) == 72
    assert sum(sum(r['held_moving_axes']) for r in r8['rows']) == 34
    turns = [(r['id'], h['interval'], h['wrote']) for r in r8['rows'] for h in r['reversals'] if h['held']]
    assert turns == [(51, 8, True), (52, 8, False), (56, 23, False)]
    for name, counts in [('CL1426', [2, 2, 8, 8, 1, 4, 3, 1]), ('CL651', [2, 4, 0, 2, 1, 1, 1, 3]),
                         ('CL909', [4, 8, 3, 2, 9, 18])]:
        panel = data['table'][name]
        assert [sum(r['paid'] for r in panel['rows'] if r['game'] == g)
                for g in range(len(counts))] == counts
        assert panel['failures']['requests'] == len(counts)
        assert panel['legal']['encoder']['outside_first100'][2] == sum(counts)


def test_irregular_speeds_and_current_read_precedes_selection():
    t = np.array([0., 30., 70., 100.])
    q = np.zeros((4, 3))
    ref = np.array([0., -1., -2., -2.])[:, None]*np.ones((1, 3))
    m = d.motion(t, q, ref, 1)
    np.testing.assert_allclose(m['reference']['peak33_dps'], 1000/30)
    np.testing.assert_allclose(m['reference']['peak100_dps'], 20.)
    np.testing.assert_allclose(m['encoder']['peak33_dps'], 0.)
    with pytest.raises(ValueError):
        d.motion(t[::-1], q, ref, 1)


def test_recovery_after_reentry_and_without_future_read():
    q = np.array([0., 2., 0., 1.2, .8, .3, 8.])[:, None]*np.ones((1, 5))
    w = d.recovery_window(q, np.zeros_like(q), 1, 5)
    assert w['spare_ms'] == pytest.approx(1000/60)
    assert w['final_error_deg'] == .3
    np.testing.assert_allclose(w['delta_deg'], -1.7)
