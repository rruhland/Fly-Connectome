"""CL1846. Check public decisions, pairing, learning isolation and released evidence."""
import json
from xml.etree import ElementTree

import numpy as np
import pytest

from scripts.continual import return_effect as policy
from scripts.continual import return_effect_score as score
from scripts.continual import return_effect_direction as signed
from scripts.continual import return_effect_diagnostic as diagnostic


def packets():
    return [np.array([0., -.6-.06*k, .92+.025*k, 0., -4., v])
            for k, v in enumerate([-1., -1., -1., -1., 2., 2., 2.])]


def test_causal_bounce():
    p = packets()
    assert policy.observe(p[:-1]) is None
    k, f = policy.observe(p)
    assert k == 6 and f[1] > .78
    np.testing.assert_array_equal(policy.observe(p + [None]*5)[1], f)


@pytest.mark.parametrize('index,field,value', [(6, 1, -1.34), (5, 4, 0.), (6, 2, .77), (5, 5, 0.)])
def test_cutoffs(index, field, value):
    p = packets()
    p[index][field] = value
    assert policy.observe(p) is None


def test_rearm_after_false_rise():
    p = packets()
    p[6][5] = -1.
    assert policy.observe(p) is None
    assert policy.observe(p+packets()[4:])[0] == 9


def test_coasting_packet_is_not_confirmation():
    p = packets()
    v = p[5][3:]
    p[6][3:] = v*(1.-.13*np.linalg.norm(v)/60.)-np.array([0., 0., 9.81/60.])
    assert policy.observe(p) is None


def test_pulse_boundaries():
    u = policy.pulse(46, 9, 18)
    np.testing.assert_array_equal(u[:10], np.zeros((10, 2)))
    np.testing.assert_array_equal(u[18], [1., 0.])
    np.testing.assert_array_equal(np.diff(u[21:], axis=0), np.zeros((25, 2)))


def test_constrained_readout_locks_fixed_coordinates():
    x = policy.bounded(np.eye(4), np.array([2., -2., 5., .2]),
                       np.array([-1., -.4, 0., -1.]), np.array([.3, 1., 0., 1.]))
    np.testing.assert_allclose(x, [.3, -.4, 0., .2])


def test_history_updates_owned_by_each_player():
    ref = np.arange(75).reshape(15, 5)*.01
    h = policy.BodyHistory(policy.tracking.Tracking())
    for k in ('carry', 'reset', 'frozen'):
        h.observe(k, ref+.01, ref)
    m = h.read()
    assert not m['cold'].any() and not m['frozen'].any() and m['carry'].any()
    np.testing.assert_array_equal(m['reset'], m['carry'])
    h.start()
    assert not h.read()['reset'].any() and h.read()['carry'].any()
    with pytest.raises(ValueError):
        h.observe('locked', ref, ref)


def test_omission_groups_by_panel_and_start():
    rows = [dict(panel=p, i=i, j=j, wins=[[0, 1]], hits=[[0, 1]], index=dict(a=1, b=0))
            for p, i, j in [(914, 1, 2), (914, 1, 3), (1102, 1, 1)]]
    assert score.compare(rows, 'a', 'b')['omit'] == 1


def test_teaching_excludes_outside_panel():
    rows = [dict(panel=1, side=-1, wins=[[0, 1, 1]]), dict(panel=2, side=-1, wins=[[1, 0, 0]])]
    assert signed.teach(rows, 1) == {-1: -1, 1: 0}
    assert signed.teach(rows, 2) == {-1: 1, 1: 0}


@pytest.fixture(scope='module')
def trials():
    return signed.read(signed.OUT)['rows']


def test_evidence_reproduces(trials):
    result = json.loads(signed.RESULT.read_bytes())
    assert len(trials) == 408
    for role in signed.ROLES:
        actual = score.compare(trials, role, 'ordinary')
        assert actual == result['groups']['all']['stats'][role]['control']


def test_paired_observations_shared_to_decision(trials):
    for row in trials:
        if row['side']:
            at = row['k']
            for k in (1, 2):
                assert row['tapes'][0][:at] == row['tapes'][k][:at]
                assert row['q'][0][:at+1] == row['q'][k][:at+1]


def test_figure_lists_every_nominal_change(trials):
    svg = diagnostic.render(trials)
    assert svg == diagnostic.FIGURE.read_text()
    ElementTree.fromstring(svg)
    assert svg.count('<rect ') == 1+27*sum(len(r['wins']) == 9 for r in trials)


def test_complete_game_awards_and_first_change():
    from scripts.continual import return_effect_games_score as check
    result = json.loads(check.RESULT.read_bytes())
    data = check.read(check.OUT)
    ordinary = check.read(check.BASE)['games']
    assert data['stop'][0] == result['n'] == len(result['pairs'])
    for i, detail in enumerate(result['pairs']):
        b = ordinary[i]
        a = check.read(check.ROOT/f'branch-{i}.json.gz') if str(i) in data['branches'] else b
        check.audit.judge(a)
        check.audit.judge(b)
        assert a['returns'] == result['candidate']['scores'][i]
        for key, value in check.audit.compare(a, b).items():
            assert detail[key] == value
    assert result['contrast'] == check.audit.summarize(result['pairs'])
