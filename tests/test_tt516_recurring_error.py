import numpy as np

from scripts.experimental import tt516_practice_corpus as stock
from scripts.experimental import tt516_practice_plan as plan
from scripts.experimental import tt516_tilt_trials as trial


def row(i, kind='short', alt=1, same=True, powered=True, amount=.08, out=None, parent=None):
    return dict(id=i if parent is None else parent, leg=0, key=f'stock/{i}', kind=kind,
                comparisons=[dict(amount=amount, same_incoming=same, stock=float(kind=='legal'),
                                  alt=alt, alt_power=powered, command_delta=.30, public_departure_delta=out)])


def test_physical_course_gate_requires_real_exact_gain_or_multiple_directional_effects():
    assert trial.gate([row(1, same=False)]) == []
    assert trial.gate([row(1, powered=False)]) == []
    assert trial.gate([row(1)]) == [.08]
    assert trial.gate([row(1), row(2, kind='legal', alt=0), row(3, kind='legal', alt=0)]) == []
    growth = [row(i, alt=0, powered=False, out=[0., .21, .04]) for i in range(1, 4)]
    assert trial.gate(growth[:2]) == []
    assert trial.gate(growth) == [.08]
    assert trial.gate([row(1, amount=trial.NEG)]) == []


def test_score_credit_retains_a_legal_winner_without_an_opponent_answer():
    assert plan.grade(dict(near_contact=True), dict(legal=True, reward=1., powered=False), 'long_past_endline') == 'legal'
    assert plan.grade(dict(near_contact=True), dict(legal=False, reward=0.), 'own_half') == 'short'
    assert plan.grade(dict(near_contact=True), dict(legal=False, reward=0.), 'long_past_endline') == 'long'
    assert plan.grade(dict(near_contact=False), dict(legal=False, reward=0.), 'own_half') == 'other'
    assert plan.grade(dict(near_contact=False), dict(legal=False, reward=None), 'own_half') == 'unresolved'


def test_optical_zero_motion_not_a_simulated_hit_or_imputed_speed():
    d = stock.obs_departure([(k, np.array([0., -1.-.02*k, 1., 0., -2., 0.]))
                             for k in range(0, 12, 2)], 0, 12)
    assert d['status'] == 'no_confirmed_outward'
    assert d['v'] is None
    assert d['crossings'] == [None, None]


def test_stock_majority_can_override_biased_repair_count():
    from scripts.experimental import tt516_tilt_learning as readout

    key = [0.] * 4
    donors = [dict(id=i, kind='short', key=key, amount=.04, gain=1.) for i in (1, 2, 3)]
    donors.extend(dict(id=i, kind='legal', key=key, amount=.04, gain=-1.) for i in (4, 5))
    model = dict(doses=[.04], rows=donors,
                 prior=dict(frequencies=[.84, .11, .02, .03], local_beats_constant=False))
    action, notes = readout.choose(model, key)
    assert action == 0.
    assert notes[0]['signed_net'] < 0
    assert notes[0]['repair_parents'] == 3
