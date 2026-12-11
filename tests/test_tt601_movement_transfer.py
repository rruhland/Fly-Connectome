from scripts.experimental import tt601_movement_transfer as pilot


def test_request_uses_actual_draw_and_stays_on_assigned_side(monkeypatch):
    available = {
        1: (.100, -1.25, 1.05, 3.60),
        11: (.135, -1.25, 1.05, 3.60),
        12: (.065, -1.25, 1.05, 3.60),
        13: (.101, -1.25, 1.05, 3.60),
    }
    monkeypatch.setattr(pilot, 'DRAW', lambda card, leg: available[card['reply_seed']])
    card = {'id': 100, 'reply_seed': 1}
    seeds = [12, 13, 11]
    assert pilot.neighboring_request(card, 2, .035, seeds)['target'] == list(available[11])
    assert pilot.neighboring_request(card, 2, -.035, seeds)['target'] == list(available[12])


def test_realized_perturbation_requires_observed_difference_and_locality():
    center = dict(location=[.05, -.70, .76], velocity=[.4, -3.6, 1.2])

    def status(location, velocity):
        return pilot.perturbation_status(pilot.flight_delta(center, dict(location=location, velocity=velocity)))

    assert status([.051, -.701, .76], [.4, -3.59, 1.2]) == 'no_material_perturbation'
    assert status([.051, -.701, .76], [.4, -3.35, 1.2]) == 'local'
    assert status([.08, -.70, .76], [.4, -3.6, 1.2]) == 'local'
    assert status([.30, -.70, .76], [.4, -3.6, 1.2]) == 'outside_local_neighborhood'
    assert status([.08, -.70, .76], [.4, -5.0, 1.2]) == 'outside_local_neighborhood'


def test_native_prefix_matches_json_archive_of_same_events():
    event = dict(time=1.0, ball=(.1, -.8, .9))
    archive = dict(event, ball=list(event['ball']))
    changed_later_event = dict(time=1.1, ball=(.4, -.8, .9))
    assert pilot.event_prefix([event, changed_later_event], 1.) == pilot.event_prefix([archive], 1.)
    changed_earlier_event = dict(event, ball=(.2, -.8, .9))
    assert pilot.event_prefix([changed_earlier_event], 1.) != pilot.event_prefix([archive], 1.)


def test_credit_requires_same_reached_incoming_and_scorable_physics():
    def arm(legal, exact=True, scorable=True):
        return dict(exact_incoming_and_cut=exact, trial=dict(scorable=scorable, target=dict(legal=legal)))

    assert pilot.compare(dict(legal=False), arm(True)) == 'save'
    assert pilot.compare(dict(legal=True), arm(False)) == 'spoil'
    assert pilot.compare(dict(legal=True), arm(True)) == 'both_paid'
    assert pilot.compare(dict(legal=False), arm(False)) == 'both_fault'
    assert pilot.compare(dict(legal=False), arm(True, exact=False)) == 'unscorable'
    assert pilot.compare(dict(legal=False), arm(True, scorable=False)) == 'unscorable'


def test_long_donor_replay_checks_the_common_scored_horizon():
    recorded = dict(cut={'t': 20}, target={'legal': True, 'next_legal': True},
                    events=['receive', 'pay', 'receive', 'pay', 'winner'], actual_suffix=[1, 2, 3, 4])
    short = dict(recorded, events=recorded['events'][:4], actual_suffix=recorded['actual_suffix'][:3])
    assert pilot.donor_mismatches(short, recorded) == []
    damaged = dict(short, target={'legal': True, 'next_legal': False}, actual_suffix=[1, 2, 0])
    assert pilot.donor_mismatches(damaged, recorded) == ['target', 'actual_suffix']
