import numpy as np

from scripts.experimental import tt277_innovation_echo as echo, tt277_trust_rates as rates
from scripts.experimental.tt4_transfer_trial import _read


def public(label):
    return _read(echo.ROOT / (label + '-public.json.gz'))


def test_two_through_flights_have_no_attributed_departure():
    for label in ('scout-01', 'scout-06'):
        effect = echo.observe(public(label))
        assert effect['kind'] == 'observed_through_flight'
        assert 'outbound' not in effect
        assert effect['max_late_innovation_m'] < echo.DEVIATION_M


def test_backward_and_nearly_sideways_departures_are_not_censored():
    backwards = echo.observe(public('scout-03'))
    sideways = echo.observe(public('scout-07'))
    short = echo.observe(public('scout-02'))
    for effect in (backwards, sideways, short):
        assert effect['kind'] == 'observed_deflection'
        assert effect['available_s'] > effect['time_s']
        assert effect['body_gap_m'] <= echo.BODY_M
        assert effect['post_photos'] >= 2
    assert backwards['outbound'][1] < -1.4
    assert abs(sideways['outbound'][1]) < .15 and sideways['outbound'][0] > 4.
    assert .3 < short['outbound'][1] < 1.


def test_local_map_uses_only_separated_observed_contrasts():
    receipt = _read(echo.OUTPUT)
    assert receipt['passes']
    assert len(receipt['contrasts']) == 2
    assert all(row['qualified'] and row['interval_gap_mps'] > .23
               for row in receipt['contrasts'])
    fit = rates.proposals()
    assert fit['rank'] == np.linalg.matrix_rank(fit['rate_differences']) == 2
    for proposal in fit['proposals']:
        assert proposal['optical_boundary_loss_m'] < fit['anchor_cost']
        assert proposal['estimated_departure'][1] > fit['anchor_outbound'][1] - rates.FORWARD_BUDGET


def test_additive_control_is_continuous_at_stock_and_respects_existing_limits():
    u = np.array([.75, -.79, .1, .5, -.1, .02])
    args = (4, np.zeros(6), np.zeros(6), np.zeros(6))
    d = np.array([.11, -.11, .11, -.11, .11])
    assert np.array_equal(rates.action(u, 0. * d, *args), u)
    assert np.allclose(rates.action(u, 1.e-7 * d, *args), u, atol=1.2e-8, rtol=0.)
    applied = rates.action(u, d, *args)
    assert applied[0] == .8 and applied[1] == -.8
    assert applied[-1] == u[-1]
    assert np.max(np.abs(applied[:5] - u[:5])) <= .110000001


def test_native_single_rescue_is_an_edge_winner_not_a_continuation():
    out = _read(echo.ROOT / 'native-results.json')
    assert out['policy_confirmed'] is None and out['held'] == []
    assert all(r['same_ball'] and r['issued_ticks'] == 9 for r in out['training'])
    assert [r['paid'] for r in out['training']] == [False, True, False]
    assert not any(r['answered'] for r in out['training'])
    rows = _read(echo.ROOT / 'physical-proof.json')['rows']
    assert len({r['arrival_sha256'] for r in rows}) == 1
    assert all(r['proof']['clearance']['penetration_samples'] == 0 for r in rows)
    assert rows[2]['terminal_event']['winner'] == 1
    assert rows[2]['native_legal_landing'][0] > .75
