"""Pure invariants and immutable real-camera receipts for observer budget TT139."""

from scripts.experimental.tt139_exact_retina import SameExposureWide
from scripts.experimental.tt139_observer_profile import ROOT, SOURCE
from scripts.experimental.tt139_public_duty import rest
from scripts.experimental.tt4_transfer_trial import _hash, _read


class Camera:
    def __init__(self):
        self.calls = 0

    def capture(self):
        self.calls += 1
        return object()


def test_reuse_only_one_exact_public_acquisition():
    camera = Camera()
    time = [0.]
    cache = SameExposureWide(camera, lambda: time[0])
    first = cache.capture()
    assert cache.capture() is first
    assert camera.calls == 1
    time[0] = .5 / 60
    second = cache.capture()
    assert second is not first
    assert cache.capture() is second
    assert (cache.renders, cache.hits, camera.calls) == (2, 2, 2)
    # A new point can restart its physical clock, and must not inherit RGB.
    cache.reset()
    time[0] = 0.
    assert cache.capture() is not first
    assert (cache.renders, cache.hits, camera.calls) == (1, 0, 3)


def test_outbound_pause_is_public_conservative_and_strict():
    def pv(y, vy):
        return [0., y, .45, 0., vy, -.3]

    assert not rest(None)
    assert not rest(pv(-.35, -6.))
    assert not rest(pv(-.35, 1.10))
    assert not rest(pv(.50, 6.))
    assert not rest(pv(-1.60, 6.))
    assert rest(pv(-.35, 1.11))
    assert not rest(pv(float('nan'), 6.))


def test_archived_exact_reuse_preserved_rgb_and_fit():
    data = _read(ROOT / 'prefix-parity.json')
    assert data['source'] == _hash(SOURCE)
    assert data['complete']
    assert {r['id'] for r in data['rows']} == {9060, 14442, 5335}
    exposures = wide_hits = 0
    for row in data['rows']:
        c = row['comparisons']
        for k, v in c.items():
            if 'differ' in k or k.startswith('archived_'):
                assert v == 0, k
        assert row['fit']['same-wide_different'] == 0
        original, cached = (row['stats'][k] for k in ('reference', 'same-wide'))
        assert original['exposes'] == cached['exposes']
        assert original['wide_requests'] == cached['wide_requests']
        assert original['wide_physical'] - cached['wide_physical'] == cached['wide_hits']
        exposures += cached['exposes']
        wide_hits += cached['wide_hits']
    assert (exposures, wide_hits) == (735, 143)


def test_outbound_candidate_is_optimistic_when_it_reuses_old_rgb():
    data = _read(ROOT / 'public-duty-screen.json')
    total = data['pooled']
    assert data['source'] == _hash(SOURCE)
    assert total['searched'] == 278
    assert total['fallback_changed_at_search'] == 0
    assert total.get('nonidentical_dense_at_search', 0) == 0
    assert total['potentially_omitted'] == 4174
    assert 'not deployment evidence' in data['scope']


def test_physical_duty_screen_is_close_but_not_exact():
    data = _read(ROOT / 'public-duty-held.json')
    assert data['protocol'] == _hash(ROOT / 'public-duty-held.protocol.json')
    assert data['complete'] and data['screen_pass']
    cards = data['rows']
    assert {r['id'] for r in cards} == {7398, 13344, 14429, 10762}
    assert all(r['counts']['support_changes'] == r['counts']['out_of_band'] == 0 for r in cards)
    assert sum(r['omitted'] for r in cards) == 392
    assert sum(r['counts']['searches'] for r in cards) == 28
    assert sum(r['counts']['changed_dense'] for r in cards) == 14


def test_whole_physical_point_preserved_all_motor_commands_and_estimates():
    data = _read(ROOT / 'whole-point.json.gz')
    assert data['protocol'] == _hash(ROOT / 'whole-point.protocol.json')
    assert data['id'] == 9060 and data['complete_natural']
    assert data['actor_controls'] == data['source_controls'] == 392
    assert data['sensor_stats']['camera_calls'] == 784
    assert data['wide_hits'] == 106 and data['own_returns'] == 3
    assert all(data['verification'].values())


def test_faster_outbound_mode_is_a_different_policy_on_both_actual_pairs():
    data = _read(ROOT / 'duty-games.json.gz')
    assert data['protocol'] == _hash(ROOT / 'duty-games.protocol.json')
    assert data['complete']
    facts = [(11809, 176, 2, 24, 1468), (10053, 84, 4, 7, 530)]
    assert len(data['rows']) == len(facts)
    for r, (card, tick, ordinary, duty, omitted) in zip(data['rows'], facts, strict=True):
        assert r['id'] == card
        a, b = (r['arms'][k] for k in ('reference', 'coalesced-event-driven'))
        x, y = a['tape'], b['tape']
        assert a['complete_natural'] and b['complete_natural']
        assert (x['score']['learner'], y['score']['learner']) == (ordinary, duty)
        assert x['actions'][:tick] == y['actions'][:tick]
        assert x['actions'][tick] != y['actions'][tick]
        assert r['comparison']['first_control_change'] == tick
        assert not r['comparison']['tapes_equal']['actions']
        assert r['comparison']['tapes_equal']['memory']
        assert a['omitted'] == 0 and b['omitted'] == omitted
        assert b['sensor']['camera_calls'] + b['omitted'] in range(2 * len(y['actions']) - 1, 2 * len(y['actions']) + 2)
        assert y['runtime_cpu_s'] / len(y['actions']) < x['runtime_cpu_s'] / len(x['actions'])
