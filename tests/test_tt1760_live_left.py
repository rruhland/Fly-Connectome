import sys
from types import SimpleNamespace
from unittest.mock import patch


limit = sys.getrecursionlimit()
try:
    sys.setrecursionlimit(max(limit, 4000))
    from scripts.experimental import tt1760_live_left as live
    from scripts.experimental.tt4_transfer_trial import _hash, _read
finally:
    sys.setrecursionlimit(limit)


def test_depth_stage_uses_the_original_fallback_when_unqualified():
    fallback = object()
    player = SimpleNamespace(requests=[{'leg': 1}])

    def guide(ordinary, leg, attempts):
        def decide(*args):
            attempts.append({'qualified': 3})
            return fallback, {'original': True}
        return decide

    def deep(staged, ordinary, leg, attempts):
        def decide(*args):
            attempts.append({'qualified': 2})
            return None, {}
        return decide

    with patch.object(live.pressure, 'staged', guide), patch.object(live.depth, 'prioritized', deep):
        stroke, note = live.choose(player, [-.41], None, None, 2., False)
    assert stroke is fallback and note == {'original': True}
    assert player.requests[0]['left_search'] == [dict(time_s=2., guide=[{'qualified': 3}],
                                                    depth=[{'qualified': 2}], selected=None)]


def test_complete_games_are_signed_and_each_earned_shot_is_counted():
    for panel in live.BASES:
        folder = live.ROOT / panel
        report = _read(folder / 'summary.json')
        assert report['protocol'] == _hash(live.verify_plan(panel))
        assert report['replay_rows'] == _hash(folder / 'signed.json.gz')
        for value in report['results'].values():
            replies, awards = value['answers']
            assert awards == value['stats']['total']
            assert replies == value['bounce']['earned'][1]
            assert len(value['stats']['scores']) == 12
            assert value['signed_controls'] > 0
        assert report['results']['targeted']['replay_sha256'] == _hash(folder / 'replay/prior.json')
        for r in report['visits']:
            if r['meets_matched_gate']:
                assert r['matched'] and r['joint'] and r['physical_wing']
