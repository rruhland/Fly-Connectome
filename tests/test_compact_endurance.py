import pytest

from scripts.continual import compact_endurance as e


def test_follow_up_all_32_and_stop_rules():
    r = e.report()
    assert r == e.read(e.ROOT/'results.json')
    assert r['updates'] and not r['ramp_over_fixed']
    assert r['continued'] == 23 and r['commands'] - r['extra'] == 7832
    for name, panel in r['panels'].items():
        assert sum(len(a) for a in r['rows'][name].values()) == 16
        assert panel['ramp']['thirties'] == panel['three']['thirties'] == 4
        assert panel['static']['thirties'] == panel['static']['survivors'] == 0
        for reps in r['rows'][name].values():
            assert all(x['count'] == x['score'] for x in reps)


def test_continuation_requires_exact_prefix_and_no_updates_for_blocked_control():
    name = 'native-2-static.json.gz'
    a, b = [e.read(root/name) for root in (e.s.ROOT, e.ROOT)]
    assert e.receipt(a, b)['extra'] == 75
    with pytest.raises(AssertionError):
        e.receipt(a, b | {'final':b['final'] | {'trials':1}})
    b['trial']['actions'][7][0] += 1e-6
    with pytest.raises(AssertionError):
        e.receipt(a, b)


def test_no_second_chance_for_losses():
    name = 'shift-3-table.json.gz'
    a, b = [e.read(root/name) for root in (e.s.ROOT, e.ROOT)]
    assert e.receipt(a, b)['extra'] == 0
    b['trial']['reason'] = 'modified'
    with pytest.raises(AssertionError):
        e.receipt(a, b)
