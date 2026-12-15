import json

import numpy as np

from scripts.continual import drop_motion as study


def test_future_commands_only_change_conditional_forecast():
    q = np.zeros((19, 5))
    actions = np.zeros_like(q)
    actions[6] = .1
    limits = np.tile([[.1], [-2.], [2.]], (1, 5))
    memory = study.Memory()

    def run():
        ref = study.references(q[0], actions[:-1], limits)
        return study.replay(memory, q, ref, actions, limits)

    first, _, _ = run()
    actions[7:12] = .2
    second, _, _ = run()
    np.testing.assert_array_equal(first['held'][0], second['held'][0])
    assert not np.array_equal(first['conditional'][0], second['conditional'][0])
    q[7:] = .04
    third, updated, count = run()
    for mode in study.MODES:
        np.testing.assert_array_equal(second[mode][0], third[mode][0])
    assert not memory.store and count == 12
    # The two writes contain starts 1 through 12 exactly once, including the last.
    ref = study.references(q[0], actions[:-1], limits)
    expected = study.Memory()
    expected.observe(study.Stroke(0, False, False, False, 18, q, ref))
    for actual, wanted in zip(updated.matrix(), expected.matrix(), strict=True):
        np.testing.assert_array_equal(actual, wanted)


def test_archived_first_drops():
    saved = json.loads((study.ROOT/'results.json').read_text())
    actual = study.report()
    for report in (actual, saved):
        report.pop('cpu')
    assert actual == saved
    assert saved['transitions'] == 1470
    assert saved['probes'] == 60
    for panel in saved['panels'].values():
        for row in panel['rows']:
            assert row['writes'] == 120 and row['missing'] == 0
            assert row['mixed_table_fits'] == 0 and row['after'] == saved['before']
            for mode in study.MODES:
                carry, frozen, cold, _, fixed, reference, _ = row[mode]['mrad'][0]
                assert carry == frozen and cold == fixed
                assert carry > cold
                np.testing.assert_allclose(reference, fixed, atol=1.e-10)
        for mode in study.MODES:
            assert not panel[mode]['transfer'] and not panel[mode]['online']
