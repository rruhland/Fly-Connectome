import json

import numpy as np

from scripts.continual import coordinated as study


def test_all_probe_and_shift_controls_and_decisions():
    expected = json.loads((study.ROOT/'results.json').read_text())
    assert json.loads(json.dumps(study.report())) == expected
    assert not expected['teacher_pass'] and not expected['transfer_pass']
    assert expected['ensembles']['later']['inverse']['union']['paired'] == 4
    assert expected['exploratory_speed']['fast']['inverse']['union']['nominal'] == 0


def test_prestep_velocity_and_contact_geometry():
    data = study.combine('probes')
    m, a = data['motion'], data['approach']
    n = a[..., 7:10]
    relative = m[..., :3]-a[..., 4:7]
    height = np.sum(relative*n, axis=-1, keepdims=True)
    offset = relative - n*height
    surface = offset + n*np.copysign(.006, height)
    np.testing.assert_allclose(m[..., 6:9], m[..., 12:]+np.cross(m[..., 9:12], surface), atol=1e-10)
    np.testing.assert_allclose(study.contact(data)[..., :3], offset, atol=1e-10)


def test_shuffled_effort_and_command_limits():
    data = study.combine('coordinated')
    moves = study.practice()
    rows = study.source.load()[0]
    from scripts.continual.response_screen import read
    for i, r in enumerate(rows):
        np.testing.assert_array_equal(np.sort(moves[i, 1:13], axis=2), np.sort(moves[i, 13:], axis=2))
        p = read(study.Path(r['file']))['points'][r['point']]
        start = p['windows'][r['leg']]['t']-8
        tape = np.pad(np.asarray(p['actions'][start:start+40])[:, :5], ((0, r['padded']), (0, 0)))
        tapes = study.coordinated(tape, r, i)
        assert abs(tapes).max() <= .8
        np.testing.assert_allclose(np.linalg.norm(tapes-tape, axis=(1, 2)), data['effort'][i])
        assert np.all(tapes[:, :8-r['cue_lead']] == tape[:8-r['cue_lead']])
        assert np.all(tapes[:, 17:] == tape[17:])


def test_transfer_uses_no_later_outcomes_and_empty_memory_means_no_change():
    x = np.random.default_rng(5).normal(size=(61, 10))
    moves = study.practice()[:25, :13]
    nn, chosen, changes = study.remember(x, moves, np.zeros((25, 13), bool))
    assert max(nn) < 25 and not chosen.any() and not changes.any()
    original = nn[0]
    x[26:] = 1000
    assert study.remember(x, moves, np.ones((25, 13), bool))[0][0] == original
