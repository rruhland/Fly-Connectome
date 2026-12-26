import json

import numpy as np

from scripts.continual import local_drive as model, local_drive_score as score


def test_saturation_and_partition_of_unity():
    i, w = model.basis(np.array([-1., 0., .3, 1.]), np.array([-5., 0., .6, 4.]))
    assert i.min() == 0 and i.max() == model.SIZE-1
    np.testing.assert_allclose(w.sum(-1), 1.)
    assert (w >= 0.).all()
    left = model.basis(np.zeros(5), np.full(5, 3.))
    right = model.basis(np.zeros(5), np.full(5, 100.))
    np.testing.assert_array_equal(left, right)


def test_fresh_lesson_once_reset_and_wrong_joint():
    response = model.Response(np.zeros((5, model.SIZE)), -np.ones(5), np.ones(5), np.ones(5))
    player = model.Player(response, np.zeros((2, 5, 8, 5)))
    player.start()
    prefix = np.zeros((3, 5))
    prefix[-1, 1] = .4
    player.observe(prefix, np.zeros_like(prefix))
    before = player.online.table.copy()
    assert before[1].sum() > 0 and (np.delete(before, 1, 0) == 0.).all()
    assert np.array_equal(player.exchanged.table[2], before[1])
    player.observe(prefix, np.zeros_like(prefix))
    result = player.predict(prefix, np.zeros_like(prefix), np.zeros((3, 4, 5)))
    assert np.array_equal(result['online'][0], result['online'][2])
    player.start()
    assert np.array_equal(player.online.table, before)
    assert not player.reset.table.any() and not response.table.any()


def test_intervention_cannot_change_earlier_prediction():
    response = model.Response(np.tile(np.arange(model.SIZE)*.01, (5, 1)),
                              -np.ones(5), np.ones(5), np.ones(5))
    commands = np.zeros((3, 4, 5))
    commands[1, 2, 0] = .7
    q = response.predict(np.zeros((2, 5)), commands)
    assert np.array_equal(q[0, :3], q[1, :3])
    assert q[0, 3, 0] != q[1, 3, 0]


def test_protected_choice_and_saved_summary():
    changes = np.zeros((4, 2, 3))
    changes[0, :, 0] = .08
    changes[1, :, 0] = .12
    changes[1, 1, 1] = .51
    assert model.choose(changes)[:2] == (1, 2)
    changes[0, 1, 2] = -4.
    assert model.choose(changes)[:2] == (0, 2)
    data = json.loads((score.ROOT/'results.json').read_text())
    assert score.evaluate_score(data['rows'], data['blocks']) == data['summary']
    assert all(score.archive.digest(p) == pin for p, pin in data['pins'].items())
    assert not data['summary']['passes']
