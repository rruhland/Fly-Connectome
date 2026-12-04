import numpy as np

from scripts.experimental.tt483_local_servo import Player, Sensor


def test_absent_optics_expire_and_encoder_rate_tracks_actual_motion():
    sensor = Sensor()
    q = np.zeros(6)
    ball = np.array([.2, -.4, .9, 1., -3., 2.])
    seen = sensor.observe(ball, q, q)
    moved = q + .02
    hidden = sensor.observe(None, moved, moved)
    assert np.array_equal(seen[:6], hidden[:6])
    assert np.allclose(hidden[12:17], .5)
    for _ in range(9):
        hidden = sensor.observe(None, moved, moved)
    assert np.array_equal(hidden[:6], np.zeros(6))


def test_live_reference_closes_loop_on_same_observed_example(tmp_path):
    q = np.zeros(6)
    key = Sensor().observe(None, q, q)
    path = tmp_path/"learned.npz"
    np.savez(path, keys=np.tile(key, (24, 1)), actions=np.full((24, 5), .2),
             refs=np.zeros((24, 5)))
    unit = np.ones(6)
    at_reference = Player(path).command(None, q, q, unit, -unit, unit)
    ahead = Player(path).command(None, q, q + .3, unit, -unit, unit)
    assert np.allclose(at_reference[:5], .2)
    assert np.allclose(ahead[:5], .2 - .35*.3)
    assert ahead[-1] == 0
