import numpy as np

from scripts.continual import release_dynamics as model


def test_three_step_fit_uses_only_completed_exchanges():
    rng = np.random.default_rng(931)
    q, u = rng.normal(size=(2, 20, 3))
    writes = [True]*20
    def replay():
        return model.replay(q, u, writes, dict(carry=model.Forecast(), receipt=model.Forecast(True)))
    a = replay()
    u[9:] += 1.
    q[10:] -= 1.
    writes[10:] = [False]*10
    b = replay()
    for i in range(10):
        for k in a[i]:
            np.testing.assert_array_equal(a[i][k], b[i][k])
    assert not np.allclose(a[10]['carry'], b[10]['carry'])


def test_scores_match_recorded_holds_and_keep_failures_visible():
    d = model.load(model.ROOT/'results.json', set())
    old = model.load(model.previous.ROOT/'results.json.gz', set())
    assert d['sha'] == old['sha']
    for k, v in model.grade(d['rows']).items():
        assert d[k] == v
    all_rows = d['stats']['all']
    assert all_rows['n'] == 37 and d['stats']['first']['n'] == 9
    for k in ('table', 'commands', 'still'):
        assert all_rows['result'][k] == old['stats']['real']['pending']['result'][k]
    assert d['update'] and not d['passed']
