import json
import numpy as np
import pytest

from scripts.continual import velocity_window as body
from scripts.continual.velocity_window_score import decision


def test_causal_index_and_one_tick_read():
    np.testing.assert_array_equal(body.window(20.), np.arange(17,22))
    q = np.zeros((40,5))
    q[1:,0] = np.cumsum(np.arange(39)/60)
    np.testing.assert_allclose(body.rates(q,np.eye(5)[0],20.),np.arange(17,22))
    assert body.rates(q[:21],np.eye(5)[0],20.) is None
    with pytest.raises(ValueError):
        body.window(2.)


def test_no_error_no_intervention_and_degenerate_controls():
    filters = np.zeros((5,body.LENGTH))
    filters[:,0] = 1.
    limits = np.array([[.1]*5,[-2]*5,[2]*5])
    rate = np.linspace(-.7,.7,46*5).reshape(46,5)
    terminal = np.arange(5)*.01
    y = body.movements(rate,terminal,20,limits,filters)
    np.testing.assert_array_equal(y[0],rate)
    assert abs(y).max()<=.8
    np.testing.assert_array_equal(y[1],y[2])
    np.testing.assert_array_equal(y[1],y[3])
    rate[body.window(20)] = terminal/.1
    np.testing.assert_allclose(body.correct(rate,terminal,20,limits,filters),rate,atol=1.e-12)


def test_learned_donor_reproducible_and_reject_overlap():
    import gzip
    saved = json.loads((body.ROOT/'branches.json').read_text())
    w,n = body.learn({r['id'] for r in saved['rows']})
    np.testing.assert_allclose(w,saved['w'],rtol=0,atol=1e-10)
    assert n==saved['n']
    point = json.loads(gzip.decompress(body.trial.SOURCE.read_bytes()))['games'][0]['points'][0]
    with pytest.raises(AssertionError):
        body.learn({point['card']['id']})


def test_paired_results_gate_counts_motion_and_displacements():
    result = json.loads((body.ROOT/'results.json').read_text())
    d = decision(result['stats'])
    assert d==result['gate'] and all(d.values())==result['passed']
    for panel in result['stats'].values():
        a,b = panel['prior'],panel['axis']
        c = b['against']['prior']
        assert b['legal']-a['legal']==len(c['saved'])-len(c['lost'])
        assert b['stable']-a['stable']==len(b['robust_gains'])-len(b['robust_losses'])
