from pathlib import Path
import numpy as np
from scripts.continual import motor_dictionary_score as score

learn = score.fit.learn


def test_pair_labels_and_timing():
    basis = np.stack(list(learn.variants()))
    np.testing.assert_allclose((basis[1::2]-basis[::2]).reshape(25,25),.4*np.eye(25))
    np.testing.assert_array_equal(basis[1::2]+basis[::2],np.tile(2*np.eye(5),(25,1,1)))
    x = np.arange(46*5).reshape(46,5)
    key = learn.key(x)
    x[33:] *= -1
    np.testing.assert_array_equal(learn.key(x+1),key)


def test_learned_inverse():
    rng = np.random.default_rng(390)
    ref = np.zeros((46,5))
    matrix = rng.standard_normal((25,46,5))*100
    examples = np.stack([np.tensordot((v-np.eye(5)).ravel(),matrix,axes=1) for v in learn.variants()])
    model = learn.Dictionary(ref,examples)
    test = rng.standard_normal((5,5))*.1
    np.testing.assert_allclose(model.read(np.tensordot(test.ravel(),matrix,axes=1)),np.eye(5)+test,atol=1.e-5)


def test_calibration_checks_and_pins():
    for name in ['fit.json.gz','results.json']:
        d = score._read(score.ROOT/name)
        assert all(score.digest(k)==v for k,v in d['pins'].items())
    assert score.assess(d['groups'])==d['passed']
    for i,g in enumerate(d['groups']):
        slot = f'case-{i}.json.gz'
        new,prior = [score._read(root/slot)['rows'] for root in (score.ROOT,score.job.ROOT)]
        assert g==score.compare(new,prior)
        for v in g.values():
            assert v['legal']+len(v['saved'])-len(v['lost'])==g['primary']['legal']
