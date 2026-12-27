"""CL1816. Keep the entire held history outside motor selection."""
from pathlib import Path

import numpy as np

from scripts.continual import next_advantage as trial
from scripts.continual import next_advantage_fit as scoring


def test_limited_and_paired():
    a = trial.offsets()
    assert a.shape==(97,8,3)
    np.testing.assert_array_equal(a[49:],-a[1:49])
    np.testing.assert_allclose(abs(a[1:]).max(axis=(1,2)),4.)
    out = trial.apply(np.ones((8,33)),np.eye(8),a)
    np.testing.assert_allclose(out[:,:,2::11],1+a)
    assert np.all(np.delete(out,[2,13,24],axis=2)==1.)


def test_no_access_to_held_outcome():
    rng = np.random.default_rng(95)
    x,z = rng.normal(size=(2,48,6))
    y = rng.normal(size=(48,97))
    for g in range(8):
        ref = scoring.predict(g,x,z,y)
        alt = y.copy()
        alt[6*g:6*g+6] += 500.
        alt[::6] += 200.
        result = scoring.predict(g,x,z,alt)
        for k in ref:
            np.testing.assert_array_equal(result[k],ref[k])


def test_features_only_take_earlier_evidence():
    x = trial.pair.read(trial.cross.ROOT/'results.json.gz')['inputs']
    a,b,ids = scoring.features(x)
    for i,j in enumerate(ids):
        if j is None:
            assert not b[i].any()
        else:
            assert i//6==j//6 and j<i
            np.testing.assert_array_equal(b[i,:4],x[j]['error'])
        np.testing.assert_array_equal(a[i],x[i]['key'])


def test_history_recovery_and_bound():
    d = trial.pair.read(trial.ROOT/'results.json.gz')
    assert trial.src.pins(list(map(Path,d['pins'])))==d['pins']
    data = [r for g in range(8) for r in trial.pair.read(trial.ROOT/f'scan-{g}.json.gz')['rows']]
    assert not any(data[10]['changed']) and not any(data[10]['nominal'])
    assert [r['i'] for r in d['chosen']]==[i for i in range(48) if i%6]
    x = trial.pair.read(trial.cross.ROOT/'results.json.gz')['inputs']
    assert d['chosen']==scoring.decisions(data,x)
    assert scoring.report(data,d['chosen'])==d['stats']
    for result in d['stats'].values():
        assert result['n']<=d['caps']['all']['best']
        assert result['n']==result['repeat']+result['change']+result['restore']
        assert result['floor']<=result['n'] and result['strong']<=result['high']
