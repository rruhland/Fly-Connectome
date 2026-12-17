import numpy as np
from scripts.continual import live_timing_score as score


def test_contrasts_and_hidden_queue():
    d = score._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    for k,v in d['pairs'].items():
        a,b = k.split('_')
        assert score.pair(d['stats'][a]['scores'],d['stats'][b]['scores'])==v
    assert score.assess(d['pairs'])==d['decision']
    for i,k in enumerate(score.ROLES):
        g = score._read(score.ROOT/k/f'live-{i}.json.gz')['games']
        assert len(g)==16 and len(d['updates'][k]['entries'])==16+sum(r['returns'] for r in g)
        for j,r in enumerate(g):
            for p in r['points']:
                gain,lag,_ = score.SETTINGS[j//4]
                assert p['gain']==gain
                expected = np.pad(p['issued'],((lag,0),(0,0)))[:len(p['issued'])]
                np.testing.assert_array_equal(expected,np.array(p['actions'])[:,:5])
