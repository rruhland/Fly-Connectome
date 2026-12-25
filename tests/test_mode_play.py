import numpy as np
from scripts.continual import mode_play_score as study


def test_causal_kernel_reconstructs_arbitrary_motion():
    t = np.arange(30)/30
    z = np.cos(t*4)+.12*np.sin(t*15)
    for response in [dict(gain=.7,w=20,d=5),dict(gain=.2,w=7.5,d=3)]:
        observed = study.fit.signal(t,z,t,response['w'],response['d'])*response['gain']
        kernel = study.run.kernel(response)
        np.testing.assert_allclose(np.convolve(np.diff(z,prepend=z[0]),kernel)[:len(t)],observed,atol=1.e-9)


def test_own_and_rotated_responses():
    d = study.load(study.ROOT/'results.json',set())
    for g,m in enumerate(d['modes']):
        assert m['local']==d['modes'][(g+2)%4]['swapped']
        assert m['local']!=m['swapped']
    x = study.grade(d['groups'],d['waits'],d['holds'])
    assert all(v==d[k] for k,v in x.items())
    assert all(len(d['groups'][k])==48 and len(d['waits'][k])==4 for k in study.ALL)
