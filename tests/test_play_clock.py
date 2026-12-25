import numpy as np

from scripts.continual import play_clock as study


def test_delay_and_processing_cutoff_remove_unavailable_frames():
    trace = [dict(encoder=[0.,0.,0.],obs=dict(now=i/30,frames=[[i/30-.01,[0,0,70]]])) for i in range(4)]
    times,z,frames = study.observe(trace,6,2/30,.005)
    assert len(times)==3 and len(frames)==2
    assert frames[-1][0]+.005<=times[-1]
    assert study.read((times,z,frames),47,np.zeros(8),[[0.]])['learned']==47


def test_response_is_identifiable_for_both_delay_directions():
    t = np.arange(72)/30
    z = 10*np.cos(t*20)
    def sample(age):
        return t,z,[(v,[300.,320.-np.interp(v-.001*age,t,z),76.]) for v in t]
    taps = study.learn(sample(50),50)
    np.testing.assert_allclose(taps,0.,atol=1.e-10)
    for age in (32,65):
        assert study.read(sample(age),50,taps,[[0.]])['learned']==age


def test_both_replays_preserve_attempts():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['data']).items())
    for rows in d['data'].values():
        assert len(rows)==52
        assert all(a['end']==b['start'] for a,b in zip(rows,rows[1:]) if b['j'])
