import numpy as np
import pytest

from scripts.continual import load_memory as m


def stream():
    rng = np.random.default_rng(187)
    x = rng.normal(size=(2,50,5,4))
    y = np.zeros((2,50,5),bool)
    y[0,:,0] = y[1,:,1] = True
    return m.Experience(x,y),rng.normal(size=(16,5,4)),rng.random((16,5))<.5,np.arange(16)//2


def test_quantized_observations():
    x = np.zeros((1,8,5))
    np.testing.assert_array_equal(m.features(x,x),m.features(x+.49*2*np.pi/4096,x))
    assert m.features(x,x).shape==(1,115)


def test_play_reads_only_past_played_feedback():
    model,x,y,launch = stream()
    actions,state,obs = m.play(model,x,y,launch,'carry')
    assert len(set(actions))==2
    for i in range(len(x)):
        new_x,new_y = x.copy(),y.copy()
        new_x[i:] *= -100
        new_y[i:] ^= True
        a,b,_ = m.play(model,new_x,new_y,launch,'carry')
        np.testing.assert_array_equal(a[:i+1],actions[:i+1])
        np.testing.assert_array_equal(b[:i+1],state[:i+1])
    unplayed = actions[:,None]!=np.arange(5)
    x[unplayed] *= -100
    y[unplayed] ^= True
    for current,old in zip(m.play(model,x,y,launch,'carry'),(actions,state,obs)):
        np.testing.assert_array_equal(current,old)


def test_no_label_or_stress_feedback():
    model,x,y,launch = stream()
    with pytest.raises(AssertionError):
        m.play(model,x,y,launch,'carry',np.ones(len(x),int))
    x,y = [np.resize(a,(2,33,*a.shape[1:])) for a in (x,y)]
    cases = [m.evaluate(model,x,y,p,np.arange(33),False) for p in (y,np.zeros_like(y))]
    for role in m.ROLES:
        assert cases[0]['methods'][role]['actions']==cases[1]['methods'][role]['actions']


def test_launch_reset_and_sign_controls():
    model,x,y,launch = stream()
    _,reset,_ = m.play(model,x,y,launch,'reset')
    np.testing.assert_array_equal(reset[::2],0.)
    for role,win in [('wins',False),('faults',True)]:
        _,state,_ = m.play(model,x,np.full_like(y,win),launch,role)
        np.testing.assert_array_equal(state,0.)


def test_reproduction():
    result = m.report()
    assert result==m.read(m.ROOT/'results.json')
    a,b = result['streams']
    assert sum(a['block'].count(i) for i in range(3))==61
    assert [a['block'].count(i) for i in range(3)]==[17,29,15]
    np.testing.assert_array_equal(np.add(a['labels'],b['labels']),1)
    assert result['room'] and not result['advance']
