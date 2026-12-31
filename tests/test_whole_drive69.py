import numpy as np
import pytest

from scripts.continual import whole_drive69_screen as screen
from scripts.continual.whole_drive69_screen import train,source,bank


def test_censored_target_does_not_force_a_flattened_drive():
    x=np.arange(1.,13.)[:,None]
    y=np.minimum(3.*x[:,0],8.)
    rng=np.ones(len(y))
    result=source.fit.censored(x,y,rng,-8.*rng,8.*rng)
    ls=np.linalg.lstsq(3.7*x,y,rcond=None)[0]
    assert ls[0]<result[0]<1.
    with pytest.raises(ValueError):
        source.fit.censored(x,10.*y,rng,-8.*rng,8.*rng)


def test_acquisition_rows_and_public_features():
    with np.load(source.LOGS) as z:
        assert len(z["x"])==41
        assert (z["meta"][:,3]>=2).all()
        assert (z["confidence"]>0).sum()==1366
        assert (z["low"]<=z["y"]).all() and (z["high"]>=z["y"]).all()
        assert np.abs(z["x"]).max()<=2.
        with np.load(train.ARC) as p:
            k=int(p["selected"][0])
            a=source.fit.regress(p["weights"][k:k+1,:18],
                **{j:z[j] for j in ("x","y","low","high","confidence")})
            np.testing.assert_allclose(a[0],p["weights"][k],atol=1.e-9)


def test_report_displaced_trials_and_best_room():
    x=np.zeros((3,2,bank.OUT))
    y=x.copy()
    x[1,:,1]=3
    y[2,1,1]=2
    d=screen.compare(x,y)
    assert d[1]==dict(gain=2,lost=1,net=1,omit=-1)
    assert d[2]==dict(gain=2,lost=0,net=2,omit=0)


def test_causal_mechanical_paths_and_no_late_intervention():
    draw=train.draw(2069310,6,2)
    w=screen.read()["demo"]
    r,tape,last=bank.run(draw,w,"carry",True)
    assert source.screen.replay(w,"carry",tape[0],last[0])>0
    fixed=bank.run(draw,w,"reset",True)[1]
    np.testing.assert_array_equal(fixed[:,:,0],tape[:,:,0])
    assert np.abs(tape[...,12:15]+tape[...,20:23]).max()<=34
    assert np.abs(tape[...,20:23]).max()<=8
    assert not (tape[...,20:23][tape[...,0]==0]).any()
    assert np.isfinite(train.fitness(r,tape)).all()
