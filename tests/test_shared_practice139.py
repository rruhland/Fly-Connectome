"""The best assignment with hindsight is never the controller."""
from pathlib import Path
import json
import numpy as np
import pytest
from scripts.continual import shared_practice139_screen as screen
from scripts.continual.shared_practice139_screen import train,delivery


def test_room_value_and_complementarity():
    # Equal total utility. The one filling a gap should be valued more.
    competitor=np.array([[[6.,6.],[1.,1.]]])
    options=np.array([[[1.,1.],[6.,6.]],[[6.,6.],[1.,1.]]])
    win= train.advantage(options,competitor)
    assert win[0]>win[1]
    assert np.array_equal(win,train.advantage(options[...,::-1],competitor[...,::-1]))


def test_unknown_motor_shape_fails_before_native_code():
    with pytest.raises(ValueError):
        train.run(None,np.zeros(47),train.PROFILES["regular"])


@pytest.mark.parametrize("name",("regular","middle"))
def test_equal_initial_lesson_and_fixed_bounds(name):
    w,flag,_,checked=train.load(name,set())
    assert w.shape==(7,48)
    assert checked>0 and flag["extend"]
    motors=np.vstack((train.inputs(set())[0],w[1]))
    d=train.study.draw(screen.SEED-2,8,2,True)
    a,u,m=train.run(d,motors,train.PROFILES[name],True)
    assert not m.any()
    assert np.array_equal(a[0,...,13],a[1,...,13])
    cap,delta=train.PROFILES[name]
    assert abs(u[...,23:]).max()<=cap
    act=u[...,0]>0.
    assert abs(u[...,23:][act]-u[...,17:20][act]).max()<=delta
    assert abs(u[...,14:17]+u[...,23:]).max()<=34.


def test_hindsight_is_a_diagnostic():
    d=json.loads(screen.SUMMARY.read_bytes())
    assert d["pins"]==delivery.pins(map(Path,d["pins"]))
    with np.load(screen.TAPE,allow_pickle=False) as f:
        for name in train.PROFILES:
            x=f[name]
            assert x.shape==(13,384,6,24)
            assert (x[...,13]==x[:1,...,13]).all()
            for view,key in ((x,"both"),(x[:7],"initial"),(x[[0,*range(7,13)]],"practiced")):
                value=train.evaluation(view)
                assert value==d["tests"][name]["tests"]["all"][key]
                assert sum(value["counts"])==384
                assert all(a<=b for a,b in zip(value["room"],value["unrestricted"],strict=True))


def test_repeat_uses_new_draws():
    from scripts.continual import shared_practice139_repeat as repeat
    assert repeat.FIRST>train.SEED+3000
    m=json.loads((screen.ROOT/"repeat.json").read_bytes())
    assert m["pins"]==delivery.pins(map(Path,m["pins"]))
    with np.load(screen.ROOT/"repeat.npz",allow_pickle=False) as f:
        for name in train.PROFILES:
            x=f[name]
            assert x.shape==(13,384,6,24)
            assert (x[...,13]==x[:1,...,13]).all()
            assert train.evaluation(x)==m['tests'][name]['tests']['all']['both']
            for key,val in train.decide(x).items():
                if key!="extend":
                    assert val==m['tests'][name]['tests']['all'][key]
