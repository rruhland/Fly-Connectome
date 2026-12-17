import numpy as np
from scripts.continual import packet_revision as skill


def test_gain_uses_past_only():
    r = dict(f=np.zeros(6),later=np.ones(6),weight=.5,delta=np.full(6,2.))
    a,b = skill.schedule([r,r],.125)
    assert a['gain']==0. and .99<b['gain']<1.
    assert a['factors'][-1]==b['factors'][-1]==.0625
    assert b['factors'][5]==-b['factors'][1]


def test_four_command_prefix_and_catch_up(monkeypatch):
    u = np.full((46,5),.1)
    monkeypatch.setattr(skill.motor,'recall',lambda *args:u*2.)
    changed = skill.revise((),np.ones(7),u,np.ones(6),1.)
    np.testing.assert_array_equal(changed[:4],u[:4])
    np.testing.assert_allclose(changed[:8].sum(0),2.*u[:8].sum(0))
    np.testing.assert_array_equal(changed[8:],2.*u[8:])
