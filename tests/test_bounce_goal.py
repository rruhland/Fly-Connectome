from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_goal import Goal


def player():
    p = SimpleNamespace(axis=np.array([0.,0.,1.]),center=np.zeros(3),
                        tick=0,effect=np.array([[-.05],[-.5]]))
    def update(packet):
        p.cue = packet[2][None,:].copy()
    p.update = update
    return p


def test_one_update_per_arrival():
    p = player()
    original = p.effect
    memory = Goal(p)
    for tick, arrival in [(1,15.),(3,16.),(19,35.),(21,36.)]:
        p.tick = tick
        p.update((arrival,[.02,.0],np.array([0.,0.,-1.])))
    assert len(memory.updates)==1
    assert p.effect[0,0] < -.05 and original[0,0] == -.05
    assert p.cue[0,0] > 0 and p.cue[0,2] == -1.
    assert p.effect[1,0] == -.5


def test_height_goal_changes_drive_without_steering():
    gains = []
    for target in (.08,.24):
        p = player()
        g = Goal(p,target=target,direction=False)
        for tick in (1,25):
            p.tick = tick
            p.update((tick+5,[.03,.01],np.array([0.,0.,-1.7])))
        assert p.cue[0,0] == 0.
        gains.append(g.gain)
    assert gains[0] < 1 < gains[1]
    with pytest.raises(ValueError):
        Goal(player(),target=-.1)
