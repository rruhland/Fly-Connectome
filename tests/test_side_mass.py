"""CL1793. Area must come from earlier measured descent."""
import json

import numpy as np
import pytest

from scripts.continual import side_mass as reader


def test_measurement_and_prior_are_required():
    assert not reader.consistent(None,20.,1.)
    assert not reader.consistent(dict(area=1.),20.,None)
    assert reader.consistent(dict(area=1.03**2),20.,1.)
    assert not reader.consistent(dict(area=.96**2),20.,1.)


def test_learning_follows_decision(monkeypatch):
    obs = reader.Reader()
    im = np.zeros((180,160,3),dtype=np.uint8)
    for i in range(5):
        obs.read(i*.03,im,[70.,20.,20.])
    obs.read(.15,im,[70.,42.,20.])
    m = dict(center=[70.,71.],area=.95)
    monkeypatch.setattr(reader.side_mix,'locate',lambda *args:m)
    assert obs.read(.18,im,[70.,71.,20.])['area'] is None
    assert obs.read(.21,im,None)['area']==.95
    assert len(obs.history)==7 and len(obs.lessons)==1
    with pytest.raises(ValueError):
        obs.read(.14,im,[70.,100.,20.])


def test_same_eight_losses():
    d = json.loads((reader.ROOT/'results.json').read_bytes())['data']
    assert d['moving']['advance'] and d['rest']['advance']
    assert d['moving']['lost']['recovered']==d['rest']['lost']['recovered']
    assert d['moving']['other_losses']['recovered']==[178423,178424]
    assert d['rest']['other_losses']['recovered']==[178423]
    assert d['moving']['by_frame'][1]['impostors']['right']==2
