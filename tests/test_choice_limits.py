import numpy as np
from scripts.continual import choice_limits as study


def test_alternative_requires_actual_command_prefix():
    options = np.array([[1,0],[0,1],[0,0],[1,0]],bool)
    mixed = np.array([0,0,0,1],bool)
    same = np.tile([True,False],(4,1))
    r = study.attribute(np.arange(4),options,mixed,same,np.array([1,2,3,3]))
    assert r['launches']==3
    assert (r['preparation'],r['strike'],r['absent'])==([1],[0],[2])


def test_replay_action_ceilings():
    r = study.report()
    saved = study._read(study.ROOT/'results.json')
    for key in ['results','pins','choose']:
        assert r[key]==saved[key]
    assert r['choose']
    for panel in r['results']['legal']:
        assert not panel['reuse']['new']
