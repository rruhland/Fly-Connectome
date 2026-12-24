import json
import numpy as np
from scripts.continual import return_motion as testbed


def test_one_second_requires_continuous_settling():
    q=np.zeros((46,5))
    q[32,4]=.36
    x=testbed.stability(q,q,np.zeros(5))
    assert x['at30'] and not x['sustained'] and x['false_ready']
    assert x['stable']==37


def test_replay_unbroken_and_all_losses():
    d=json.loads((testbed.ROOT/'results.json').read_text())
    assert d['direct'] and d['coordinated']
    assert testbed.grade(d['rows'])['groups']==d['groups']
    assert len(d['rows'])==4*(19+21)
    for k in ('reset','online'):
        assert sum(d['counts'][k].values())==32
    for seed in (80317,80318,80321,80325):
        r={v['mode']:v for v in d['rows'] if v['seed']==seed and v['role']=='online'}
        assert not r['hold']['local']['sustained'] and r['coordinated']['local']['sustained']
    with testbed.study.panel(),testbed.ready.study.optics(2),testbed.sim.play.engine('return_motion') as engine:
        r=next(v for v in testbed.sim.play.read(testbed.ready.path('online',2)) if v['seed']==80317)
        for mode in ('hold','coordinated'):
            out=testbed.replay(r,mode,engine)
            assert testbed.measure(r,mode,out) in d['rows']


def test_clearance_is_separate():
    for key,expected in [('held','held'),('open','open'),('miss','miss'),('permitted','permitted')]:
        t=dict(offer=None if key=='held' else 0,end=None if key=='open' else 'edge',
               trace=[dict(started=key!='miss',stopped=False)])
        assert testbed.status(t)==expected
