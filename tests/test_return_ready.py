import json
import numpy as np
from scripts.continual import return_ready as recovery


def test_current_command_is_unavailable_when_declaring():
    zero=[0.]*5
    r=[dict(encoder=zero,issued=zero) for _ in range(31)]
    assert recovery.declare(r,zero)==dict(near=4,quiet=5,deadline=30)
    r[5]['issued']=[1.]*5
    assert recovery.declare(r,zero)['quiet']==5
    r[4]['issued']=[1.]*5
    assert recovery.declare(r,zero)['quiet']==11


def test_round_trip_vibration_with_no_endpoint_drift():
    t=np.linspace(0,.1,67)
    path=np.zeros((len(t),3))
    path[:,2]=.0012*np.sin(20*np.pi*t)
    x=recovery.check(0,t,path)
    assert x['flag'] and x['mm']>1. and x['path']>4.


def test_failed_readiness_rule_and_replication():
    d=json.loads((recovery.ROOT/'results.json').read_text())
    for k,v in recovery.grade(d['rows']).items():
        assert d[k]==v
    assert not d['passed'] and not d['coordinated']
    assert d['counts']['eligible']==24
    for s in d['scores'].values():
        assert s['calls']['deadline']['accepted']
        assert not s['calls']['near']['accepted'] and not s['calls']['quiet']['accepted']
