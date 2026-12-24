import json
from hashlib import sha256
import numpy as np
from scripts.continual import ready_clock_control as study

clock=study.clock


def test_uninformative_hold_and_carried_state():
    c=clock.Clock(np.array([1.,1.,1.]),[[0.]])
    steady=[(t/30,[100.,100.,20.,80.]) for t in range(-7,28)]
    u=np.zeros((30,3))
    z=c.observe(steady,steady,u)
    assert abs(z['local']-50.)<1.e-10
    assert abs(z['carry']-50.)<1.e-10
    c.logp=-.5*((clock.GRID-35.)/2.)**2
    c.logp-=clock.logsumexp(c.logp)
    mean=np.exp(c.logp)@clock.GRID
    z=c.observe([],[],u)
    assert abs(z['carry']-(mean+50.)/2)<1.e-10


def test_timestamped_reproduction_and_order():
    d=json.loads(study.CALIBRATION.read_text())
    assert d['sha256']==sha256(clock.SOURCE.read_bytes()).hexdigest()
    rows=clock.calibrate()
    for x,y in zip(rows,d['rows'],strict=True):
        assert x['seed']==y['seed']
        for k in ('local','carry','rigid','shifted','continued','p'):
            np.testing.assert_allclose(x[k],y[k],rtol=0,atol=1.e-10)
    assert clock.grade(rows)['passed']==dict(local=True,carry=True)
    assert sum(r['wait'] for r in rows)==6 and len(rows)==24
    assert abs(rows[0]['local']-rows[0]['carry'])<1.e-10
    assert any(abs(t['carry']-t['local'])>1. for t in rows[1:])


def test_outcomes():
    d=json.loads((study.ROOT/'results.json').read_text())
    cal=json.loads(study.CALIBRATION.read_text())
    assert all(sha256(clock.Path(k).read_bytes()).hexdigest()==v for k,v in d['hashes'].items())
    assert all(v==d[k] for k,v in study.grade(d['groups'],d['waits'],cal['scores']['release']).items())
    for role in study.ROLES:
        assert len(d['waits'][role])==6 and len(d['groups'][role])==18
        assert [r['gate'] for r in d['groups'][role]]==[r['gate'] for r in d['groups']['body']]
