import json
import numpy as np
from scripts.continual import contact_authority as study


def test_speed_envelope_includes_position_and_pitch_limits():
    t=np.array([[1.,0,0]])
    s=np.array([[.1,0,0]])
    bound=study.room.LIMIT
    unconstrained,narrow=study.envelope(t,s,np.array([bound,0,0]),np.zeros((1,3)),.3,1.5)
    assert abs(unconstrained-.3)<1e-8 and narrow is None
    best,near=study.envelope(t,s,np.zeros(3),np.zeros((1,3)),.1,-.9)
    assert abs(best-.1-.1*study.room.TICK*8)<1e-9
    assert abs(near-.11)<1e-9


def test_closed_form_normal_speed():
    v=study.needed(dict(speed=.15,outgoing=[0,0,1.]),[0,0,.9],.7,.16)
    assert np.isclose((1.+.9*1.7*(v-.15))**2/19.62,.16)


def test_score_includes_every_contact():
    data=json.loads((study.ROOT/'results.json').read_text())
    assert data['scores']==study.results(data['records'])
    assert len(data['records'])==139*3
    for r in data['records']:
        assert r['best']+1e-7>=r['actual']
        assert r['narrow'] is None or r['best']+1e-7>=r['narrow']
