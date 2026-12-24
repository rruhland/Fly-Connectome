import json
import numpy as np
from scripts.continual import fixed_receipts as study


def test_observation_precedes_held_target():
    u=np.zeros((12,5))
    u[2:,1]=1.
    q=np.zeros_like(u)
    q[:,1]=[0.,0.,.1,.8,1.1,.96,.82,1.2,1.2,1.2,1.2,1.2]
    row=study.motion(q,u,3)
    assert row['intervals']==[0,8,0,0,0]
    assert row['turns']==[0,2,0,0,0]
    np.testing.assert_allclose([row['held'][1],row['early'],row['late']],[.96,.58,.38])
    assert 'early' not in study.motion(q,u,6)


def test_clock_and_stress_specific_reversals():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert len(d['rows'])==4*28*3 and d['scores']==study.summarize(d['rows'])
    for role,views in d['scores'].items():
        assert views['observed']['n']==24 and views['waits']['n']==4
        assert all(v['matched']==20 for k,v in views.items() if k!='waits')
        assert views['waits']['moving']==0
        assert len({v['intervals'] for k,v in views.items() if k!='waits'})==1
    a=d['scores']['departure']
    assert [a[k]['reversed'] for k in ('quiet','positive','negative')]==[3,10,10]
