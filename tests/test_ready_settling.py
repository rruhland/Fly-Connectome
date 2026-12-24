import json
import numpy as np
from scripts.continual import ready_settling as study


def test_reversal_and_later_motion():
    q=np.zeros((16,5))
    q[4:6,1]=.25
    q[6:,1]=-.25
    x=study.measure(q,np.zeros((16,3)),q[-1])
    assert x['quiet']==3 and x['renewed'] and x['later']==.25
    assert x['turns']==[0,1,0,0,0] and x['peak']==[.5,0.,0.]
    assert x['last']==5 and x['offset']==0. and x['excess']==.5


def test_direction_sensitive_stress():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(v==d[k] for k,v in study.scores(d['rows']).items())
    assert len(d['rows'])==16*2*3*2
    x=[v for v in d['rows'] if v.get('renewed')]
    assert len(x)==1 and x[0]['seed']==82807 and x[0]['sign']!=x[0]['original']
    assert x[0]['phase']=='play' and x[0]['later']>.46
