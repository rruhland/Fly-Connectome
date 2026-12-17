import numpy as np
from scripts.continual import early_curve as curve


def test_reversal_breaks_arc():
    packet = [0.,.2,1.,.1,-4.,1.]
    assert curve.curve([packet]*10+[None,packet])[1]==1
    reverse = [*packet[:4],2.,1.]
    assert curve.curve([packet]*10+[reverse,packet])[1]==1
    assert curve.curve([packet]*21)[1]==13


def test_prediction_precedes_update():
    r = dict(first=[.1,1.,.42,1.,-4.,.2],later=[.1,1.,.46,1.,-4.,.2],curve=[.1,0.,.1])
    no_reading = dict(r,later=None)
    a,b = curve.sequence([r],[r,r])
    c,d = curve.sequence([r],[no_reading,r])
    assert a['predictions']==c['predictions']
    assert b['predictions']['cold']!=d['predictions']['cold']
    assert b['predictions']['frozen']==d['predictions']['frozen']
