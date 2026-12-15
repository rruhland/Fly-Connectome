import numpy as np
from scripts.continual.impact_readout import flight,labels,ROOT,_read
from scripts.continual.impact_readout_score import report


def test_flight_and_order():
    x = np.array([.4,3.,1.])
    packets = [(i+12,[0,0,0,*flight(x,(i+2)/60-.01)]) for i in range(5)]
    target,_ = labels(10,0,packets)
    np.testing.assert_allclose(target[:2],[x,x],atol=.005)
    np.testing.assert_array_equal(target[2],packets[-1][1][3:])
    for bad in (packets[:-1],packets[:4]+[packets[3]],packets[:4]+[(50,None)],
                packets[:4]+[(16,[0]*6)],packets[:4]+[(50,packets[-1][1])]):
        y,_ = labels(10,0,bad)
        assert np.isnan(y[1:]).all() and np.isfinite(y[0]).all()


def test_censored_contacts():
    r = report()
    assert r==_read(ROOT/'results.json') and r['passed']
    a = r['groups']['all']
    assert a['legal'][3]==246 and a['fault'][3]==54 and a['miss'][3]==0
    assert a['common']==300 and a['n']==422
