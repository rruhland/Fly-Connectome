import numpy as np
from scripts.continual import contact_lead as guard,cycle_authority_score as interventions


def test_lead_window_has_no_credit_for_past_contacts():
    events = [(1.,'arm'),(4.,'table'),(6.,'arm'),(11.,'arm')]
    assert guard.intervals(events,4)==('table',None,False)
    assert guard.intervals(events,6)==('table+arm',3,True)
    assert guard.intervals(events,7)==('arm',3,True)
    assert guard.intervals(events,10)==('none',None,False)


def test_frame_and_normal_do_not_change_the_geometry():
    x = np.array([0.,.31,.8,0.,-2.5,0.])
    p = np.array([0.,0.,.77,0.,1.,0.])
    old = np.array([0.,-.004,.77,0.,1.,0.])
    base,d = guard.geometry(x,p,old)
    assert guard.alarms(base,d)[0]
    assert base[0,0]<base[1,0]
    for row in (x,p,old):
        row[:3] += [.2,.2,.2]
    for row in (p,old):
        row[3:] *= -1.
    alt,dist = guard.geometry(x,p,old)
    np.testing.assert_allclose(base,alt,atol=1.e-10)
    assert np.isclose(dist,d)


def test_reconstruct_geometry():
    d,records = guard.report()
    saved = guard._read(guard.ROOT/'results.json')
    assert all(guard.digest(k)==v for k,v in saved['pins'].items())
    assert records==guard._read(guard.ROOT/'rows.json.gz')
    assert d['scores']==saved['scores'] and d['contributions']==saved['contributions']
    assert d['passed']==saved['passed']


def test_reconstruct_conditional_authority():
    assert interventions.report()==guard._read(interventions.ROOT/'results.json')
