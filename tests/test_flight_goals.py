import numpy as np
from scripts.continual import exit_audit_score as audit,flight_goals as goal,flight_goals_score as score


def test_deflection_does_not_relabel_past_free_flight():
    segment = [(tick,[0.,tick*.05,1.,0.,3.,-tick/10]) for tick in range(10)]
    a,v = goal.segment(segment)
    b,w = goal.segment(segment+[(10,[0.,.50,1.,0.,3.,2.])])
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(v,w)
    assert goal.segment(segment[:6]) is None


def test_untrained_memory_and_gravity():
    start = np.array([0.,-1.6,1.1])
    dest = np.array([0.,.5,.8])
    cold = goal.velocity(start,dest,.6,goal.Memory().read())
    np.testing.assert_array_equal(cold,(dest-start)/.6)
    assert goal.velocity(start,dest,.6,'gravity')[2]>cold[2]


def test_flight_direction_and_net():
    p = np.tile([0.,-1.5,1.1],(3,1))
    v = np.array([[.6,4.,2.],[-.6,4.,2.],[.6,4.,-2.]])
    np.testing.assert_array_equal(audit.flight(p,v),[1,-1,0])


def test_archived_contact_and_flight():
    assert audit.report()==audit._read(audit.ROOT/'results.json')
    result = score.report()
    result.pop('cpu')
    archived = score._read(score.ROOT/'results.json')
    archived.pop('cpu')
    assert result==archived
