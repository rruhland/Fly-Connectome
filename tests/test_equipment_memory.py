import numpy as np
from scripts.continual import equipment_memory as e


def test_schedule_and_revisit():
    ids = [1,1,2,3,4,4,5,6,6]
    assert e.schedule(ids).tolist()==[0,0,0,1,1,1,2,2,2]


def test_decide_before_score():
    prob = np.eye(3)*.7+.1
    stream = np.zeros((15,3),bool)
    q,p = e.play(prob,stream,list(range(15)),'carry')
    stream[:] = True
    stream[np.arange(10),q[:10]] = False
    other,prior = e.play(prob,stream,list(range(15)),'carry')
    np.testing.assert_array_equal(q[:11],other[:11])
    np.testing.assert_allclose(p[:11],prior[:11])
    np.testing.assert_allclose(np.sum(prior,axis=1),1.)
    assert p[11]!=prior[11]


def test_informed_labels_forbidden():
    with np.testing.assert_raises(AssertionError):
        e.play(np.eye(3),np.ones((1,3)),[1],'carry',[1])


def test_memory_replay():
    d = e.report()
    assert d==e._read(e.ROOT/'results.json')
    assert not any(d['criteria'].values())
    for panel in d['totals'].values():
        for row in panel.values():
            assert row['stable']==panel['frozen']['stable']+row['added']-row['lost']
