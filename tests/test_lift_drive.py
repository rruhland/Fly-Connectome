import numpy as np
from scripts.continual.lift_drive_score import report,job


def test_rate_and_roll_are_separate():
    for x in (-.22,.22):
        poses = [job.target([x,1,.25,0,-3],k,None) for k in job.ROLES]
        (p,v,t),(q,w,u),(r,y,s),(z,b,h) = poses
        np.testing.assert_array_equal(p,r)
        np.testing.assert_array_equal(q,z)
        np.testing.assert_array_equal(v,w)
        np.testing.assert_array_equal(y,b)
        assert np.isclose(q[4]-p[4],-.1*np.sign(x)) and abs(y[0])>abs(v[0])
        assert t==u==s==h


def test_lift_keeps_contacts_without_transferring_wins():
    r = report()
    assert not any(r['passed'].values())
    assert [g['velocity'][1]['raised'] for g in r['high']]==[17,11]
    assert [g['stable']['gained'][1] for g in r['high']]==[4,0]
