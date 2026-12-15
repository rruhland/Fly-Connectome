import numpy as np
from scripts.continual.flex_drive_score import job,report


def test_only_flex_rates_change():
    moves = [job.target([.2,1,.25,0,-3],k,None) for k in job.ROLES]
    for (p,v,t),(q,w,u) in zip(moves[:2],moves[2:]):
        np.testing.assert_array_equal(p,q)
        assert v[0]==w[0] and t==u and v[4]==w[4]
        assert (w[1:4]>v[1:4]).all()


def test_stop_loss_of_contact():
    r = report()
    assert not any(r['passed'].values())
    assert [g['checks']['flex']['contacts'][2] for g in r['groups']]==[1,3]
    assert [g['all']['stable']['extra'] for g in r['groups']]==[0,0]
