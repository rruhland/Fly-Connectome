from unittest.mock import patch
from scripts.continual import live_impulse as j, live_impulse_score as score


def test_first_usable_and_restart():
    for role in j.ROLES:
        c = j.Calibration(None,None,role)
        for value in (None,0.,-.08,.16):
            with patch.object(j.sensor,'observe',return_value={'estimate':value}):
                c.receive([],0,[])
            assert c.amount == (0. if role=='zero' or not value else -.12)
        c.start()
        assert c.amount==(-.12 if role=='carry' else 0.)


def test_prefix_replay():
    r = score.report()
    assert r==j._read(j.ROOT/'results.json')
    assert all(v['passed'] for v in r['criteria'].values())
    assert r['criteria']['reset']['gained']==4
    assert r['panels']['carry']['total']==23
    assert r['panels']['reset']['outcomes']['opponent_miss']==1
