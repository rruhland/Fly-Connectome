import numpy as np
from scripts.experimental import tt658_report as R
from scripts.experimental.tt4_transfer_trial import _read, _hash

T = R.T


def test_every_native_intervention_matches_public_drive():
    p = _read(T.PLAN)
    bank = T.Bank()
    stats = _read(T.ROOT/"summary.json")
    assert stats["protocol"]==_hash(T.PLAN)
    assert {v["i"] for v in stats["rows"]}==set(p["selected"])
    assert len({v["parent"] for v in stats["rows"]})==24
    for v in stats["rows"]:
        f = T.ROOT/f'case-{v["i"]:02}.json.gz'
        assert v["checksum"]==_hash(f)
        out = _read(f)["out"]
        assert sum(R.verify(bank,k,out[k]) for k in T.ROLES)==v["controls"]
        assert out["early"]["commands"][:10]==out["full"]["commands"][:10]


def test_no_camera_before_first_query_and_outside_interval_keeps_original_command():
    player = T.Player(T.Bank(),"full")
    u = np.arange(6)/10
    q = np.zeros(6)
    for _ in range(20):
        np.testing.assert_array_equal(player(None,None,q,q,q,q,q,u,q),u)
    x = np.array([0.,-.8,.95,0.,-3.7,0.])
    np.testing.assert_array_equal(player(None,x,q,q,q,q,q,u,q),u)
    assert player.trace==[]
