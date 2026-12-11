import numpy as np

from scripts.experimental import tt616_retained_shots as T
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_fixed_approaches_and_prior_endpoint_coverage():
    p = _read(T.PLAN)
    d = _read(T.ROOT/"summary.json")
    assert d["protocol"]==_hash(T.PLAN)
    assert p["pre"]==_read(T.fresh.PLAN)["start"]
    assert p["post"]==_read(T.fresh.path("carry",23))["end"]
    assert [c["streak"] for c in p["cases"] if c["order"]==0]==list(range(24))
    for c,r in zip(p["cases"],d["rows"],strict=True):
        assert r["labels"]["then"]==c["legal"] and r["common_ticks"]>0
        assert r["labels"]["pre"]==r["labels"]["post"]
    assert d["passed"] and d["median_max_change"]>0


def test_graded_controller_uses_live_signed_forecast_and_body():
    from types import SimpleNamespace
    model = SimpleNamespace(query=lambda x: np.ones((5,5))*.3)
    readout = T.Readout(model,T.T.Memory("frozen").state())
    q = np.zeros(6)
    u = np.ones(6)*.1
    for i in range(6):
        v = readout(None,np.array([0,-1.,1.,0,-3.,0]),q,q,np.ones(6),-np.ones(6),np.ones(6),u,q)
        np.testing.assert_allclose(v,[.2]*5+[.1])
