import numpy as np
from scripts.continual import rival_damping as motor, rival_damping_score as audit


def test_causal():
    step = np.full(5,.08666666666666667)
    limits=np.array([step,np.full(5,-1.6),np.full(5,1.6)])
    for mode in ("brake","filter","hard"):
        def evaluate(track):
            return motor.prepare(mode,np.zeros(5),np.array([1.58,0.,0.,0.,0.]),limits,
                                 np.array([.8,0.,0.,0.,0.]),20,track,1)
        track = [None]*6+[[.17,1.10,.95,.03,-2.8,1.50]]*14
        full,q = evaluate(track)
        assert np.max(abs(full))<=.65
        for i in range(len(track)):
            prefix,_=evaluate(track[:i])
            np.testing.assert_array_equal(prefix,full[:len(prefix)])
        np.testing.assert_allclose([1.58,0.,0.,0.,0.]+step*full.sum(0),q,rtol=0.,atol=1.e-11)
        assert np.max(abs(q))<=1.6


def test_physical_reissue():
    data=audit.assess()
    stored=audit.history.read(audit.ROOT/"results.json.gz")
    for x in (data,stored):
        x.pop("cpu")
    assert data==stored and data["passed"]
    for key,amount in (("practice",63),("transfer",47)):
        for a in data[key].values():
            assert a["paired"]==amount and a["rejected"]==0
        x=data[key]["filter"]
        assert x["grades"]["nominal"]["gained"]==x["grades"]["nominal"]["lost"]==0
        assert x["motion"]["measured"]["rapid_rate"]>data[key]["original"]["motion"]["measured"]["rapid_rate"]
