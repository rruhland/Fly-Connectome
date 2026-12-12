import numpy as np

from scripts.experimental import tt636_exploration as C


def test_exploration_is_reproducible_and_initially_centered():
    f = np.ones(22)/np.sqrt(22)
    m = C.Memory("carry")
    for key in (np.ones(21),np.zeros(21),np.arange(21)):
        assert m.decide(key,f)==C.Memory("random").decide(key,f)
        gain,e = m.decide(key,f)
        assert e["sign"] in (-1,1)
        assert gain==.5+C.AMPLITUDE*e["sign"]
        assert C.Memory("frozen").decide(key,f)[0]==.5


def test_paired_sign_credit_and_snapshot():
    f = np.ones(22)/np.sqrt(22)
    for sign in (1,-1):
        for legal in (False,True):
            m = C.Memory("carry")
            m.update(dict(feature=f.tolist(),sign=sign),legal)
            assert np.sign(f@m.w)==(sign if legal else -sign)
            assert C.Memory("carry",m.state()).state()==m.state()


def test_fixed_exploration_never_updates():
    m = C.Memory("random")
    before = m.state()
    m.update(dict(feature=np.ones(22).tolist(),sign=1),False)
    assert m.state()==before


def test_no_double_credit_and_full_audit():
    from scripts.experimental.tt4_transfer_trial import _read, _hash
    s = _read(C.ROOT/"summary.json")
    assert s["protocol"]==_hash(C.PLAN)
    for role in C.ROLES:
        r = s["results"][role]
        assert len(r["scores"])==24
        assert r["offers"]==r["total"]+24
        assert r["events"]["arm_fault"]==24
        assert r["exploration"]["decisions"]==r["offers"]
        if role!="frozen":
            assert r["exploration"]["plus"]+r["exploration"]["minus"]==r["offers"]
    winner = s["results"]["carry"]
    w = _read(C.ROOT/f'witness-{winner["scores"].index(winner["best"]):02}.json.gz')
    assert w["returns"]==winner["best"] and all(p["clearance"]["clear"] for p in w["points"])
