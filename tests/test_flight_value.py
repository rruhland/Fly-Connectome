import numpy as np
import pytest
from scripts.continual import flight_value as model, flight_value_score as score


def test_prefix_stops_at_entry():
    for k,i in (("change",0),("original",4),("varied",2)):
        a, = score.pair.read(score.donor(k,i))
        b, = score.pair.read(score.folder(k,i)/f"active-{i}.json.gz")
        when = score.proof.study.entry(a)
        def stream(r):
            for t in r["trace"][16:16+when]:
                sample = {n:t[n] for n in ("i","obs","started","stopped","choice","effect","encoder")}
                yield sample
            raise AssertionError("Read after action")
        records = [score.read_until(score.optical.key(r),stream(r)) for r in (a,b)]
        assert all(t==when for t,x in records)
        np.testing.assert_array_equal(records[0][1],records[1][1])


def test_order_and_action_credit():
    seen = []
    a = model.Memory([],"cold")
    def earned(k):
        seen.append(k)
        return 0
    x = np.zeros(16)
    assert a.step(x,earned)[0]=="landing"
    assert seen==["landing"]
    assert a.step(x,earned)[0]=="join"
    assert seen==list(model.ACTIONS)
    assert a.step(None,earned)==("landing",None)
    assert len(seen)==2


def test_no_feedback_does_not_imply_failure():
    a = model.Memory([])
    a.step(np.zeros(16),lambda k:None)
    assert len(a.entries)==0


def test_frozen_and_ready_feature_boundaries():
    x = np.ones(16)
    practice = [(x,"landing",0),(x,"join",3)]
    a = model.Memory(practice,"frozen")
    b = model.Memory(practice,"ready")
    assert a.step(x,lambda _:1/0)[0]=="join"
    y = x.copy()
    y[6:] = -5.
    np.testing.assert_array_equal(b.predict(x),b.predict(y))
    assert a.predict(y)[1]<a.predict(x)[1]
    assert len(practice)==2


def test_refuses_bad_data():
    with pytest.raises(ValueError):
        model.Memory([],"hidden")
    with pytest.raises(ValueError):
        model.features(np.zeros(6),[0]*3,np.zeros(3),np.nan,(0,10,1),0)


def test_exact_transfer_split_and_choice_replay():
    d = score.pair.read(score.RESULT)
    items = d["observations"]
    assert d["training"]==44 and len(items)==96
    assert all("choice" not in t for t in items[:48])
    records = [(t["context"],a,y) for t in items[:48] if t["context"] is not None
               for a,y in t["visible"].items() if y is not None]
    assert len(records)==44
    for i,t in enumerate(items[48:]):
        if i%4==0:
            m = model.Memory(records)
        a,p = m.step(t["context"],t["visible"].__getitem__)
        assert a==t["choice"]["online"]
        if p is not None:
            np.testing.assert_allclose(p,t["estimate"]["online"])
    both = d["stats"]["both"]
    assert [both[k]["n"] for k in ("online","frozen","ready","join","ceiling")]==[74,74,84,88,90]
