import numpy as np
import pytest

from scripts.continual import joint_echo as actor


def inputs(n):
    x = np.zeros((n,35))
    x[:,0] = 4.
    x[:,4::11] = 2.4
    x[:,5::11] = -2.56
    return x


def test_only_past_issued_changes_can_enter():
    rates = np.arange(42).reshape(14,3)
    h = actor.history(rates,20)
    assert h.shape == (20,3,8)
    assert not h[0].any()
    np.testing.assert_array_equal(h[11],rates[3:11][::-1].T)
    np.testing.assert_array_equal(h[17,:,3],rates[-1])
    assert not h[17,:,:3].any()
    rates[9:] = -1000
    np.testing.assert_array_equal(actor.history(rates,10),h[:10])


def test_readout_preserves_limits_and_prefix():
    rng = np.random.default_rng(1922)
    x = inputs(26)
    w = rng.normal(size=(4,actor.SIZE))
    u = actor.control(x,7.1,w)
    assert np.all(u[:,:10] == x[:10])
    assert np.all(u[:,:,:2] == x[:,:2])
    np.testing.assert_array_equal(u[:,:13],actor.control(x[:13],7.1,w))
    assert np.all(u[:,11:,12::11]==actor.MARKER)
    assert (x[:,12::11]==0).all()


def test_borrow_reads_the_specified_lag():
    x = inputs(21)
    v = np.arange(63).reshape(21,3)
    w = np.zeros((2,actor.SIZE))
    w[1,-3] = 1.
    y = actor.control(x,6.,w,v)
    np.testing.assert_array_equal(y[0],x)
    np.testing.assert_array_equal(y[1,9:,2::11],v[3:15])
    assert (y[:,:,12::11]==0).all()


@pytest.mark.parametrize("h",[np.inf,np.nan])
def test_invalid_forecasts_rejected(h):
    with pytest.raises(ValueError):
        actor.control(inputs(20),h,np.zeros((1,actor.SIZE)))


def test_mismatched_motor_rejected():
    x = inputs(20)
    x[-1,4] = 0.
    with pytest.raises(ValueError):
        actor.control(x,4.,np.zeros((1,actor.SIZE)))
    with pytest.raises(ValueError):
        actor.inject("unrelated motor")


def archive(name):
    import gzip
    import json
    from pathlib import Path
    with gzip.open(Path("artifacts/cl1922_joint_echo")/(name+".json.gz"),"rt") as stream:
        return json.load(stream)


def test_no_borrowed_rate_before_its_time_and_no_same_offer():
    result = archive("results")
    for rows in result["rows"].values():
        for r in rows:
            assert r["seed"]!=r["donor"]
            k = r["first_allowed"]
            for role in ("live","erase","borrow","time"):
                assert r["base"]["pitch"][:k]==r[role]["pitch"][:k]
                assert min(r[role]["shifts"])==r[role]["floor"]


def test_hindsight_five_and_held_transfer_are_distinct():
    data = archive("diagnostic")
    selected = next(r for r in data["rows"] if r["seed"]==191604)
    assert selected["live"]["shifts"]==[5]*13
    transferred = {r["seed"] for r in data["transfer"][-48:]
                   if max(s["floor"] for s in r["scores"])>=4}
    assert transferred=={191606}


def test_late_cue_precedes_every_changed_write():
    data = archive("late")
    j,d,k = data["chosen"]
    assert (j,d,k)==(1,1,1.15)
    for group in data["data"].values():
        for row,index in zip(group["rows"],group["indices"]["learned"],strict=True):
            assert all(first is None or first>=row["observed"] for first in row["first"])
            assert index==(j if row["v"]>=k else 0)
    row = next(r for r in data["data"]["transfer"]["rows"] if r["panel"]=="speed" and r["seed"]==191606)
    assert row["usable"][j]==[3,9,15]
    assert row["strong"][j]==4
    assert row["v"]<k
