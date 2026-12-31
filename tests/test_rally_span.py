import json
import numpy as np
import pytest

from scripts.continual import rally_span as span


def test_orientation_and_units():
    a = np.array([[.1,.2,.3,-3.,-4.,0.,5.,12.,0.]])
    b = span.measure(a)
    assert b[0,:4].tolist()==[5.,13.,3.,0.]
    assert b[0,6:9].tolist()==[.2,.1,.3]
    np.testing.assert_array_equal(span.measure(a*([-1.,-1.,1.]*3)),b)


def test_release_order():
    x = span.prior.read(span.prior.path("original",0))
    first,later,arm = span.separation(x["game"])
    assert len(first)==1 and len(later)==2 and len(arm)==3
    assert all(a[4]<0. for a in first+later)
    p = x["game"]["points"][0]
    e = next(k for k in p["events"] if k.get("collider")=="rival_racket" and k["kind"]=="separation")
    assert first[0][2]==e["ball"][2]-.76


def test_dataset_integrity(tmp_path):
    p = tmp_path/"data"
    p.write_text("[]")
    with pytest.raises(ValueError):
        span.audit(p)


def test_aggregate():
    x = json.loads((span.ROOT/"summary.json").read_text())
    assert all(span.prior.digest(p)==v for p,v in x["pins"].items())
    assert x["tables"]["incoming"]["n"]==11999
    assert x["tables"]["later"]["n"]==130 and x["coverage"]["later"]["above"]["spin"]>.53
    if span.PUBLIC.exists():
        x.pop("cpu")
        assert json.loads(json.dumps(span.audit()))==x
