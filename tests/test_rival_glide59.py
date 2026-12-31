import numpy as np

from scripts.continual import rival_glide59 as m, rival_glide59_score as score


def test_transfer_offset_and_endpoint_rate():
    old=np.zeros((46,5))
    new=np.full((46,5),.16)
    v=m.handover(old,new,24)
    np.testing.assert_array_equal(v[:4],old[:4])
    np.testing.assert_allclose(v[:22].sum(axis=0),new[:22].sum(axis=0))
    np.testing.assert_array_equal(v[22:],new[22:])


def test_no_late_rate_difference_and_guarded_width():
    q=np.ones((46,5))*.8
    assert m.handover(q,q.copy(),30) is q
    y=m.handover(q,-q,10.)
    assert abs(y).max()<=.8
    f=np.array([.13,1.,.44,.1,-3.7,.5])
    assert m.trust(f,f)==0.
    assert m.trust(f,f-[0.,0.,.11,0.,0.,0.])==1.
    assert not m.valid(f,-f)


def test_displacement_blocks_advancement():
    import json
    d=json.loads((score.ROOT/"summary.json").read_bytes())["results"]
    assert not score.gate([d["motion-earlier"],d["motion-next"]])["passed"]
    assert score.gate([d["audit-earlier"],d["audit-next"]])["passed"]
    assert score.gate([d["carry"]])["passed"]
