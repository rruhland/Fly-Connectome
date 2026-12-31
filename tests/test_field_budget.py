import numpy as np
import gzip
import json

from scripts.continual import field_budget_score as score


def test_matching_budget():
    rng=np.random.default_rng(197599)
    ref,prev=np.zeros((2,128,3))
    for _ in range(120):
        z = rng.normal(0.,12.,size=ref.shape)
        step=score.model.clip(z,ref,prev,score.model.bounds("same"))
        np.testing.assert_array_equal(step,score.motor.bound(z,ref,prev))
        ref+=step
        prev=step


def test_viable():
    rng=np.random.default_rng(197592)
    for mode in score.GROUPS:
        ref,prev=np.zeros((2,128,3))
        b=score.model.bounds(mode)
        for j in range(140):
            u=rng.normal(0.,20.,size=ref.shape) if j<130 else 0.
            step=score.model.clip(u,ref,prev,b)
            ref+=step
            assert abs(ref).max()<=34. and (step<=b[1]).all() and (-step<=b[0]).all()
            assert (abs(step-prev)<=b[2]).all()
            prev=step
        assert not prev.any()


def test_retained():
    data=json.loads(gzip.decompress(score.OUT.read_bytes()))
    assert all(score.sha256(score.Path(p).read_bytes()).hexdigest()==h for p,h in data["pins"].items())
    assert all(not any(x["opening"]) for x in data["reference"])
    for k,r in data["rows"]["desk"].items():
        assert len(r)==384
        assert score.summarize(r)==data["summary"]["desk"][k]
        assert data["summary"]["desk"][k]["positive"]==384
    assert data["summary"]["desk"]["pulse"]["runs"][:3]==[306,61,4]
    assert not any(all(check.values()) for check in data["checks"].values())
