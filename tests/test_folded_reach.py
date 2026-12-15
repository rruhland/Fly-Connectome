import numpy as np
from scripts.continual import folded_score as score
from scripts.experimental.tt1065_rotary_transfer import Arm


def test_bound_relaxes_sampled_folded_centers():
    with np.load(score.ROOT/'flight-0.npz') as f:
        arm = Arm()
        arm.coef[:] = f['coef']
        limits = f['limits']
    rng = np.random.default_rng(818)
    q = rng.uniform(*limits[1:,:5],size=(2000,5))
    centers = arm.pose(q)[:,:3]
    folded = centers[score.study.folded(q,centers,arm.coef[:3,0])]
    assert len(folded)>50
    box = score.study.Bound(arm.coef,limits,64)
    for c in folded[:50]:
        offset = rng.normal(size=3)*.20
        assert box.distance(c[None])<1e-10
        assert box.distance(c[None]+offset)<=np.linalg.norm(offset)+1e-10


def test_replay_folded_diagnosis():
    r = score.report()
    assert r==score._read(score.ROOT/'results.json')
    assert r['observed_folded']==48 and r['control']['folded']
    assert r['hard']['focused']['center']==7
    for bank in ('stock','focused'):
        assert not any(r['hard'][bank]['drive'])
        assert all(r['wins'][bank]['travel'])
