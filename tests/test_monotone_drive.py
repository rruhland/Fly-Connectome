import gzip
import json
import numpy as np

from scripts.continual import monotone_drive as fit


def test_drive_rate_and_recovery_limit():
    rng = np.random.default_rng(1600)
    origins = rng.integers(-14,15,(64,3))
    for upward in (False,True):
        u = v = np.zeros_like(origins)
        for limit in [7]*11+[4]*30:
            raw = rng.standard_normal(u.shape)*12
            d = fit.advance(raw,u,v,origins,limit,upward)
            if limit==7 and upward:
                assert (d<=0).all()
            assert abs(d).max()<=8 and abs(d-v).max()<=limit
            u,v = u+d,d
            assert abs(u).max()<=34 and abs(u+origins).max()<=34


def test_basis_calibrates_constant_joint_output():
    x = fit.input_vector(-2.,2.1,[.45]*3,.55,[0]*3,False)
    w = np.zeros(fit.WIDTH)
    w[::8] = 2
    w[5::8] = -1
    assert np.allclose(x@w,[3,2,1])


def test_outputs_preserve_prefix_and_use_disturbance_signs():
    data = json.loads(gzip.decompress((fit.ROOT/'results.json.gz').read_bytes()))
    assert len(data['rows'])==104
    for r in data['rows']:
        old = r['table']['original']
        for mode in fit.MODES:
            new = r['table'][mode]
            assert len(new['signs'])==3
            assert new['floor']==min(new['signs'])
            k = r['start']
            assert old['commands'][:k]==new['commands'][:k]
            if k is not None:
                assert max(abs(np.diff(new['commands'],axis=0)).ravel())<=8
