"""The reduced observer cannot consume post-action grade or provenance."""

from copy import deepcopy

import numpy as np

from scripts.experimental import tt517_transfer as fitter


def sample():
    return dict(public=None, partial_public=np.arange(12).tolist(),
                stock_first=True, stock_second=False,
                sides=[dict(current_signed=[.1,.2,.3,.4,.5,0]),
                       dict(current_signed=[.2,-.1,.6,-.1,.4,0])])


def test_public_features_ignore_future_and_provenance():
    r=sample()
    before=fitter.optimizer_features(r)
    changed=deepcopy(r)
    changed["study"]=400
    changed["release"]=457
    changed["audit_only_later_material_clocks_before_touch"]=100
    changed["partial_public"][6:]=[0]*6
    for side in changed["sides"]:
        side.update(labels=dict(paid=True,native_departure_v=[3.,2.,1.]),actual_q_after_5=[1.]*6)
    after=fitter.optimizer_features(changed)
    assert before.keys()==after.keys()
    assert all(np.array_equal(before[k],after[k]) for k in before)


def test_pair_order_is_antisymmetric_and_overlap_cannot_cross_folds():
    a=sample()
    b=dict(a,sides=a["sides"][::-1],stock_first=False,stock_second=True)
    z,w=map(fitter.optimizer_features,(a,b))
    assert all(np.allclose(z[k],-w[k]) for k in z)
    x=dict(release=2,receipt="a",shot_fingerprint="a")
    assert fitter.collision(x,dict(release=2,receipt="b",shot_fingerprint="b"))
    assert fitter.collision(x,dict(release=3,receipt="b",shot_fingerprint="a"))
    assert fitter.collision(x,dict(release=3,receipt="a",shot_fingerprint="b"))
    assert not fitter.collision(x,dict(release=3,receipt="b",shot_fingerprint="b"))
