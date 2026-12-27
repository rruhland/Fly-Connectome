import numpy as np
import pytest

from scripts.continual import chosen_credit as model, chosen_credit_score as study


def test_fit_separates_shared_and_differential():
    x = np.ones((4,1))
    y = np.array([[1.,2.]]*4)
    for v in (y,y[:,::-1]):
        prior = model.fit(x,v)
        np.testing.assert_allclose(model.predict(prior,x[0]),v[0])
    with pytest.raises(ValueError):
        model.fit(x,y[:-1])


def test_pool_and_reverse():
    effects = []
    for k in ("online","wrong","pooled"):
        m = model.Update()
        m.learn(1,1.,k)
        effects.append(np.diff(m.forecast())[0])
    assert effects[0]>0 and effects[0]==-effects[1] and effects[2]==0


def test_hidden_unchosen_observations_and_scores_change_no_choices():
    keys = study.order("constant_first")[:6]
    x = np.ones(10)
    public = {key:[dict(credit=2,contrast=None,x=x)]*2 for key in keys}
    rows = {key:{k:dict(n=1,floor=1) for k in study.ROLES} for key in keys}
    prior = model.fit(np.ones((4,11)),np.array([[1.,2.]]*4))
    a = study.choose(keys,rows,public,prior,"online")
    for key,t in zip(keys,a):
        public[key][1-t["j"]] = dict(x=x,credit=-200.,contrast={"fake":True})
        for k in study.ROLES:
            rows[key][k]["n"] = 9
    b = study.choose(keys,rows,public,prior,"online")
    np.testing.assert_array_equal([t["value"] for t in a],[t["value"] for t in b])
    assert [t["j"] for t in a]==[t["j"] for t in b]


def test_scoring_preserves_unactivated():
    d = study.read(study.RESULT)
    for series,paths in d["paths"].items():
        for k,path in paths.items():
            assert len(path)==24 and path[10]["input"] is None and path[10]["n"]==0
            assert sum(v["n"] for v in path)==d["report"][series][k]["n"]
