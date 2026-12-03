import numpy as np

from scripts.experimental import tt456_retained_returns as study
from scripts.experimental import tt458_earned_policy as learned


def test_fresh_roster_is_written_only_to_requested_path(tmp_path,monkeypatch):
    dest=tmp_path/"new-plan.json"
    observed=[]
    def write(path,value):
        assert path == dest
        observed.append(value)
    monkeypatch.setattr(study,"_write",write)
    plan=study.seal(dest,study.MODEL,4581203,6,458)
    assert observed == [plan] and len(plan["assessment"])==24


def test_earned_readout_preserves_distinct_observed_actions_after_new_practice():
    model={"rows":[{"key":[0.]*21,"option":0},{"key":[.16]*21,"option":3},
                   {"key":[1.]*21,"option":2}], "directions":[[.1,0,0,0,0]]}
    field=learned.Player(model)
    assert [field.select(np.array(row["key"])) for row in model["rows"]]==[0,3,2]
    assert field.select(np.full(21,5.))==0
    issued=[field.predict(np.full(21,.16)) for _ in range(13)]
    assert all(np.array_equal(v,model["directions"][0]) for v in issued[:10])
    assert all(np.count_nonzero(v)==0 for v in issued[10:])
