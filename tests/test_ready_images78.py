from copy import deepcopy
import json

import numpy as np
import pytest
from scripts.continual import ready_images78_score as score
from scripts.continual.ready_images78_score import study,ROLES,SETS


def test_new_setup_and_independent_streams():
    for i in (0,1):
        p,_,kernel=study.setup("shift",i)
        assert len(p)==6
        x,_,y=study.setup("shift",i)
        np.testing.assert_array_equal(x,p)
        np.testing.assert_array_equal(y,kernel)
        assert np.isfinite(p).all()
        if i:
            assert not np.array_equal(p,previous)
        previous=p
    with pytest.raises(ValueError):
        study.setup("shift",12)


def test_late_side_or_wrist_frame_invalid():
    room=score.delivery.read(study.ROOT/"desk-0.json.gz")
    row=room["groups"]["carry"][0]
    for field in ("processed","wrist_processed"):
        altered=deepcopy(row)
        v,p=next((v,p) for v in altered["log"] for p in v[4] if p[field] is not None)
        p[field]=v[0]+1e-5
        with pytest.raises(AssertionError):
            score.vision([altered])


@pytest.mark.parametrize("mode",SETS)
def test_histories_and_offers(mode):
    data=json.loads(score.OUT.read_bytes())
    report=data["panels"][mode]
    rooms=score.load(mode,set())
    assert len(rooms)==SETS[mode]
    d=score.collect(rooms)
    assert score.audit.summarize(d)["all"]==report["all"]
    for k in ROLES:
        rows=d["groups"][k]
        assert len(rows)==(64 if mode=="desk" else 72)
        assert score.vision(rows)==report["early"][k]
        for r in rows:
            assert r["j"] or r["trace"]==[0,0.,0.]
            if k=="frozen":
                assert r["retained"]==r["trace"]
            if k=="first":
                assert r["retained"][0]<=1
            if k=="legacy":
                assert r["stance"]==[0,0,0]
    assert score.grade(data["panels"])==data["checks"]
