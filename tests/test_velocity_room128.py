"""An offline ceiling is not a deployable replay."""
import gzip
import json
import numpy as np
import pytest

from scripts.continual import velocity_room128 as teacher, velocity_room128_score as score


def test_unseen_court_does_not_trigger_teacher():
    # No start, even when no physical task parameters are available.
    u,count=teacher.find(None,None,None,{"start":60,"active":False},16,8)
    assert u.shape==(120,5) and not u.any() and count==0


def test_reject_early_or_late_moves_and_rate_change():
    u=np.zeros((120,5))
    u[4:,2]=5
    teacher.check(u,4,16,8)
    with pytest.raises(ValueError):
        teacher.check(u,5,16,8)
    with pytest.raises(ValueError):
        teacher.check(u,4,8,4)
    u[-1,2]=6
    with pytest.raises(ValueError):
        teacher.check(u,4,16,8)


def test_all_issued_profiles_and_replay_windows():
    data=json.loads(gzip.decompress(score.DETAIL.read_bytes()))
    results=json.loads(score.OUT.read_bytes())
    with np.load(teacher.OUT,allow_pickle=False) as a:
        for i,h in enumerate(teacher.HEIGHTS):
            rows=teacher.get(h,set())
            for j,pair in enumerate(teacher.MODES):
                d=data[str(h)][str(pair)]
                for u,r,detail in zip(a["u"][i,j],rows,d,strict=True):
                    teacher.check(u,r["start"],*pair)
                    assert detail["full"][0]>=detail["sixty"][0]>=detail["original"][0]
                assert score.summary(d,data[str(h)][str(teacher.MODES[0])])==results[
                    "experiments"][str(h)][str(pair)]
    assert results["records"]["cmd"]["all_differences"]["n"]==197


def test_preserve_original_motion_and_score_one_extended_opportunity():
    data=json.loads(gzip.decompress(score.DETAIL.read_bytes()))["0"]["(16, 8)"]
    index=next(i for i,row in enumerate(data) if row["full"][0]>=8)
    rows=teacher.get(0,set())
    p,k,_,model=teacher.source.source(index//8,0)
    with np.load(teacher.OUT,allow_pickle=False) as a:
        d=score.inspect(p[index%8],k,model,rows[index],a["u"][0,3,index].astype(float),
                        int(a["y"][0,3,index]))
    assert d==data[index] and d["original"][0]<8
