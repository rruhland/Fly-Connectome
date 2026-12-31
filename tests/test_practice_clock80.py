import json
from pathlib import Path

import numpy as np

from scripts.continual import practice_clock80 as app


def test_stamp_boundary_is_inclusive_and_invalid_slots_stay_inactive():
    d=app.bank.generate(1,1,1)
    d.evidence[...,0]=0
    d.evidence[0,0,1:5,0]=[30,20,32,55]
    d.evidence[0,0,1:5,1]=np.arange(1,5)/30.-app.COST+[.01,0.,.00001,.005]
    previous=d.evidence.copy()
    after=app.corrected(d)
    np.testing.assert_array_equal(d.evidence,previous)
    np.testing.assert_array_equal(after.evidence[...,1:],previous[...,1:])
    assert app.clocks(d)==dict(offers=1,candidates=3,host=1,late=2,
            last_sample_max_s=-.02,offers_host=1,offers_late=1)
    assert app.clocks(after)["candidates"]==1
    np.testing.assert_array_equal(app.corrected(after).evidence,after.evidence)


def test_original_grades_and_conditional_replay():
    observed=json.loads(app.OUT.read_bytes())
    assert app.prior.delivery.pins(map(Path,observed["pins"]))==observed["pins"]
    a=json.loads((app.early.ROOT/"screen.json").read_bytes())["panels"]
    b=json.loads(app.later.OUT.read_bytes())["grades"]
    for k,report in observed["panels"].items():
        legacy=b if k=="shift" else a[k]
        for name,r in report["models"].items():
            assert r["original"]==legacy[name]["main"]
            assert r["retimed"]<=report["timing"]["offers_late"]
            for j,e in enumerate(r["shifts"]):
                assert r["corrected"]["counts"][j]-r["original"]["counts"][j]==e["net"]
                assert e["gain"]+e["lost"]<=r["changed_grade"]
        assert report["timing"]["last_sample_max_s"]<0.


def test_earlier_and_current_reissue_before_action():
    observed=json.loads(app.OUT.read_bytes())
    d=app.bank.generate(2065802,80,6,1.,True)
    assert app.clocks(d)==observed["panels"]["varied"]["timing"]
    with np.load(app.early.ROOT/"held.npz") as earlier:
        expected=earlier["varied_carry"][0]
    r=app.contrast(d,app.corrected(d),app.screen.read()["carry"],"carry",expected)
    assert r==observed["panels"]["varied"]["models"]["carry"]
