"""Review loss of vision, motion and the consequences of a changed clock."""
import json
from pathlib import Path
import numpy as np
import pytest

from scripts.continual import keep_motion135_audit as audit,keep_motion135_risk as risk
from scripts.continual.keep_motion135_score import (panel,delivery,PROFILE,field,prior,arrival)


def test_only_elapsed_time_enters_the_new_movement():
    (w,old,_),_=field.app.load(set())
    assert np.array_equal(w[:56],old[:56]) and np.any(w[56:]!=old[56:])
    z=np.zeros(3)
    requested=np.array([8.,-8.,6.])
    for gap in (0.,1./30.,.038):
        assert field.app.motor.raw(w[48:],requested,z,z,z,z,gap)==list(requested)
    assert field.app.motor.raw(w[48:],requested,z,z,z,z,2./30.)!=list(requested)
    with pytest.raises(ValueError,match="fresh"):
        bad=w.copy()
        bad[48]=.01
        panel.Skill("carry",[bad,old,old])


@pytest.mark.parametrize("h",(0,160))
def test_projected_changes_are_late(h):
    groups=delivery.read(panel.path(h))["groups"]
    x=arrival(groups["carry"],groups["old"])
    assert x["within_three"]==x["isolated"]>0
    for a,b in zip(groups["carry"],groups["old"],strict=True):
        assert a["combined"]==b["combined"]
        assert a["retained"]==b["retained"]


@pytest.mark.parametrize("name",("ordinary","higher","change"))
def test_rolling_public_motion_and_all_receipts(name):
    groups,checks,_=audit.examine(name,0,set())
    assert checks["reads"]>0
    assert groups["carry"][0]["power"]==groups["reset"][0]["power"]
    for a,b in zip(groups["carry"],groups["old"],strict=True):
        assert a["power"]==b["power"]
    p,_,cfg=audit.times.room(name,0)
    row=delivery.read(audit.trial.path(name,0))["trials"][0]
    holds=risk.physical.receipts(p[0],cfg[0],row["paths"][row["roles"]["carry"]["index"]])
    assert holds.shape[1]==len(risk.physical.HEADER)
    assert np.all(np.isfinite(holds))
    np.testing.assert_array_equal(holds,
             delivery.read(risk.DETAIL)["records"][name][0]["records"]["carry"])


def test_present_and_interrupted_vision_are_distinct():
    d=json.loads((risk.ROOT/"report.json").read_bytes())
    assert d["pins"]==delivery.pins(map(Path,d["pins"]))
    for s in d["panels"].values():
        assert s["stats"]["carry"]["sequence"]==s["stats"]["old"]["sequence"]
        assert s["contrasts"]["old"]["measured"]<=s["contrasts"]["old"]["issued"]
    assert d["pressure"]["interruption"]["all"]["changes"]["old"]["3"]["lost"]>0
    assert d["receipts"]["ordinary"]["carry"]["worst"]["first"][0]>40.
