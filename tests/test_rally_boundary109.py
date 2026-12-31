from pathlib import Path
import json
import pytest

from scripts.continual import rally_boundary109 as app,rally_boundary109_audit as audit
from scripts.continual import rally_boundary109_score as score


def entry(median,zeros,**extra):
    d=dict(physical=0,unsupported=0,data=dict(complete=48,replies=.999,median=median,zeros=zeros,above_two=36))
    d.update(extra)
    return d


def test_status_has_separate_criteria():
    r=dict(carry=entry(8,1),frozen=entry(7,0))
    assert score.status(r,dict(trim=1))["interim"]
    assert not score.status(r,dict(trim=1))["ahead"]
    r["frozen"]=entry(7,1)
    assert score.status(r,dict(trim=1))["ahead"]
    assert not score.status(r,dict(trim=0))["ahead"]
    for field in ("physical","unsupported"):
        r["carry"]=entry(8,1,**{field:1})
        assert not score.status(r,dict(trim=1))["interim"]
        assert not score.status(r,dict(trim=1))["ahead"]


def test_boundaries_precommitted_and_disjoint():
    study=app.declared()
    frozen=json.loads(study.declaration.read_bytes())
    d=study.checked(frozen["donor"])
    previous=Path("artifacts/cl2100_rally_random/new-matches.json")
    a=json.loads(previous.read_bytes())["deck"]["fingerprints"]
    assert d["recipe"]["window"]=="shell" and len(d["fingerprints"])==48
    assert set(d["fingerprints"].values()).isdisjoint(a.values())
    for i in range(48):
        card,x=study.source.serve(i,0)
        assert card==d["assessment"][i] and app.match.feed.fingerprint(x)==d["fingerprints"][str(card["id"])]
        q=[x[k] for k in app.match.feed.FIELDS]
        assert not app.match.feed.inside(q) and app.match.feed.eligible(q,"shell")


def test_observations_have_separate_ledger():
    start=dict(vel_x=3.,vel_y=4.,vel_z=0.)
    def shot(x):
        return dict(near_bounce=dict(velocity=[0.,-x,0.],ball=[0.,-1.,0.],spin=[0.,0.,1.]))
    first=dict(shot=start,placements=dict(delivered=[shot(3.),shot(2.),shot(4.)]))
    another=dict(shot=start,placements=dict(delivered=[]))
    counts=score.field([dict(points=[first,another])])
    assert (counts["feeds"]["n"],counts["start"]["n"],counts["first"]["n"],counts["rally"]["n"])==(2,1,1,2)
    assert counts["start"]["quantiles"][1]==5.
    assert counts["rally"]["quantiles"][1][0]==3.


@pytest.mark.parametrize(("k","n"),[("carry",49),("measurement",48),("frozen",0)])
def test_no_full_proof_from_preliminary_session(k,n):
    with pytest.raises(ValueError):
        audit.verify(k,n)
