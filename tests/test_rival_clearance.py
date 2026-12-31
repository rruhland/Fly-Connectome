import json
import pytest
from scripts.continual.rival_clearance import Inspector
from scripts.continual.rival_clearance_score import summary,checked


def test_signed_shadow_reentries():
    class Cad:
        model=None
        def distances(self,d,*,horizon):
            assert horizon==.025
            return [("arm","table",d)]
    monitor=Inspector(Cad())
    for v in [.004,-.003,-.002,0.,-.005]:
        assert len(monitor.distances(v,horizon=.025))==1
    assert monitor.minimum=={"arm vs table":(-.005,4)}
    assert [x["start"] for x in monitor.episodes]==[1,4]
    assert [x["end"] for x in monitor.episodes]==[2,4]


def test_score_keeps_previous_serve_and_charges_earliest_intersection_once():
    def point(close,prior=()):
        obs=[dict(pair="arm vs table",start=j,end=j,minimum=-.001,credits_before=n)
             for j,n in enumerate(prior)]
        return dict(n=30,scored=close,overlap=obs,nearest={"arm vs table":[-.001,0]} if obs else {})
    rows=[dict(i=0,points=[point(2),point(6,[1,2]),point(9,[2])]),
          dict(i=1,points=[point(1,[0])]),dict(i=2,points=[point(4)])]
    s=summary(rows)
    assert s["native"]["scores"]==[9,1,4]
    assert s["before_first"]["scores"]==[3,0,4]
    assert s["games_affected"]==2
    assert [x["score_at_start"] for x in s["overlaps"]]==[3,4,8,0]


def test_integrity_and_full_roster(tmp_path):
    p=tmp_path/"score.json"
    p.write_text(json.dumps(dict(rows=[],pins={str(p):"X"})))
    with pytest.raises(ValueError,match="differs"):
        checked(p,1,set())
    p.write_text(json.dumps(dict(rows=[],pins={})))
    with pytest.raises(ValueError,match="Missing"):
        checked(p,1,set())
